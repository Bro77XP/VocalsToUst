#!/usr/bin/env python3
"""Vocal-to-UST/USTX generator for DiffSinger in OpenUTAU.

The goal is a cover that copies the original singer's timing and pitch:

  1. Decode the vocal track (ffmpeg fallback for MP3/M4A/...).
  2. Transcribe with Whisper (word timestamps). Provided lyrics are aligned to
     the transcription by word matching, not by position.
  3. Track pitch with pyin and build a mask of frames that are really sung.
  4. English: force-align every phoneme to the audio with a 10 ms phoneme
     model, so each *syllable* gets its own note that starts exactly where
     OpenUTAU's DiffSinger phonemizer puts it (the vowel, or the glide in a
     consonant+glide+vowel cluster). Other languages fall back to refining
     Whisper's word timings against voicing and onsets.
  5. Split notes where the sung pitch steps to a new note (slurs use "+~").
  6. Write a UST, plus an OpenUTAU project (.ustx) that also carries the
     singer's exact pitch curve, the chosen singer/phonemizer, and optional
     backing / reference audio tracks placed in sync.

Whisper, pitch and phoneme results are cached next to the audio, so re-running
with different options takes seconds.
"""

import argparse
import collections
import difflib
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import librosa

SAMPLE_RATE = 22050
HOP_LENGTH = 256
FRAME_LENGTH = 2048
FRAME_SEC = HOP_LENGTH / SAMPLE_RATE
DEFAULT_TEMPO = 120.0
DEFAULT_GENIUS_URL = "https://genius.com/Mili-jpn-worldexecuteme-lyrics"

DEFAULT_SNAP_WINDOW = 0.10    # onset snap window for word starts (Whisper-only path)
VOWEL_ONSET_EARLY = 0.08      # Whisper-only path: a vowel onset may sit this far before the word start...
VOWEL_ONSET_LATE = 0.22       # ...or this far after it (leading consonants)
END_WINDOW = 0.25             # Whisper-only path: max distance for moving a word end to a voicing end
LEGATO_GAP = 0.12             # pauses shorter than this inside a phrase are closed
LEAD_ROOM = 0.15              # each consonant in front of a word's first vowel takes no longer than this
MIN_NOTE = 0.06               # shortest note we ever emit (seconds)
MIN_SPLIT_NOTE = 0.09         # shortest note produced by pitch splitting
SPLIT_SEMITONES = 0.8         # pitch step that starts a new note
SPLIT_WINDOW = 0.13           # median window (s) each side of a candidate split
VIBRATO_MIN_LENGTH = 0.5      # UST only: notes at least this long get vibrato

ALIGNER_MODEL = "charsiu/en_w2v2_fc_10ms"     # wav2vec2 frame classifier, 10 ms phoneme frames
ALIGNER_VOCAB = "charsiu/tokenizer_en_cmu"
ALIGN_FRAME = 0.01
ALIGN_BAND = 2.0              # a word may move this far past its neighbours' Whisper timing
CUE_PAD = 0.5                 # a caption may show this much before or after its line is sung
HEARD_LENGTH = 0.5            # the words Whisper missed after one it heard may begin this soon after that one's start
UNHEARD_PULL = 0.03           # a word Whisper missed pays this for every frame it starts before the stretch the heard words
UNHEARD_REACH = 150           # leave it, up to this many frames (it decides only where nothing is heard: one frame that is outweighs it);
                              # a word Whisper heard pays it for every frame it starts before Whisper heard it start
WORDLESS_LOGP = float(np.log(0.2))   # loud pitched singing the aligner hears no phoneme in: a vowel held (0.5), or no word at all
PUSHED_LATE = 0.3             # a word the aligner starts this much later than Whisper heard it (and after Whisper heard it end) ...
PUSHED_SURE = 0.25            # ... whose phonemes fit the audio there less well than this, was pushed off its place
PUSHED_EARLY = 0.15           # put back, a word starts no earlier than this before where Whisper heard it ...
PUSHED_BAND = 0.3             # ... and no later than this after
PUSHED_PULL = (0.1, 1.0)      # ... and a word that runs on this far (s) past where the next one was heard pays this per frame
PUSHED_WORSE = 0.02           # that is not kept if the words then fit the audio worse by this much (mean confidence)
VOWEL_MIN_FRAMES = 6          # a sung vowel lasts at least 60 ms ...
CONSONANT_MIN_FRAMES = 2      # ... and a consonant 20 ms (aligner frames)
SQUEEZED_FIT = 0.3            # a word as short as the aligner can make it, fitting the audio less well than this, was squeezed in ...
SINGABLE_VOWEL = 11           # ... and is aligned once more with vowels of at least this many frames (0.11 s can be sung and heard);
FOUND_FIT = 0.15              # that is kept if the word then fits the audio at least this well (it was found) ...
HEARD_NEAR = 0.3              # ... or stood within this of where Whisper heard it start (Whisper is taken at its word)
LEAD_IN = 0.3                 # a word whose first vowel is not heard for this long from its start, and clearly then, starts there
SOFT_ONSET = 0.1              # a word that begins with an "h" nobody heard may start this long (s) into the vowel it was given ...
SOFT_CLEAR = 0.4              # ... where that vowel is first heard this clearly ...
SOFT_NOTE = 1.0               # ... on another note (semitones away) than the one the word was put on
LEAD_ATTACK = 6.0             # ... also after a held note the model cannot name, if the voice sets in anew there (dB louder within 0.1 s)
OCTAVE_EVIDENCE_DB = -22.0    # a real note's fundamental is never this far below its 2nd/4th harmonic

# The notes a cover voice sings comfortably (MIDI notes), by kind of voice.
VOICE_RANGES = {
    "deep": (38.0, 64.0),         # D2-E4: a very deep male voice (bass)
    "male": (43.0, 69.0),         # G2-A4
    "neutral": (48.0, 72.0),      # C3-C5: a gender-neutral voice, between the two
    "female": (53.0, 76.0),       # F3-E5
    "high": (57.0, 81.0),         # A3-A5: a very high female voice (soprano)
}
VOICE_KINDS = {"deep": "a very deep male voice", "male": "a male voice", "neutral": "a gender-neutral voice",
               "female": "a female voice", "high": "a very high female voice"}
VOICE_ALIASES = {
    "super deep": "deep", "superdeep": "deep", "very deep": "deep", "deep male": "deep", "bass": "deep",
    "low": "deep", "super low": "deep", "m": "male", "man": "male", "men": "male", "tenor": "male",
    "baritone": "male", "n": "neutral", "gender neutral": "neutral", "genderneutral": "neutral",
    "androgynous": "neutral", "nonbinary": "neutral", "non binary": "neutral", "mid": "neutral",
    "f": "female", "woman": "female", "women": "female", "alto": "female", "mezzo": "female",
    "super high": "high", "superhigh": "high", "very high": "high", "high female": "high", "soprano": "high",
}
REGISTER_SHIFT = 4.0          # moving tracked pitch up an octave costs this much per second, plus ...
REGISTER_FIXED = 1.5          # ... this much for each stretch moved ...
REGISTER_DOWN = 3.0           # ... times this for moving it down (a high note with no octave below is real) ...
REGISTER_DOUBLED = 0.3        # ... but only this per second where that octave is in the recording as well
REGISTER_LOOSE = 0.25         # a short or estimated stretch moves for that per-second cost plus this
REGISTER_FLIPS = 3.0          # up to this many octave flips per minute of singing, tracked pitch is trusted fully;
                              # from three times as many (vocals doubled an octave apart) weak low notes move up easily
REGISTER_SPAN = 9.0           # a melody stays within this many semitones of its middle ...
REGISTER_FAR = 0.3            # ... cost per second and semitone beyond that
REGISTER_LEAP = 0.15          # cost per semitone of a leap larger than a fifth inside a phrase ...
REGISTER_WIDE = 7.0           # ... and this many times more for every semitone from an octave on
REGISTER_EXCESS = 1.5         # a phrase changes octave when it is this far out of range (semitones x seconds)
DOUBLED_DB = -12.0            # the octave below counts as "also sung" above this level (see lower_octave_db)
BACKGROUND_DB = -14.0         # singing this far below the track's full level is background (see background_mask)
COARSE_SPLIT_SEMITONES = 1.5  # where the pitch is rough (estimated or background), notes split less readily ...
MIN_COARSE_NOTE = 0.25        # ... and are at least this long
CRACK_LENGTH = 0.2            # a piece of a syllable shorter than this and more than a fifth from the rest is a crack
SQUEEZED = 0.1                # a syllable shorter than this got only the aligner's minimum: it found no place for it
NOISE_FLATNESS = 0.25         # spectral flatness (300 Hz - 4 kHz) from which a sound is breath or hiss, not a note

ARPA_VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
ARPA_GLIDES = {"W", "Y", "L", "R"}            # "semivowel"/"liquid" in DiffSinger dictionaries
ARPA_UNVOICED = {"P", "T", "K", "F", "S", "SH", "CH", "TH", "HH"}
ARPA_VOICED = {"B", "D", "G", "V", "Z", "ZH", "DH", "JH", "M", "N", "NG"}
SPEC_FFT = 4096               # spectrum used to double-check the pitch tracker
ENGLISH_PHONEMIZER = "OpenUtau.Core.DiffSinger.DiffSingerEnglishPhonemizer"


LAST_RUN = {}                 # filled by main(): where the last run's files are and how they line up


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate a UST and an OpenUTAU project from a vocal audio file for DiffSinger.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--audio", type=str, default=None,
                        help="Path to the vocal audio file (wav/mp3/m4a/...). "
                             "Defaults to vocals.wav or vocals.mp3 next to the script.")
    parser.add_argument("--lyrics", type=str, default=None,
                        help="Path to a lyrics text file, a Genius URL, or the word 'genius' "
                             "for the built-in example URL. If omitted, Whisper's transcription is used.")
    parser.add_argument("--model", type=str, default="small",
                        help="Whisper model name (tiny, base, small, medium, turbo, large).")
    parser.add_argument("--language", type=str, default=None,
                        help="Language code for Whisper (e.g. en, ja). Auto-detected if omitted.")
    parser.add_argument("--device", choices=("cpu", "cuda", "xpu"), default=None,
                        help="Where Whisper runs. Omitted: the CPU, unless this PC's device.txt next to the "
                             "scripts says cuda (NVIDIA, or AMD with PyTorch's ROCm build) or xpu (Intel Arc); "
                             "setup.bat installs the matching PyTorch and writes the file.")
    parser.add_argument("--out", "--output", dest="out", type=str, default=None,
                        help="Output UST path. Defaults to <audio>.ust next to the audio file. "
                             "The OpenUTAU project is written next to it as .ustx.")
    parser.add_argument("--tempo", type=float, default=DEFAULT_TEMPO,
                        help="Tempo written to the files. Set it to the song's real BPM so notes "
                             "line up with OpenUTAU's grid; timing in seconds is identical either way.")
    parser.add_argument("--voice-range", type=str, default="auto",
                        help="The register the cover sings in. vocals (the default): as the original vocals, "
                             "only octave flips inside phrases folded back. Gendered pitch: female (F3-E5), male "
                             "(G2-A4), neutral (gender-neutral, C3-C5), high (a very high female voice, A3-A5), "
                             "deep (a very deep male voice, D2-E4) or two notes like F3-E5 - the melody moves by "
                             "octaves into that voice's range (a man's song for a woman's voice and the other way "
                             "round); voice = the cover voice's own line in voice_ranges.txt. off = no change at "
                             "all. auto = the 'default:' line of voice_ranges.txt, else vocals.")
    parser.add_argument("--transpose", type=int, default=0,
                        help="Shift every note by this many semitones (e.g. 12 or -12 to fit the voicebank).")
    timing = parser.add_argument_group("timing")
    timing.add_argument("--no-align", action="store_true",
                        help="Skip phoneme forced alignment (English) and only refine Whisper's word timings.")
    timing.add_argument("--snap", type=float, default=DEFAULT_SNAP_WINDOW,
                        help="Whisper-only path: onset snapping window in seconds for word starts; 0 disables it.")
    timing.add_argument("--no-refine", action="store_true",
                        help="Whisper-only path: keep Whisper's raw word timings.")
    timing.add_argument("--no-split", action="store_true",
                        help="Do not split notes where the pitch changes.")
    timing.add_argument("--keep-unvoiced", action="store_true",
                        help="Keep words with no detectable pitch (whispered/spoken). "
                             "By default they are dropped as likely Whisper hallucinations.")
    timing.add_argument("--breaths", choices=("auto", "on", "off"), default="auto",
                        help="Add breath notes (lyric AP) where the singer audibly breathes in before a phrase. "
                             "auto = only when the selected singer has an AP phoneme.")
    timing.add_argument("--hints", choices=("auto", "on", "off"), default="auto",
                        help="Spell out the phonemes of multi-syllable words in the project (word[p h o n]) so "
                             "OpenUTAU splits them into exactly the syllables that were timed. "
                             "auto = when the selected singer uses ARPABET phonemes.")
    project = parser.add_argument_group("OpenUTAU project (.ustx)")
    project.add_argument("--no-ustx", action="store_true", help="Only write the UST.")
    project.add_argument("--no-pitch-curve", action="store_true",
                         help="Do not copy the singer's pitch curve into the project.")
    project.add_argument("--singer", type=str, default="auto",
                         help="OpenUTAU singer id (its folder name). auto = the installed DiffSinger singer "
                              "if exactly one is found; 'none' leaves the track without a singer.")
    project.add_argument("--phonemizer", type=str, default="auto",
                         help="OpenUTAU phonemizer class. auto = the DiffSinger English phonemizer for English.")
    project.add_argument("--tunelab", choices=("auto", "on", "off"), default="auto",
                         help="Also write a TuneLab Q project (.tlpx). auto = when TuneLab Q has a DiffSinger voice.")
    project.add_argument("--tunelab-voice", type=str, default="auto",
                         help="TuneLab Q DiffSinger voice id (its folder name). auto = same as --singer, "
                              "or the only installed one.")
    project.add_argument("--tunelab-steps", type=int, default=None,
                         help="DiffSinger sampling steps to set in the TuneLab Q project (more = cleaner, "
                              "slower render). Omitted: TuneLab Q's own setting.")
    layers = parser.add_argument_group("second voices (vocal layers)")
    layers.add_argument("--layer-of", type=str, default=None, metavar="VOCALS",
                        help="--audio is a second voice split off VOCALS (the full vocals the main notes were made "
                             "from, see vocal_layers.py): only what it sings apart from the main line becomes notes - "
                             "harmonies, humming, talking - with the words Whisper hears in it, wordless parts as "
                             "--hum-lyric.")
    layers.add_argument("--layer-into", type=str, default=None, metavar="PROJECT.tlpx",
                        help="Add the second voice as a vocal track to this TuneLab Q project (instead of writing "
                             "a project of its own). Its level is set to the level it has in the original.")
    layers.add_argument("--layer-name", type=str, default="Backing vocal", help="Name of that track.")
    layers.add_argument("--hum-lyric", type=str, default="ooh",
                        help="Lyric for singing without words when its vowel is unclear (default: ooh; otherwise "
                             "the vowel heard is used: ah, ooh, oh, ee, eh, or um for humming).")
    layers.add_argument("--no-wordless", action="store_true",
                        help="Do not give notes to singing without words (vocalise, humming, held notes).")
    project.add_argument("--tunelab-breaths", choices=("on", "off"), default="off",
                         help="Breath notes (AP) in the TuneLab Q project. Off by default: some voices in TuneLab Q "
                              "sing a breath note as a loud tone. (The .ustx keeps them, see --breaths.)")
    project.add_argument("--backing", type=str, default=None,
                         help="Instrumental/backing audio to place on a second track.")
    project.add_argument("--song", type=str, default=None,
                         help="The full original mix. Used to work out how the vocals and the backing line up "
                              "when the two files do not start at the same moment.")
    project.add_argument("--backing-offset", type=float, default=None,
                         help="Seconds from the start of the backing file to the start of the vocal file "
                              "(negative if the vocal file starts first). Overrides automatic syncing.")
    project.add_argument("--no-reference-track", action="store_true",
                         help="Do not add the original vocals as a muted comparison track.")
    parser.add_argument("--no-cache", action="store_true",
                        help="Ignore and do not write the Whisper/pitch/phoneme cache.")
    parser.add_argument("--no-gentle", action="store_true", help=argparse.SUPPRESS)  # legacy, ignored
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Audio loading
# ---------------------------------------------------------------------------

def convert_with_ffmpeg(source: Path) -> Path:
    """Decode any audio file to a cached 22050 Hz mono WAV next to the source."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Non-WAV input (and Whisper itself) needs "
            "ffmpeg to decode audio. Install it from https://ffmpeg.org/download.html "
            "and re-open your terminal, then run this script again."
        )
    target = source.with_name(f"{source.stem}_22050.wav")
    if target.exists() and target.stat().st_mtime >= source.stat().st_mtime:
        print(f"Reusing previously converted file: {target.name}")
        return target
    print(f"Decoding '{source.name}' with ffmpeg to {target.name} ...")
    cmd = [ffmpeg, "-y", "-i", str(source), "-ac", "1", "-ar", str(SAMPLE_RATE),
           "-sample_fmt", "s16", str(target)]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0 or not target.exists():
        tail = (result.stderr or "").strip()[-800:]
        raise RuntimeError(f"ffmpeg failed to decode '{source.name}':\n{tail}")
    return target


def load_audio(audio_path: Path, sr=SAMPLE_RATE):
    """Return (y, sr, decode_path); decode_path is what Whisper should read."""
    try:
        y, sr = librosa.load(str(audio_path), sr=sr, mono=True)
        return np.asarray(y, dtype=np.float32), sr, audio_path
    except Exception as exc:
        print(f"librosa/soundfile could not read '{audio_path.name}' ({type(exc).__name__}: {exc}).")
        print("Falling back to ffmpeg decoding...")
        wav_path = convert_with_ffmpeg(audio_path)
        y, sr = librosa.load(str(wav_path), sr=sr, mono=True)
        return np.asarray(y, dtype=np.float32), sr, wav_path


def audio_duration_seconds(path: Path) -> float:
    try:
        return float(librosa.get_duration(path=str(path)))
    except Exception:
        y, sr, _ = load_audio(path)
        return len(y) / sr


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def cache_path(audio_path: Path, kind: str, key: str, suffix: str) -> Path:
    stat = audio_path.stat()
    digest = hashlib.sha1(f"{audio_path.name}|{stat.st_size}|{stat.st_mtime_ns}|{key}".encode()).hexdigest()[:12]
    folder = audio_path.parent / ".vocal2ust_cache"
    folder.mkdir(exist_ok=True)
    return folder / f"{audio_path.stem}.{kind}.{digest}{suffix}"


def read_cache(cache: Path, read):
    """What `read` makes of a cache file; None when there is none or it cannot be read.

    A run that was stopped while it wrote a cache file (or a full disk) leaves a file cut
    short. That must not stop every later run: the work is done again and the file replaced.
    """
    if not cache.exists():
        return None
    try:
        return read(cache)
    except Exception:
        return None


def write_cache(cache: Path, write):
    """Have `write` make a cache file under another name, then put it in place in one step.

    A cache that cannot be written (a full disk, a folder that may only be read) costs the
    next run its time, not this run its result.
    """
    temp = cache.with_name("writing." + cache.name)          # keeps the ending np.savez wants
    try:
        write(temp)
        os.replace(temp, cache)
    except OSError as exc:
        print(f"(The cache file {cache.name} could not be written: {exc}.)")
        try:
            temp.unlink()
        except OSError:
            pass


def read_text_file(path):
    """A text file's contents, whatever Notepad saved it as: UTF-8 (with or without its mark), UTF-16 or ANSI."""
    raw = Path(path).read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


# ---------------------------------------------------------------------------
# Lyrics
# ---------------------------------------------------------------------------

def fetch_lyrics_from_genius(url):
    import requests
    from bs4 import BeautifulSoup
    try:
        response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        response.raise_for_status()
    except Exception as exc:
        print(f"Failed to download lyrics page: {exc}")
        return None
    soup = BeautifulSoup(response.text, "html.parser")
    containers = soup.find_all("div", attrs={"data-lyrics-container": "true"})
    if containers:
        return "\n".join(c.get_text("\n") for c in containers)
    lyrics_div = soup.find("div", class_="lyrics")
    return lyrics_div.get_text() if lyrics_div else None


def get_lyrics_from_source(source: str, script_dir: Path):
    """Returns (lyrics text or None, timed caption lines or None - see caption_cues)."""
    if source.lower() == "genius":
        source = DEFAULT_GENIUS_URL
    if source.lower().startswith(("http://", "https://")):
        print(f"Fetching lyrics from {source} ...")
        text = fetch_lyrics_from_genius(source)
        print("Fetched lyrics from Genius." if text else "Failed to fetch lyrics. Using transcribed lyrics.")
        return text, None
    lyrics_path = Path(source).expanduser()
    if not lyrics_path.exists():
        lyrics_path = script_dir / source
    if lyrics_path.exists():
        text = read_text_file(lyrics_path)
        if lyrics_path.suffix.lower() in (".vtt", ".srt", ".lrc") or "-->" in text:
            cues = caption_cues(text)
            text = strip_subtitle_markup(text)
            print(f"Loaded lyrics from the captions in {lyrics_path.name}.")
            return text, cues
        print(f"Loaded lyrics from {lyrics_path.name}.")
        return text, None
    print(f"Lyrics file '{source}' not found. Using transcribed lyrics.")
    return None, None


SINGING_MARKS = r"[♪♫♩♬]"
CUE_STAMP = r"(\d+(?::\d{1,2}){1,2}[.,]\d+)"


def caption_line(line, marks_singing):
    """One line of caption text without tags and escapes; '' for a sound description.

    Captions that mark sung lines with a music note describe sounds in brackets on lines of
    their own - "(door creaks)", "[applause]". Those are not lyrics and must not be sung.
    """
    import html
    line = re.sub(r"\[\d+:\d+(?:[.:]\d+)?\]|<[^>]+>|\{\\[^}]*\}", " ", line)
    line = html.unescape(line).replace("\xa0", " ").strip()
    if marks_singing and re.fullmatch(r"\([^()]*\)|\[[^\[\]]*\]", line):
        return ""
    return line


def strip_subtitle_markup(text):
    """Plain lyric lines from .vtt/.srt/.lrc captions: no timestamps, cue numbers, tags or repeats."""
    lines, previous = [], None
    marks_singing = bool(re.search(SINGING_MARKS, text))
    for raw in text.replace("\r", "").split("\n"):
        line = raw.strip()
        if not line or "-->" in line or line.isdigit():
            continue
        if re.match(r"^(WEBVTT|NOTE\b|STYLE\b|REGION\b|Kind:|Language:)", line):
            continue
        if re.match(r"^\[(ar|ti|al|by|length|offset|re|ve|au):", line, flags=re.I):
            continue
        line = caption_line(line, marks_singing)
        if line and line != previous:
            lines.append(line)
        previous = line or previous
    return "\n".join(lines)


def caption_cues(text):
    """The sung lines of .vtt/.srt captions with their time windows: [(start, end, [words])].

    Seconds on the timeline of the video the captions belong to. None when the file has no
    cue times, or is a rolling transcript (YouTube's automatic captions show every line
    several times and time single words), where a cue is not one sung line. Timed .lrc
    lyrics ("[01:23.45] a line") are read the same way.
    """
    if "-->" not in text:
        return lrc_cues(text) if re.search(LRC_STAMP, text) else None
    if re.search(r"<\d+:\d+(?::\d+)?[.,]\d+>", text):
        return None

    def seconds(stamp):
        value = 0.0
        for part in stamp.replace(",", ".").split(":"):
            value = value * 60.0 + float(part)
        return value

    marks_singing = bool(re.search(SINGING_MARKS, text))
    cues, current = [], None
    for raw in text.replace("\r", "").split("\n"):
        line = raw.strip()
        stamp = re.match(CUE_STAMP + r"\s*-->\s*" + CUE_STAMP, line)
        if stamp:
            current = [seconds(stamp.group(1)), seconds(stamp.group(2)), []]
            cues.append(current)
        elif not line:
            current = None
        elif current is not None:
            current[2] += lyric_words(caption_line(line, marks_singing))
    cues = [(start, end, words) for start, end, words in cues if words and end > start]
    if not cues or any(later[0] < earlier[0] for earlier, later in zip(cues, cues[1:])):
        return None
    return cues


LRC_STAMP = r"\[(\d+):(\d{1,2}(?:[.:]\d+)?)\]"


def lrc_cues(text):
    """The lines of timed .lrc lyrics with their time windows: [(start, end, [words])], or None.

    A line lasts until the next time stamp (an empty stamped line ends the one before it),
    but at most 10 seconds; the last line gets 8 seconds.
    """
    stamps = []
    for raw in text.replace("\r", "").split("\n"):
        found = re.findall(LRC_STAMP, raw)
        if found:
            words = lyric_words(re.sub(LRC_STAMP, " ", raw))
            stamps += [(int(minutes) * 60 + float(secs.replace(":", ".")), words) for minutes, secs in found]
    stamps.sort(key=lambda stamp: stamp[0])
    cues = []
    for (start, words), (following, _) in zip(stamps, stamps[1:] + [(None, None)]):
        end = start + 8.0 if following is None else min(following, start + 10.0)
        if words and end > start:
            cues.append((start, end, words))
    return cues or None


def clean_lyric(text: str) -> str:
    """Strip punctuation so OpenUTAU's phonemizer dictionary can find the word."""
    text = str(text).replace("’", "'").strip()
    if "*" in text:
        text = unstar(text)
    text = re.sub(r"[^\w'\-]+", "", text, flags=re.UNICODE).strip("'-_")
    return respell(text)


# Words that lyric sheets - and Whisper - write with stars in them, the longest first.
STARRED_WORDS = ("goddamn", "bastard", "bitch", "pussy", "nigga", "whore", "fuck", "shit", "damn", "dick", "cock",
                 "cunt", "hell", "piss", "slut", "crap", "ass")


def unstar(word):
    """A censored word as it is sung: "f*ck" -> "fuck", "motherf**king" -> "motherfucking".

    With its stars simply dropped the word is "fck": in no dictionary, and pronounced
    letter by letter. A star stands for one letter. The word is only changed where one of
    the usual censored words fits around all of its stars and shows a letter of its own;
    any other star is dropped as before.
    """
    lower = word.lower()
    for whole in STARRED_WORDS:
        for at in range(len(lower) - len(whole) + 1):
            shown = lower[at:at + len(whole)]
            if "*" not in shown or shown.count("*") == len(whole) or "*" in lower[:at] + lower[at + len(whole):]:
                continue
            if all(a in ("*", b) for a, b in zip(shown, whole)):
                filled = "".join(whole[i] if ch == "*" else word[at + i] for i, ch in enumerate(shown))
                letters = word.replace("*", "")
                if len(letters) > 1 and letters.isupper():
                    filled = filled.upper()
                return word[:at] + filled + word[at + len(whole):]
    return word


# Spellings the pronunciation dictionaries do not know, and the one they do.
RESPELLINGS = [(r"eable$", "able"), (r"eably$", "ably"), (r"our$", "or"), (r"ours$", "ors"), (r"oured$", "ored"),
               (r"ise$", "ize"), (r"ised$", "ized"), (r"ises$", "izes"), (r"ising$", "izing"), (r"yse$", "yze"),
               (r"tre$", "ter"), (r"tres$", "ters"), (r"lled$", "led"), (r"lling$", "ling"), (r"ogue$", "og")]


def respell(word):
    """A lyric word in the spelling the pronunciation dictionary knows ("loveable" -> "lovable").

    A word the dictionary does not know is pronounced from its letters - by OpenUTAU, by
    TuneLab Q and by the aligner here - and "loveable" comes out as four syllables
    squeezed into two notes. Only used when the original spelling is unknown and the
    other one is known. A drawn-out word ("ohhh", "yeahhh") is found in the same way.
    """
    key = word.lower()
    drawn_out = re.search(r"([a-z])\1\1", key) is not None
    if not re.fullmatch(r"[a-z]{4,}", key) and not (drawn_out and key.isalpha() and key.isascii()):
        return word
    table = cmu_dictionary()
    if not table or key in table:
        return word
    others = [not_drawn_out(key, table)] if drawn_out else []
    others += [re.sub(pattern, replacement, key) for pattern, replacement in RESPELLINGS] if len(key) >= 4 else []
    for other in others:
        if other and other != key and other in table:
            return (other[0].upper() + other[1:]) if word[:1].isupper() else other
    return word


def not_drawn_out(word, known):
    """A drawn-out word ("ohhh", "goood", "nooooo") as the dictionary knows it, or None.

    A letter written three times or more is tried twice and once. A vowel drawn out at the
    end of the word is one vowel held ("so" -> "sooo"): once comes first there. Anywhere
    else the letter was more likely double already ("good" -> "goood"): twice comes first.
    """
    runs = [(letter, len(list(group))) for letter, group in itertools.groupby(word)]
    long = [i for i, (_, count) in enumerate(runs) if count >= 3]
    if not long or len(long) > 4:
        return None
    orders = [(1, 2) if i == len(runs) - 1 and runs[i][0] in "aeiouy" else (2, 1) for i in long]
    for counts in itertools.product(*orders):
        sizes = dict(zip(long, counts))
        other = "".join(letter * sizes.get(i, count) for i, (letter, count) in enumerate(runs))
        if other in known:
            return other
    return None


def lyric_words(lyrics_text: str):
    """Words of a lyrics sheet, without [Verse]/(section) headers and punctuation."""
    text = re.sub(r"\[[^\]\n]*\]", " ", lyrics_text)
    words = [clean_lyric(part) for w in text.split() for part in split_stutter(w)]
    return [w for w in words if w]


def split_stutter(word):
    """A stutter written with hyphens as the words that are sung: "I-I-I-I" -> I, I, I, I.

    Kept as one word, a stutter is one syllable: it gets one note and the voice sings a
    single held "I". It is split when every piece before the last one repeats the start
    of the last ("no-no-no", "I-I-I'm") and holds a vowel, so it can be sung on a note of
    its own. "b-b-baby" stays one word (a lone consonant is not a syllable), and so do
    ordinary hyphenated words ("oh-h", "ooh-ah", "self-made").
    """
    parts = [p for p in str(word).replace("’", "'").split("-")]
    if len(parts) < 2 or not all(parts):
        return [word]
    last = re.sub(r"[^\w']", "", parts[-1]).lower()
    pieces = [re.sub(r"[^\w']", "", p).lower() for p in parts[:-1]]
    if all(p and last.startswith(p) and re.search(r"[aeiouy]", p) for p in pieces):
        return parts
    return [word]


def align_lyrics(words, correct):
    """Put the provided lyric words onto Whisper's word timings by matching text.

    Matching words keep their timing; mismatched runs share the time span of
    the Whisper words they replace; lyric words Whisper missed entirely are
    inserted only where there is a real gap to put them in. 'matched' tells
    the words whose timing Whisper measured from the ones that were guessed.
    """
    def norm(w):
        return re.sub(r"[^\w]", "", w.lower())

    a = [norm(w["text"]) for w in words]
    b = [norm(w) for w in correct]
    out, skipped = [], 0
    # Out of sound at the end of a recording, Whisper may go on writing: words with no length,
    # one on top of the other. 'pile' is where they begin (four words in less time than four
    # of the shortest notes), after the last word before them that does have a length.
    pile = len(words)
    while pile >= 4 and words[pile - 1]["end"] - words[pile - 4]["start"] < 4 * MIN_NOTE:
        pile -= 1
    if pile < len(words):
        pile = max(0, pile - 3)
        while pile < len(words) and words[pile]["end"] - words[pile]["start"] >= MIN_NOTE:
            pile += 1
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                out.append({"start": words[i]["start"], "end": words[i]["end"], "text": correct[j],
                            "matched": True})
            continue
        if tag == "delete":       # Whisper heard words that are not in the lyrics
            continue
        new = correct[j1:j2]
        if pile <= i1 and pile < len(words) and len(correct) - j1 > 2 * (len(words) - pile) + 3:
            # Lyrics to be placed in that pile, and far more of them left than it has words: the
            # sheet goes on after the recording has ended, and the pile is noise - often words
            # of Whisper's prompt, which are these lyrics, so that some of it even matches the
            # lines that are not sung. Those go too. (A pile at the end of a song is mostly its
            # real last words, written down without a length: with about as many lyric words
            # left as it has words, it is matched as ever.)
            gone = len(correct) - j1
            while out and out[-1]["start"] >= words[pile]["start"]:
                out.pop()
                gone += 1
            skipped += gone
            print(f"  ({gone} lyric words from \"{' '.join(new[:4])} ...\" come after the end of the recording "
                  f"at {words[pile]['start']:.1f}s - the lyrics go on where the recording does not; left out.)")
            break
        if tag == "replace":
            span_start, span_end = words[i1]["start"], words[i2 - 1]["end"]
            # More lyric words than could be sung there even at the shortest note: the sheet
            # goes on where the recording does not (lines after its end, a verse it leaves
            # out), and what Whisper "heard" in their place is noise - at the end of a file
            # it repeats words of its prompt, with no length. Placed anyway, they all start
            # in that instant, and the aligner makes room for them by pushing the words
            # before them off their place: 175 such words at the end of an hour-long
            # recording moved its last 40 seconds.
            # (Whisper draws a word out over what it missed after it: past its first half second,
            # the word before is room as well.)
            room_start = min(words[i1 - 1]["end"], words[i1 - 1]["start"] + 0.5) if i1 > 0 else 0.0
            room_end = words[i2]["start"] if i2 < len(words) else span_end
            # A word or three too many is no sign of that: Whisper gives words it did hear no
            # length at times, and the aligner fits those few in between their neighbours.
            if len(new) - int(max(0.0, room_end - room_start) / MIN_NOTE) > 3:
                skipped += len(new)
                print(f"  ({len(new)} lyric words from \"{' '.join(new[:4])} ...\" have no room in the recording "
                      f"at {span_start:.1f}s - the lyrics go on where the recording does not; left out.)")
                continue
        else:                     # insert: lyric words Whisper did not hear
            span_start = words[i1 - 1]["end"] if i1 > 0 else 0.0
            span_end = words[i1]["start"] if i1 < len(words) else span_start
            if span_end - span_start < 0.15 * len(new):
                skipped += len(new)
                continue
        weights = np.array([max(1, len(w)) for w in new], dtype=float)
        edges = span_start + (span_end - span_start) * np.concatenate([[0], np.cumsum(weights) / weights.sum()])
        for k, w in enumerate(new):
            out.append({"start": float(edges[k]), "end": float(edges[k + 1]), "text": w, "matched": False})
    ratio = matcher.ratio()
    print(f"Lyrics aligned: {len(out)} words placed, {skipped} could not be placed "
          f"(match with transcription: {ratio * 100:.0f}%).")
    if ratio < 0.5:
        print("Warning: the lyrics barely match what Whisper heard - check that they are for "
              "this recording and that --language is right.")
    return out


def cue_agreement(cues, words, shift):
    """How many lyric words Whisper heard inside their own line's time window, with the
    lines moved by `shift` seconds."""
    def norm(w):
        return re.sub(r"[^\w]", "", w.lower())

    starts = np.array([w["start"] for w in words])
    heard = [norm(w["text"]) for w in words]
    total = 0
    for start, end, line in cues:
        a, b = np.searchsorted(starts, [start + shift - CUE_PAD, end + shift + CUE_PAD])
        found = collections.Counter(heard[a:b])
        total += sum((found & collections.Counter(norm(w) for w in line)).values())
    return total


def best_cue_shift(cues, words, shift, reach=20.0):
    """The shift (seconds) at which the timed lyrics agree best with what Whisper heard.

    Timed lyrics found online come from the album recording: a video with a longer or
    shorter intro puts every line several seconds off. Returns (best shift, words matched
    there, words matched at `shift`).
    """
    if not words or not cues:
        return shift, 0, 0
    words = sorted(words, key=lambda w: w["start"])
    at_given = cue_agreement(cues, words, shift)
    coarse = np.arange(shift - reach, shift + reach + 1e-9, 0.25)
    scores = [cue_agreement(cues, words, s) for s in coarse]
    best = float(coarse[int(np.argmax(scores))])
    fine = np.arange(best - 0.25, best + 0.25 + 1e-9, 0.05)
    scores = [cue_agreement(cues, words, s) for s in fine]
    best = float(fine[int(np.argmax(scores))])
    return best, max(scores), at_given


def fit_cues(cues, shift, sung, duration):
    """Caption lines moved onto the vocal file's timeline, or None when they do not fit it.

    shift: seconds to add to a caption time to get the time in the vocal file.
    Lines with no singing under them (spoken, or cut from this vocal file) are left out;
    when too few lines have any, the captions belong to another cut of the song.
    """
    moved = [(start + shift, end + shift, words) for start, end, words in cues]
    fitting = [cue for cue in moved
               if cue[1] > 0.0 and cue[0] < duration
               and sung_seconds(sung, cue[0] - CUE_PAD, cue[1] + CUE_PAD) >= 0.15]
    if len(fitting) < 0.7 * len(moved):
        print(f"The caption times do not fit this vocal file (only {len(fitting)} of {len(moved)} lines have "
              "singing under them) - matching the lyrics by their words instead.")
        return None
    if len(fitting) < len(moved):
        print(f"  {len(moved) - len(fitting)} caption lines have no singing under them and are left out.")
    return fitting


REPEAT_ALIKE = 0.6            # a heard word this much like a word of the line (difflib ratio: "oh" for "ooh") stands for it


def repeat_place(line, at, size, before, first=0, limit=None):
    """Where in a caption line a run of heard words belongs, when the line says those words more than once.

    line: the line's words (normalised). line[at:at + size] were matched to words Whisper
    heard, at the first place that fits; they may stand anywhere from `first` up to (not
    including) `limit`, the words matched before and after them. `before`: what Whisper
    heard between the words matched before these and these, and that is no word of the
    line as written. Whisper spells a drawn-out word its own way ("oh" for "ooh"): such a
    word stands for the line's word in its place, and the matched ones come after it. The
    place is returned at which the most words in `before` are like (REPEAT_ALIKE) the
    line's words standing right before it, each paired with the one as far before; `at`
    itself if no other place has more of them.
    """
    limit = len(line) if limit is None else limit
    places = [b for b in range(first, limit - size + 1) if line[b:b + size] == line[at:at + size]]

    def alike(b):
        return sum(difflib.SequenceMatcher(None, heard, said).ratio() >= REPEAT_ALIKE
                   for heard, said in zip(reversed(before), reversed(line[first:b])))

    best = max(places, key=lambda b: (alike(b), -b), default=at)
    return best if alike(best) > alike(at) else at


def align_cued_lyrics(words, cues):
    """Put caption lines onto the audio by the captions' own time windows.

    A cue says when its line is sung. The words Whisper heard inside that window keep
    Whisper's timing ('matched'); the other words of the line get the stretch of the window
    left over between them ('window'), where the phoneme aligner then finds them. That
    stretch begins HEARD_LENGTH after the start of the heard word before them at the
    latest: Whisper stretches a word it heard over what it missed after it. Words are
    only ever matched inside their own line's window, so a chorus cannot land on the wrong
    repeat and a line Whisper missed still gets sung at the right time. Every word also
    carries its line's window as 'limits': the aligner may not move it out of there, however
    much a breath or a noise before the line looks like its first sound.

    A line that repeats itself ("ooh, ah, ooh, ah, ah") has several places for the words
    Whisper heard of it. The first one is right only if Whisper heard the first repeat; if
    it heard a later one, the word before the line was drawn out over the repeats it had
    missed, and the rest were crammed in behind. What Whisper heard just before them tells
    which place it is (repeat_place).
    """
    def norm(w):
        return re.sub(r"[^\w]", "", w.lower())

    heard = [norm(w["text"]) for w in words]
    out, used, anchored = [], -1, 0
    for number, (start, end, line) in enumerate(cues):
        lo, hi = start - CUE_PAD, end + CUE_PAD
        inside = [i for i in range(used + 1, len(words)) if lo - 0.5 <= words[i]["start"] <= hi + 0.5]
        anchors = {}
        if inside:
            said = [norm(w) for w in line]
            matcher = difflib.SequenceMatcher(None, [heard[i] for i in inside], said, autojunk=False)
            blocks = [block for block in matcher.get_matching_blocks() if block.size]
            free = done = 0                       # the first line word / heard word not yet matched
            for n, block in enumerate(blocks):
                place = repeat_place(said, block.b, block.size, [heard[i] for i in inside[done:block.a]], free,
                                     blocks[n + 1].b if n + 1 < len(blocks) else len(line))
                for k in range(block.size):
                    anchors[place + k] = inside[block.a + k]
                free, done = place + block.size, block.a + block.size
        if anchors:
            used = max(anchors.values())
            anchored += len(anchors)
        entries = []
        for k, text in enumerate(line):
            if k in anchors:
                heard_word = words[anchors[k]]
                a = min(max(heard_word["start"], lo), hi)
                entries.append({"start": a, "end": min(max(heard_word["end"], a + 0.05), hi + 1.0),
                                "text": text, "matched": True, "limits": (lo, hi + 1.0)})
            else:
                entries.append(None)
        k = 0
        while k < len(line):                      # each run of words Whisper did not hear
            if entries[k] is not None:
                k += 1
                continue
            j = k
            while j < len(line) and entries[j] is None:
                j += 1
            # (Whisper stretches a word it heard over what it missed after it: where that word
            # ends says nothing about where these begin.)
            left = min(entries[k - 1]["end"], entries[k - 1]["start"] + HEARD_LENGTH) if k > 0 else lo
            right = entries[j]["start"] if j < len(line) else hi
            if right - left < 0.1 * (j - k):       # no room between the anchors: they are a little off
                middle = 0.5 * (left + right)
                left, right = middle - 0.05 * (j - k) - 0.25, middle + 0.05 * (j - k) + 0.25
            weights = np.array([max(1, len(w)) for w in line[k:j]], dtype=float)
            edges = left + (right - left) * np.concatenate([[0], np.cumsum(weights) / weights.sum()])
            for n, text in enumerate(line[k:j]):
                entries[k + n] = {"start": float(edges[n]), "end": float(edges[n + 1]), "text": text,
                                  "matched": False, "window": (float(left), float(right)),
                                  "limits": (lo, hi + 1.0)}
            k = j
        for entry in entries:
            entry["line"] = number
        out += entries
    previous = 0.0
    for word in out:                              # keep the sung order when windows overlap
        word["start"] = previous = max(word["start"], previous)
        word["end"] = max(word["end"], word["start"] + 0.02)
    print(f"Lyrics placed by the captions' timing: {len(out)} words in {len(cues)} lines; "
          f"{anchored} of them also heard by Whisper at that spot.")
    return out


# ---------------------------------------------------------------------------
# Whisper
# ---------------------------------------------------------------------------

GPU_FAILED = False             # the graphics card failed once: the rest of this run uses the CPU


def gpu_failed(exc):
    """Note that the graphics card failed, and say so. Everything after this runs on the CPU."""
    global GPU_FAILED
    GPU_FAILED = True
    first = (str(exc).strip().splitlines() or [type(exc).__name__])[0][:200]
    print(f"The graphics card failed ({first}) - the CPU does the work instead, for the rest of this run. "
          "To use the CPU on this PC from the start, write cpu in device.txt.")


def whisper_device(requested=None):
    """'cpu', unless this PC asked for its graphics card and its PyTorch can use it.

    Asked for with --device cuda|xpu, the environment variable VOCALSTOUST_DEVICE, or device.txt
    next to the scripts: cuda = an NVIDIA card (or AMD with PyTorch's ROCm build, which answers
    to the same name), xpu = Intel Arc; setup.bat writes it. That file is one PC's own choice:
    a computer without it runs on the CPU - and so does every computer whose card fails.
    """
    choice = requested or os.environ.get("VOCALSTOUST_DEVICE")
    if not choice:
        try:
            choice = read_text_file(Path(__file__).resolve().parent / "device.txt").split()[0]
        except (OSError, IndexError):
            choice = "cpu"
    choice = choice.strip().lower()
    if choice not in ("cuda", "xpu", "gpu") or GPU_FAILED:
        return "cpu"
    import torch
    try:
        for device, usable in (("cuda", choice in ("cuda", "gpu") and torch.cuda.is_available()),
                               ("xpu", choice in ("xpu", "gpu") and hasattr(torch, "xpu") and torch.xpu.is_available())):
            if usable:
                torch.ones(64, 64, device=device).matmul(torch.ones(64, 64, device=device)).sum().item()  # a real use
                return device
    except Exception as exc:                    # a driver or card that reports itself but does not work
        gpu_failed(exc)
        return "cpu"
    print(f"The graphics card ({choice}) was asked for, but this PC's PyTorch cannot use it - using the CPU.")
    return "cpu"


def transcribe_words(audio_path: Path, model_name: str, language, prompt, use_cache=True, device=None):
    """Return (words, language). words = [{'start','end','text'}]."""
    key = f"{model_name}|{language}|{hashlib.sha1((prompt or '').encode()).hexdigest()[:8]}"
    cache = cache_path(audio_path, "whisper", key, ".json")
    data = read_cache(cache, lambda file: json.loads(file.read_text(encoding="utf-8"))) if use_cache else None
    if isinstance(data, dict) and isinstance(data.get("words"), list):
        print(f"Using cached Whisper transcription ({len(data['words'])} words).")
        return data["words"], data.get("language")

    import torch
    import whisper
    device = whisper_device(device)
    print(f"Loading Whisper model '{model_name}' on {device}...")
    try:
        model = whisper.load_model(model_name, device=device)
    except Exception as exc:
        if device == "cpu":
            raise
        gpu_failed(exc)
        device = "cpu"
        model = whisper.load_model(model_name, device="cpu")

    print("Transcribing with Whisper" + (" (this is the slow step on CPU)..." if device == "cpu" else "..."))
    if device != "cpu":      # Windows has no Triton; Whisper's fallback for word timing is fine
        import warnings
        warnings.filterwarnings("ignore", message=".*Triton kernels.*")
    options = dict(
        word_timestamps=True, language=language, task="transcribe",
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), beam_size=5, best_of=5,
        # Feeding Whisper its own output back causes timestamp drift and
        # repetition loops on sung audio.
        condition_on_previous_text=False,
        initial_prompt=prompt or None,
        fp16=(device != "cpu"),
    )
    def run(model):
        try:
            return model.transcribe(str(audio_path), carry_initial_prompt=bool(prompt), **options)
        except TypeError:  # older openai-whisper without carry_initial_prompt
            return model.transcribe(str(audio_path), **options)

    try:
        result = run(model)
    except Exception as exc:                    # out of memory, a driver error, a card it cannot run on ...
        if device == "cpu":
            raise
        gpu_failed(exc)
        del model
        try:
            getattr(torch, device).empty_cache()
        except Exception:                        # a broken card may not even free its memory
            pass
        options["fp16"] = False
        result = run(whisper.load_model(model_name, device="cpu"))

    words = []
    for segment in result["segments"]:
        for w in segment.get("words") or [segment]:
            text = str(w.get("word", w.get("text", ""))).strip()
            words.append({"start": float(w["start"]), "end": float(w["end"]), "text": text})
    if use_cache:
        text = json.dumps({"language": result.get("language"), "words": words})
        write_cache(cache, lambda file: file.write_text(text, encoding="utf-8"))
    return words, result.get("language")


def split_stutter_words(words):
    """Words with a stutter ("I-I-I-I", see split_stutter) as one word per piece, sharing its time evenly."""
    out = []
    for w in words:
        parts = split_stutter(w.get("text", ""))
        if len(parts) == 1:
            out.append(w)
            continue
        start, end = sorted((float(w["start"]), float(w["end"])))
        size = (end - start) / len(parts)
        for k, part in enumerate(parts):
            out.append(dict(w, text=part, start=start + k * size, end=start + (k + 1) * size))
    return out


def clean_words(words):
    """Drop punctuation-only tokens, strip punctuation, fix reversed timings."""
    cleaned = []
    for w in split_stutter_words(words):
        text = clean_lyric(w["text"])
        if not text:
            continue
        start, end = sorted((float(w["start"]), float(w["end"])))
        cleaned.append({"start": start, "end": end, "text": text})
        if "matched" in w:
            cleaned[-1]["matched"] = bool(w["matched"])
        for key in ("window", "limits"):
            if w.get(key):
                cleaned[-1][key] = tuple(w[key])
        if "line" in w:
            cleaned[-1]["line"] = int(w["line"])
    cleaned.sort(key=lambda w: w["start"])
    return cleaned


# ---------------------------------------------------------------------------
# Audio analysis
# ---------------------------------------------------------------------------

def harmonic_power(spec, f0, cols, multiple, sr):
    """Power near `multiple` x f0 in the given spectrum columns."""
    k = np.clip(np.round(f0 * multiple * SPEC_FFT / sr).astype(int), 2, spec.shape[0] - 3)
    return np.max([spec[k + d, cols] for d in (-2, -1, 0, 1, 2)], axis=0) ** 2


def own_harmonics_db(spec, sr, pitch, cols, k=2):
    """Evidence that a voice really sings `pitch` (MIDI), and not a note k times higher.

    Compares the harmonics only `pitch` has (those below k) with the ones it
    shares with k x pitch (k and 2k), per frame in dB. A voice at `pitch`
    scores well above -20 dB; if the real note is k times higher there is
    nothing at the lower harmonics and the score falls to -25 dB and below.
    """
    f0 = 440.0 * 2 ** ((np.asarray(pitch, dtype=float) - 69) / 12)
    own = np.max([harmonic_power(spec, f0, cols, m, sr) for m in range(1, k)], axis=0)
    shared = np.maximum(harmonic_power(spec, f0, cols, k, sr), harmonic_power(spec, f0, cols, 2 * k, sr))
    return 10 * np.log10((own + 1e-12) / (shared + 1e-12))


def pitch_segments(midi, valid):
    """[(start, end)] stretches of pitched frames without a jump of 3+ semitones inside."""
    segments = []
    for s, e in runs_of(valid):
        jumps = (np.flatnonzero(np.abs(np.diff(midi[s:e])) >= 3.0) + s + 1).tolist()
        edges = [s] + jumps + [e]
        segments += list(zip(edges, edges[1:]))
    return segments


def repair_pitch(midi, db, spec, sr):
    """Clean the pitch tracker's output. Returns (midi, rejected, stats).

    NaN in midi = no usable pitch; `rejected` marks frames that are not the
    singer at all.

    1. Subharmonic errors: with stacked harmonies or a rough voice the tracker
       can report a note an octave low. Then there is (almost) nothing at the
       reported fundamental, which never happens with a genuinely low note.
    2. Harmonic jumps: a short stretch that sits an octave or a twelfth away
       from what surrounds it, where the spectrum also supports the surrounding
       note, is folded back onto it.
    3. Sound outside the singer's range: quiet = not the singer (instrument
       bleed, rumble); loud = pitch unknown.
    4. A short, quiet excursion between two notes that agree with each other
       (a blip of bleed or a voice crack) is dropped.
    """
    midi = midi.copy()
    rejected = np.zeros(len(midi), dtype=bool)
    stats = {"raised": 0, "folded": 0, "bleed": 0}
    peak = np.percentile(db, 95)
    reach = int(0.75 / FRAME_SEC)

    sure = np.isfinite(midi) & (db > peak - 15.0)         # frames that are certainly the lead voice
    if np.count_nonzero(sure) < 50:
        return midi, rejected, stats
    low, high = np.percentile(midi[sure], [1, 99])
    low, high = low - 3.0, high + 3.0

    # 1. On its own, only a fundamental that is all but missing proves an octave error (in a
    #    chorus of voices a weak one just means the upper voice is louder); see also step 2.
    for a, b in pitch_segments(midi, np.isfinite(midi)):
        cols = np.arange(a, b)
        if b - a >= 3 and np.median(midi[a:b]) + 12 <= high \
                and np.median(own_harmonics_db(spec, sr, midi[a:b], cols)) < OCTAVE_EVIDENCE_DB - 8.0:
            midi[a:b] += 12
            stats["raised"] += b - a

    for _ in range(2):                                    # 2. short harmonic jumps
        segments = pitch_segments(midi, np.isfinite(midi))
        for i, (a, b) in enumerate(segments):
            if (b - a) * FRAME_SEC >= 0.5:
                continue
            pitch = float(np.median(midi[a:b]))
            references = []
            if i > 0 and segments[i - 1][1] == a and a - segments[i - 1][0] >= b - a:
                references.append(float(np.median(midi[max(segments[i - 1][0], a - reach):a])))
            if i + 1 < len(segments) and segments[i + 1][0] == b and segments[i + 1][1] - b >= b - a:
                references.append(float(np.median(midi[b:min(segments[i + 1][1], b + reach)])))
            around = np.concatenate([midi[max(0, a - reach):a], midi[b:b + reach]])
            around = around[np.isfinite(around)]
            if len(around) >= 8:
                references.append(float(np.median(around)))
            cols = np.arange(a, b)
            for reference in references:
                shift = next((h for h in (12, 19, 24) if abs(abs(pitch - reference) - h) <= 1.5), None)
                if shift is None:
                    continue
                k = {12: 2, 19: 3, 24: 4}[shift]
                if pitch > reference:        # tracked a harmonic: is the lower note really there?
                    target = midi[a:b] - shift
                    real = np.median(own_harmonics_db(spec, sr, target, cols, k)) >= OCTAVE_EVIDENCE_DB
                else:                        # tracked a subharmonic: is the tracked note really absent?
                    target = midi[a:b] + shift
                    real = np.median(own_harmonics_db(spec, sr, midi[a:b], cols, k)) < OCTAVE_EVIDENCE_DB
                if real and low <= np.median(target) <= high:
                    midi[a:b] = target
                    stats["folded"] += b - a
                    break

    outside = np.isfinite(midi) & ((midi < low) | (midi > high))      # 3. not in the singer's range
    rejected |= outside & (db < peak - 12.0)
    stats["bleed"] += int(np.count_nonzero(outside & (db < peak - 12.0)))
    midi[outside] = np.nan

    near = int(0.3 / FRAME_SEC)                                        # 4. quiet blips inside a phrase
    for a, b in pitch_segments(midi, np.isfinite(midi)):
        if (b - a) * FRAME_SEC >= 0.35:
            continue
        left, right = np.arange(max(0, a - near), a), np.arange(b, min(len(midi), b + near))
        left, right = left[np.isfinite(midi[left])], right[np.isfinite(midi[right])]
        if len(left) < 3 or len(right) < 3:
            continue
        p, pl, pr = np.median(midi[a:b]), np.median(midi[left]), np.median(midi[right])
        around_level = np.median(db[np.concatenate([left, right])])
        if abs(pl - pr) <= 4 and min(abs(p - pl), abs(p - pr)) >= 7 and np.median(db[a:b]) <= around_level - 8:
            midi[a:b] = np.nan
            rejected[a:b] = True
            stats["bleed"] += b - a
    return midi, rejected, stats


def fallback_pitch(spec, sr, midi, need):
    """Estimate the note by harmonic summation for frames the tracker gave up on.

    Used for loud, clearly voiced audio without a trackable pitch (several
    voices at once). Candidates are limited to the singer's own range. On its
    own such an estimate easily lands an octave or a fifth off, so the path
    through each stretch prefers to stay where it is and to connect to the
    pitch tracked just before and after. The result is whole notes: it finds
    the note, not the fine curve.
    """
    out = np.full(len(midi), np.nan)
    known = midi[np.isfinite(midi)]
    if len(known) < 50 or not need.any():
        return out
    low, high = np.percentile(known, 2) - 1, np.percentile(known, 98) + 1
    candidates = np.arange(low, high + 1e-6, 0.25)
    freqs = 440.0 * 2 ** ((candidates - 69) / 12)
    bins = [np.round(freqs * h * SPEC_FFT / sr).astype(int) for h in range(1, 9)]
    move = 0.25 * np.abs(candidates[:, None] - candidates[None, :])     # cost of changing pitch
    reach = int(0.25 / FRAME_SEC)
    for s, e in runs_of(need):
        magnitude = np.sqrt(spec[:, s:e])
        salience = np.zeros((len(candidates), e - s))
        for h, k in enumerate(bins):
            inside = k < spec.shape[0] - 1
            salience[inside] += (0.8 ** h) * magnitude[k[inside]]
        salience /= salience.max(axis=0, keepdims=True) + 1e-9
        before = midi[max(0, s - reach):s]
        after = midi[e:e + reach]
        before, after = before[np.isfinite(before)], after[np.isfinite(after)]
        score = salience[:, 0].copy()
        if len(before):
            score -= 0.25 * np.abs(candidates - before[-1])
        back = np.zeros((e - s, len(candidates)), dtype=np.int32)
        for t in range(1, e - s):
            options = score[None, :] - move                # options[j, i]: reach candidate j from i
            back[t] = options.argmax(axis=1)
            score = options.max(axis=1) + salience[:, t]
        if len(after):
            score -= 0.25 * np.abs(candidates - after[0])
        path = np.empty(e - s, dtype=int)
        path[-1] = int(score.argmax())
        for t in range(e - s - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        out[s:e] = np.round(candidates[path])
    return out


def extract_pitch(y, sr, audio_path: Path, use_cache=True):
    """Return (midi, sung, db, flat).

    midi: per-frame pitch in MIDI semitones (NaN when not sung); sung: cleaned
    mask of frames that are actually sung; db: frame loudness; flat: frames
    whose pitch is only a whole-note estimate (the tracker could not follow).
    """
    cache = cache_path(audio_path, "pitch", f"{HOP_LENGTH}|{FRAME_LENGTH}|v2", ".npz")
    def cached(file):
        with open(file, "rb") as handle, np.load(handle) as data:
            return data["f0"], data["voiced"]

    found = read_cache(cache, cached) if use_cache else None
    if found is not None:
        print("Using cached pitch track.")
        f0, voiced = found
    else:
        print("Extracting pitch with pyin (takes a while on long files)...")
        f0, voiced, _ = librosa.pyin(
            y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"),
            hop_length=HOP_LENGTH, sr=sr, frame_length=FRAME_LENGTH, fill_na=np.nan,
        )
        if use_cache:
            write_cache(cache, lambda file: np.savez_compressed(file, f0=f0, voiced=voiced))

    rms = librosa.feature.rms(y=y, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    spec = np.abs(librosa.stft(y, n_fft=SPEC_FFT, hop_length=HOP_LENGTH))
    n = min(len(f0), len(rms), spec.shape[1])
    f0, voiced, rms, spec = f0[:n], voiced[:n], rms[:n], spec[:, :n]
    db = 20 * np.log10(np.maximum(rms, 1e-7))
    peak = np.percentile(db, 95)

    # Energy gate: pyin happily "hears" pitch in reverb tails and bleed.
    ok = voiced & (db > peak - 40.0) & np.isfinite(f0)
    midi = np.full(n, np.nan)
    midi[ok] = 69 + 12 * np.log2(f0[ok] / 440.0)
    midi, rejected, stats = repair_pitch(midi, db, spec, sr)
    sung = clean_mask(np.isfinite(midi), fill=3, min_run=5)
    midi[~sung] = np.nan

    # Loud, voiced-sounding audio the tracker could not follow at all.
    freqs = librosa.fft_frequencies(sr=sr, n_fft=SPEC_FFT)
    band = (freqs >= 70) & (freqs <= 1500)
    low_db = 10 * np.log10((spec[band] ** 2).sum(axis=0) + 1e-12)
    reference = np.median(low_db[sung]) if sung.any() else low_db.max()
    need = ~sung & ~rejected & (low_db > reference - 12.0) & (db > peak - 20.0)
    need = clean_mask(need, fill=3, min_run=13) & ~rejected
    estimate = fallback_pitch(spec, sr, midi, need)
    flat = need & np.isfinite(estimate)
    midi[flat] = estimate[flat]
    sung = sung | flat

    report = []
    if stats["raised"]:
        report.append(f"raised {stats['raised'] * FRAME_SEC:.1f}s that was tracked an octave low")
    if stats["folded"]:
        report.append(f"fixed {stats['folded'] * FRAME_SEC:.1f}s of octave/harmonic jumps")
    if stats["bleed"]:
        report.append(f"ignored {stats['bleed'] * FRAME_SEC:.1f}s of quiet sound that is not the singer")
    if flat.any():
        report.append(f"estimated the note for {np.count_nonzero(flat) * FRAME_SEC:.1f}s of loud singing "
                      "with no clear pitch")
    if report:
        print("Pitch check: " + "; ".join(report) + ".")
    return midi, sung, db, flat


def note_name(midi_note):
    """60 -> 'C4'."""
    m = int(round(float(midi_note)))
    return ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")[m % 12] + str(m // 12 - 1)


def voice_kind(text):
    """'female', 'male', 'neutral', 'high' or 'deep' for any of their names, else None."""
    key = re.sub(r"[\s_\-]+", " ", (text or "").strip().lower())
    key = VOICE_ALIASES.get(key, key)
    return key if key in VOICE_RANGES else None


def parse_voice_range(text):
    """A kind of voice or two notes such as 'F3-E5' -> (low, high, description); None if it is neither."""
    kind = voice_kind(text)
    if kind:
        low, high = VOICE_RANGES[kind]
        return low, high, f"{VOICE_KINDS[kind]} ({note_name(low)}-{note_name(high)})"
    found = re.findall(r"[a-g][#b]?\d", (text or "").lower())
    if len(found) == 2:
        try:
            low, high = sorted(float(librosa.note_to_midi(n)) for n in found)
        except Exception:
            return None
        if high - low >= 12:
            return low, high, f"a voice that sings {note_name(low)}-{note_name(high)}"
    return None


def read_voice_ranges(script_dir):
    """voice_ranges.txt next to the scripts -> {voice id in lower case: what its line says}."""
    table = {}
    try:
        lines = read_text_file(Path(script_dir) / "voice_ranges.txt").splitlines()
    except OSError:
        return table
    for line in lines:
        found = re.match(r"^\s*([^#].*?)\s*[:=]\s*([^:=]+?)\s*$", line)
        if found:
            table[found.group(1).lower()] = found.group(2)
    return table


def remember_voice_range(script_dir, voice_id, value):
    """Add the line '<voice id>: <value>' to voice_ranges.txt (the file is made if it is not there)."""
    path = Path(script_dir) / "voice_ranges.txt"
    text = read_text_file(path) if path.exists() else (
        "# The register covers are sung in.\n"
        "#   default: vocals   - as the original vocals (only octave flips inside phrases are folded back)\n"
        "#   default: voice    - gendered pitch: each voice's line below; female, male, neutral, high, deep\n"
        "#                       or two notes such as F3-E5 work as the default too, and off = no change\n"
        "# female F3-E5, male G2-A4, neutral (gender-neutral) C3-C5, high (very high female) A3-A5,\n"
        "# deep (very deep male) D2-E4. In the voice mode a voice without a line is treated as female.\n"
        "default: vocals\n")
    if text and not text.endswith("\n"):
        text += "\n"
    path.write_text(text + f"{voice_id}: {value}\n", encoding="utf-8")


def cover_voice_ids(singer, tunelab_voice="auto"):
    """The ids the cover voice may go by: the OpenUTAU singer's and the TuneLab Q voice's."""
    ids = [singer["id"]] if singer and singer.get("id") else []
    if tunelab_voice and tunelab_voice != "auto":
        ids.append(tunelab_voice)
    else:
        try:
            import tunelab_project as tlq
            voices = tlq.find_tunelab_voices()
            if len(voices) == 1:
                ids.append(voices[0])
        except Exception:
            pass
    return list(dict.fromkeys(ids))


VOCALS_MODE = ("vocals", "vocal", "original", "as sung", "song")
VOICE_MODE = ("voice", "per voice", "gendered", "gender")


def default_pitch_mode(script_dir):
    """This PC's pitch mode when none is asked for: the 'default:' line of voice_ranges.txt, else vocals."""
    entry = read_voice_ranges(script_dir).get("default", "vocals").strip().lower()
    return entry or "vocals"


def cover_voice_range(requested, voice_ids, script_dir):
    """How the melody's register is set: 'vocals', a range (low, high, description), or None.

    'vocals' (the default): the cover sings in the register of the original vocals - only octave
    flips inside phrases (doubled vocals, tracking jumps) are folded back. A kind of voice
    (female, male, neutral, high, deep) or two notes such as F3-E5: the melody is moved by
    octaves into that range (gendered pitch). 'voice': the cover voice's own line in
    voice_ranges.txt ("YourVoice: female"), female if it has none. 'off' (None): every note stays
    exactly where it was tracked. --voice-range wins; else the 'default:' line of voice_ranges.txt.
    """
    requested = (requested or "auto").strip()
    if requested.lower() == "auto":
        requested = default_pitch_mode(script_dir)
    if requested.lower() in ("off", "none", "no"):
        return None
    if requested.lower() in VOCALS_MODE:
        return "vocals"
    if requested.lower() not in VOICE_MODE:
        found = parse_voice_range(requested)
        if found is None:
            print(f"--voice-range '{requested}' is not understood (vocals, voice, female, male, neutral, high, deep, "
                  "two notes like F3-E5, or off); the cover keeps the register of the original vocals.")
            return "vocals"
        return found
    table = read_voice_ranges(script_dir)
    for voice_id in voice_ids:
        entry = table.get(voice_id.lower())
        if entry is None:
            continue
        if entry.lower() in ("off", "none", "no"):
            return None
        if entry.lower() in VOCALS_MODE:
            return "vocals"
        found = parse_voice_range(entry)
        if found is not None:
            return found
        print(f"voice_ranges.txt: '{entry}' for the voice '{voice_id}' is not understood.")
    if voice_ids:
        print(f"voice_ranges.txt has no line for the voice '{voice_ids[0]}': treating it as a female voice. "
              f"If it is not, add e.g.  {voice_ids[0]}: male  there (male, neutral, high, deep, or two notes "
              "like F3-E5), or pass --voice-range.")
    return parse_voice_range("female")


def lower_octave_db(spec, sr, pitch, cols):
    """How strongly the octave below `pitch` (MIDI, per frame) sounds as well, in dB.

    A voice an octave down has harmonics between those of the tracked note (its 1st, 3rd,
    5th); the even ones coincide. Alone, a voice at `pitch` leaves the odd ones empty
    (-20 dB and less); when vocals are doubled an octave apart both sets are there.
    """
    f0 = 440.0 * 2 ** ((np.asarray(pitch, dtype=float) - 12 - 69) / 12)
    odd = sum(harmonic_power(spec, f0, cols, m, sr) for m in (1, 3, 5))
    even = sum(harmonic_power(spec, f0, cols, m, sr) for m in (2, 4, 6))
    return 10 * np.log10((odd + 1e-12) / (even + 1e-12))


def fold_octave_flips(midi, flat, spec, sr):
    """Keep each phrase in one octave. Returns (midi, frames moved down, frames moved up).

    Vocals doubled an octave apart, a high layer answered by a low one, or a tracker caught
    between the two make the pitch flip up and down by an octave or more inside a phrase -
    sung by one voice that is a yodel or a voice crack. Every stretch of pitch may move by
    an octave so that phrases stay connected and near the middle of the melody:

    - down: cheap where the lower octave is in the recording as well. A high note with
      nothing an octave below it was really sung up there and stays.
    - up: a low stretch always "contains" its upper octave, so the audio cannot tell; it
      moves up when that removes a leap of an octave or more to the notes around it
      (harmonies a fifth apart are tracked an octave below the lower one).
    - either way where the pitch was only an estimate, and for very short stretches.
    """
    midi = midi.copy()
    finite = np.isfinite(midi)
    segments = pitch_segments(midi, finite)
    if len(segments) < 2:
        return midi, 0, 0
    tracked = finite & ~flat
    middle = float(np.median(midi[tracked if np.count_nonzero(tracked) >= 50 else finite]))
    shifts = (0.0, -12.0, 12.0)

    # How far to trust a clearly tracked stretch depends on the recording. One voice singing
    # a melody jumps an octave now and then; vocals doubled an octave apart flip all the time.
    flips = 0
    for (a0, b0), (a1, b1) in zip(segments, segments[1:]):
        if (a1 - b0) * FRAME_SEC <= 0.35:
            leap = abs(np.median(midi[a1:min(b1, a1 + 20)]) - np.median(midi[max(a0, b0 - 20):b0]))
            flips += 10.0 <= leap <= 14.0
    rate = flips / max(0.5, np.count_nonzero(finite) * FRAME_SEC / 60.0)        # octave flips per minute sung
    doubledness = float(np.clip((rate - REGISTER_FLIPS) / (2.0 * REGISTER_FLIPS), 0.0, 1.0))

    info = []
    for a, b in segments:
        seg, edge, seconds = midi[a:b], min(20, b - a), (b - a) * FRAME_SEC
        cols = np.arange(a, b)
        loose = bool(np.mean(flat[a:b]) > 0.5) or seconds < 0.4          # an estimate, or too short to tell
        doubled = float(np.median(lower_octave_db(spec, sr, seg, cols))) >= DOUBLED_DB
        own = float(np.median(own_harmonics_db(spec, sr, seg, cols)))
        hollow = own < OCTAVE_EVIDENCE_DB                                # its own harmonics are missing: an octave low
        # In a recording that flips octaves all the time, a tracked stretch may move up the
        # more easily the weaker its own harmonics are; a full-bodied low note stays.
        up = 1.0 - doubledness * (1.0 - float(np.clip((own - OCTAVE_EVIDENCE_DB) / 16.0, 0.05, 1.0)))
        pitch = float(np.median(seg))
        unary = []
        for k in shifts:
            cost = seconds * REGISTER_FAR * max(0.0, abs(pitch + k - middle) - REGISTER_SPAN)
            if k and ((k < 0 and doubled) or (k > 0 and hollow)):
                cost += seconds * REGISTER_DOUBLED                       # the recording itself says so
            elif k and loose:
                cost += REGISTER_LOOSE + seconds * REGISTER_DOUBLED      # only if it clearly helps the line
            elif k:
                cost += (REGISTER_FIXED + seconds * REGISTER_SHIFT) * (up if k > 0 else REGISTER_DOWN)
            unary.append(cost)
        info.append((float(np.median(seg[:edge])), float(np.median(seg[-edge:])), unary))

    cost, back = list(info[0][2]), []
    for i in range(1, len(segments)):
        head, _, unary = info[i]
        tail = info[i - 1][1]
        gap = (segments[i][0] - segments[i - 1][1]) * FRAME_SEC
        weight = REGISTER_LEAP * (1.0 if gap <= 0.35 else 0.3 if gap <= 2.0 else 0.0)
        new, choice = [], []
        for j, k in enumerate(shifts):
            leaps = [abs(head + k - tail - shifts[q]) for q in range(3)]
            options = [cost[q] + weight * (max(0.0, leap - 7.0) + REGISTER_WIDE * max(0.0, leap - 11.0))
                       for q, leap in enumerate(leaps)]
            best = int(np.argmin(options))
            new.append(options[best] + unary[j])
            choice.append(best)
        cost = new
        back.append(choice)
    state = int(np.argmin(cost))
    chosen = [state]
    for choice in reversed(back):
        state = choice[state]
        chosen.append(state)
    chosen.reverse()

    down = up = 0
    for (a, b), state in zip(segments, chosen):
        if shifts[state]:
            midi[a:b] += shifts[state]
            down += (b - a) if shifts[state] < 0 else 0
            up += (b - a) if shifts[state] > 0 else 0
    return midi, down, up


def keep_register(y, sr, midi, flat):
    """'vocals' mode: the melody stays in the original singer's register. Returns (midi, range, message).

    Only octave flips inside phrases are folded back (see fold_octave_flips) - one voice
    cannot sing doubled vocals an octave apart. The range returned is the singer's own
    (5th to 95th percentile), for placing spoken lines.
    """
    finite = np.isfinite(midi)
    if np.count_nonzero(finite) < 50:
        return midi.copy(), None, None
    spec = np.abs(librosa.stft(y, n_fft=SPEC_FFT, hop_length=HOP_LENGTH))
    n = min(len(midi), spec.shape[1])
    head, down, up = fold_octave_flips(midi[:n], np.asarray(flat[:n], dtype=bool), spec, sr)
    midi = np.concatenate([head, midi[n:]])
    low, high = np.percentile(midi[np.isfinite(midi)], [5, 95])
    label = f"the original vocals ({note_name(low)}-{note_name(high)})"
    flips = f": {(down + up) * FRAME_SEC:.1f}s of octave flips inside phrases folded back (doubled vocals; " \
            "one voice would yodel)" if down or up else ""
    return midi, (float(low), float(high), label), f"Register as sung in {label}{flips}."


def fit_register(y, sr, midi, flat, voice_range):
    """Put the melody in one register that the cover voice can sing. Returns (midi, message).

    The cover voice is one singer with its own range; the recording often is not:

    1. Octave flips inside phrases are folded away (see fold_octave_flips).
    2. The original singer may sit in another register altogether (a man's song for a
       woman's voice or the other way round): the whole song moves by octaves until the
       bulk of it fits the voice.
    3. A phrase that is still clearly out of the voice's reach moves by an octave as a
       whole, which keeps its melody intact.
    """
    finite = np.isfinite(midi)
    if np.count_nonzero(finite) < 50:
        return midi.copy(), None
    low, high, label = voice_range
    spec = np.abs(librosa.stft(y, n_fft=SPEC_FFT, hop_length=HOP_LENGTH))
    n = min(len(midi), spec.shape[1])
    head, down, up = fold_octave_flips(midi[:n], np.asarray(flat[:n], dtype=bool), spec, sr)
    midi = np.concatenate([head, midi[n:]])

    p15, p50, p85 = np.percentile(midi[finite], [15, 50, 85])

    def overshoot(shift):             # how far the bulk of the singing lies outside the range
        return max(0.0, low - p15 - shift) + max(0.0, p85 + shift - high)

    song_shift = min((0, 12, -12, 24, -24), key=lambda s: (overshoot(s), abs(p50 + s - 0.5 * (low + high))))
    if overshoot(0) - overshoot(song_shift) < 2.0:
        song_shift = 0

    def excess(pitch, shift):         # semitones x seconds outside the range
        pitch = pitch + shift
        return float(np.sum(np.maximum(0.0, low - pitch) + np.maximum(0.0, pitch - high))) * FRAME_SEC

    phrases = []
    for a, b in runs_of(finite):
        if phrases and (a - phrases[-1][1]) * FRAME_SEC <= 0.25:
            phrases[-1][1] = b
        else:
            phrases.append([a, b])
    phrases = [np.arange(a, b)[finite[a:b]] for a, b in phrases]

    def phrase_shifts(base):          # the octave each phrase needs on top of the song's shift
        out = []
        for inside in phrases:
            pitch = midi[inside] + base
            now, shift = excess(pitch, 0), 0
            if now >= max(REGISTER_EXCESS, 0.3 * len(inside) * FRAME_SEC):
                best = min((-12, 12), key=lambda s: excess(pitch, s))
                if excess(pitch, best) <= 0.4 * now:
                    shift = best
            out.append(shift)
        return out

    shifts = phrase_shifts(song_shift)
    for direction in (-12, 12):       # when most of the song has to move, all of it moves: one register
        going = sum(len(p) for p, s in zip(phrases, shifts) if s == direction)
        if going > 0.5 * np.count_nonzero(finite):
            song_shift += direction
            shifts = phrase_shifts(song_shift)
            break
    moved = {-12: 0, 12: 0}
    midi[finite] += song_shift
    for inside, shift in zip(phrases, shifts):
        if shift:
            midi[inside] += shift
            moved[shift] += len(inside)

    parts = []
    if song_shift:
        octaves = abs(song_shift) // 12
        parts.append(f"the whole song moved {octaves} octave{'s' if octaves > 1 else ''} "
                     f"{'up' if song_shift > 0 else 'down'} (the original singer is "
                     f"{'lower' if song_shift > 0 else 'higher'} than this voice)")
    if down or up:
        parts.append(f"{(down + up) * FRAME_SEC:.1f}s of octave flips inside phrases folded back "
                     "(doubled vocals; one voice would yodel)")
    for shift, word in ((-12, "down"), (12, "up")):
        if moved[shift]:
            parts.append(f"{moved[shift] * FRAME_SEC:.1f}s of phrases out of the voice's reach moved an octave {word}")
    return midi, f"Register for {label}: " + ("; ".join(parts) if parts else "the melody already fits") + "."


def drop_lead_ins(midi, sung, db):
    """Take quiet sounds that run straight into a much louder phrase out of the singing.

    A pitched sound 18 dB or more below the track's level that is followed, within 0.15 s,
    by singing at least 15 dB louder is not the start of that phrase: no voice gets that
    much louder in an instant. It is a breath, a riser or bleed from an instrument, and a
    word placed on it comes out as a yelp. Returns (midi, sung, seconds dropped).
    """
    midi, sung = midi.copy(), sung.copy()
    peak = np.percentile(db, 95)
    reach, dropped = int(round(0.15 / FRAME_SEC)), 0
    for _ in range(3):
        segments = pitch_segments(midi, np.isfinite(midi))
        levels = [float(np.median(db[a:b])) for a, b in segments]
        found = False
        for i in range(len(segments) - 1):
            a, b = segments[i]
            if levels[i] <= peak - 18.0 and segments[i + 1][0] - b <= reach and levels[i + 1] >= levels[i] + 15.0:
                midi[a:b] = np.nan
                sung[a:b] = False
                dropped += b - a
                found = True
        if not found:
            break
    return midi, sung, dropped * FRAME_SEC


def drop_noise(y, sr, midi, sung, db, flat):
    """Take gasps, loud breaths and hisses that were given a note out of the singing.

    A dramatic breath or a long "s" has no pitch, but the tracker - or the estimate made
    for loud singing without a clear pitch - puts one on it, often a very high one, and a
    word placed there comes out as a yelp. Such a stretch is as noise-like as a whisper
    (spectral flatness above NOISE_FLATNESS between 300 Hz and 4 kHz) and does not carry
    on the note of clearly tracked singing right next to it. Breathy singing stays: it
    stays on its note. Returns (midi, sung, seconds dropped).
    """
    power = np.abs(librosa.stft(y, n_fft=SPEC_FFT, hop_length=HOP_LENGTH)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=SPEC_FFT)
    part = power[(freqs >= 300) & (freqs <= 4000)] + 1e-12
    flatness = np.exp(np.mean(np.log(part), axis=0)) / np.mean(part, axis=0)       # 0 = clear tones, 1 = white noise
    n = min(len(midi), len(flatness))
    midi, sung = midi.copy(), sung.copy()
    peak = np.percentile(db, 95)
    reach, edge = int(round(0.15 / FRAME_SEC)), int(round(0.2 / FRAME_SEC))
    segments = pitch_segments(midi[:n], np.isfinite(midi[:n]))
    noisy = [float(np.median(flatness[a:b])) > NOISE_FLATNESS for a, b in segments]
    kept = [not flag for flag in noisy]                # noise-like stretches must be vouched for

    def vouches(j, i):                                 # does stretch j carry on into noise-like stretch i?
        (c, d), (a, b) = segments[j], segments[i]
        gap = a - d if j < i else c - b
        if gap > reach or np.median(db[c:d]) <= peak - 15.0 or np.mean(flat[c:d]) > 0.5:
            return False
        if j < i:
            theirs, mine = np.median(midi[max(c, d - edge):d]), np.median(midi[a:min(b, a + edge)])
        else:
            theirs, mine = np.median(midi[c:min(d, c + edge)]), np.median(midi[max(a, b - edge):b])
        return bool(abs(theirs - mine) <= 2.5)

    changed = True
    while changed:
        changed = False
        for i in range(len(segments)):
            if kept[i]:
                continue
            if any(0 <= j < len(segments) and kept[j] and vouches(j, i) for j in (i - 1, i + 1)):
                kept[i] = changed = True
    # A gasp is more than its noisiest part: what runs straight on after it and has no
    # clear pitch either (only an estimate) is the rest of the same breath. (Not what comes
    # before it: a sung note often ends in breath, and that note is singing.)
    touch, long_enough = int(round(0.05 / FRAME_SEC)), int(round(0.2 / FRAME_SEC))
    gasp = [not keep and b - a >= long_enough for (a, b), keep in zip(segments, kept)]
    for i in range(1, len(segments)):
        a, b = segments[i]
        if kept[i] and gasp[i - 1] and np.mean(flat[a:b]) > 0.5 and a - segments[i - 1][1] <= touch:
            kept[i], gasp[i] = False, True
    dropped = 0
    for (a, b), keep in zip(segments, kept):
        if not keep:
            midi[a:b] = np.nan
            sung[a:b] = False
            dropped += b - a
    return midi, sung, dropped * FRAME_SEC


def drop_pitch_blips(midi):
    """Take out pitch excursions that are too quick to be sung. Returns (midi, how many).

    A stretch of at most 0.1 s that is cut off from what surrounds it by sudden jumps of
    2.5 semitones or more is a tracking glitch or a crack in the original voice; copied
    onto a clean synthetic voice it is an audible crack. In the middle of a note it is
    bridged; between two notes each half joins its side; at the very start or end of a
    sung stretch (there up to 0.2 s) it takes the pitch next to it. The same goes for a
    scrap of pitch that stands alone in the short break between two stretches on one note.
    """
    midi = midi.copy()
    short, count = int(round(0.10 / FRAME_SEC)), 0
    near = int(round(0.15 / FRAME_SEC))
    holes = np.zeros(len(midi), dtype=bool)                # a few missing frames do not end a stretch
    for s, e in runs_of(~np.isfinite(midi)):
        if 0 < s and e < len(midi) and e - s <= 4:
            midi[s:e] = midi[s - 1]
            holes[s:e] = True
    for s, e in runs_of(np.isfinite(midi)):
        if e - s > short + 2:
            continue
        before = np.flatnonzero(np.isfinite(midi[max(0, s - near):s]))
        after = np.flatnonzero(np.isfinite(midi[e:e + near]))
        if not len(before) or not len(after):
            continue
        left, right = midi[max(0, s - near) + before[-1]], midi[e + after[0]]
        if abs(left - right) <= 2.5 and abs(np.median(midi[s:e]) - 0.5 * (left + right)) >= 4.0:
            midi[s:e] = np.linspace(left, right, e - s + 2)[1:-1]
            count += 1
    for s, e in runs_of(np.isfinite(midi)):
        for _ in range(200):
            jumps = (np.flatnonzero(np.abs(np.diff(midi[s:e])) >= 2.5) + s + 1).tolist()
            edges = [s] + jumps + [e]
            pieces = list(zip(edges, edges[1:]))
            lengths = [b - a for a, b in pieces]
            changed = False
            for i, (a, b) in enumerate(pieces):
                if b - a > (short if 0 < i < len(pieces) - 1 else 2 * short):
                    continue
                before = midi[a - 1] if i > 0 else None
                after = midi[b] if i + 1 < len(pieces) else None
                longer_before = i > 0 and lengths[i - 1] > b - a
                longer_after = i + 1 < len(pieces) and lengths[i + 1] > b - a
                if before is not None and after is not None:
                    if not (longer_before and longer_after):
                        continue
                    if abs(before - after) <= 1.5:
                        midi[a:b] = np.linspace(before, after, b - a + 2)[1:-1]
                    else:
                        half = a + (b - a) // 2
                        midi[a:half], midi[half:b] = before, after
                elif before is not None and lengths[i - 1] >= 2 * (b - a):
                    midi[a:b] = before
                elif after is not None and lengths[i + 1] >= 2 * (b - a):
                    midi[a:b] = after
                else:
                    continue
                count += 1
                changed = True
                break                                      # the pieces have changed: look again
            if not changed:
                break
    midi[holes] = np.nan
    return midi, count


def background_mask(db, sung):
    """Frames where the singing is far in the background (a distant chant, a faded outro).

    Background vocals are usually several voices deep in reverb: their fine pitch movement
    is not a performance to copy. There the notes are kept simple and the cover voice sings
    them with its own pitch model (and the mix keeps them as quiet as the original's).
    """
    from scipy.ndimage import median_filter
    level = median_filter(db, size=2 * int(0.4 / FRAME_SEC) + 1, mode="nearest")
    quiet = sung & (level < np.percentile(db, 95) + BACKGROUND_DB)
    return clean_mask(quiet, fill=int(0.15 / FRAME_SEC), min_run=int(0.6 / FRAME_SEC)) & sung


def voiced_onsets(y, sr, sung):
    """Precise start time (seconds) of every sung stretch; NaN where the start is not a clean rise.

    pyin's analysis frames are 93 ms long, so its voicing starts tens of
    milliseconds early. This follows the 70-1500 Hz energy, where voicing
    lives, in 12 ms windows and finds where each stretch really rises to its
    sustained level.
    """
    import scipy.signal
    sos = scipy.signal.butter(4, [70, 1500], btype="band", fs=sr, output="sos")
    band = scipy.signal.sosfiltfilt(sos, np.asarray(y, dtype=np.float64))
    window = scipy.signal.windows.hann(max(8, int(0.012 * sr)))
    hop = max(1, int(0.002 * sr))
    energy = scipy.signal.fftconvolve(band ** 2, window / window.sum(), mode="same")[::hop]
    env = 10 * np.log10(np.maximum(energy, 1e-14))
    dt = hop / sr
    onsets = []
    for s, e in runs_of(sung):
        ts, te = s * FRAME_SEC, e * FRAME_SEC
        a, m, b = int(max(0.0, ts - 0.15) / dt), int((ts + 0.04) / dt), int(min(te, ts + 0.16) / dt)
        onset = np.nan
        if b - m >= 5 and m > a and b <= len(env):
            high, low = np.median(env[m:b]), np.percentile(env[a:m], 10)
            if high - low >= 12:
                threshold = max(high - 15.0, low + 4.0)
                k = m
                while k > a and env[k] >= threshold:
                    k -= 1
                onset = (k + 1) * dt
        onsets.append(onset)
    return np.array(onsets)


def runs_of(mask):
    """[(start, end)] frame index ranges where mask is True (end exclusive)."""
    padded = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[0::2], edges[1::2]))


def clean_mask(mask, fill, min_run):
    """Fill holes up to `fill` frames, then drop runs shorter than `min_run`."""
    mask = np.asarray(mask, dtype=bool).copy()
    for s, e in runs_of(~mask):
        if e - s <= fill and s > 0 and e < len(mask):
            mask[s:e] = True
    for s, e in runs_of(mask):
        if e - s < min_run:
            mask[s:e] = False
    return mask


def detect_onsets(y, sr):
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)
    frames = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=HOP_LENGTH, units="frames")
    return frames * FRAME_SEC


def sung_seconds(sung, start, end):
    a, b = max(0, int(round(start / FRAME_SEC))), min(len(sung), int(round(end / FRAME_SEC)))
    return float(np.count_nonzero(sung[a:b])) * FRAME_SEC if b > a else 0.0


def nearest_within(t, candidates, window):
    """Nearest value of the sorted array `candidates` within `window` of t, else None."""
    if len(candidates) == 0:
        return None
    k = int(np.searchsorted(candidates, t))
    best = None
    for j in (k - 1, k):
        if 0 <= j < len(candidates) and abs(candidates[j] - t) <= window:
            if best is None or abs(candidates[j] - t) < abs(best - t):
                best = float(candidates[j])
    return best


def drop_unsung_words(words, sung):
    kept = [w for w in words if sung_seconds(sung, w["start"] - 0.08, w["end"] + 0.08) >= 0.04]
    if len(kept) < len(words):
        print(f"Dropped {len(words) - len(kept)} words with no sung audio under them "
              "(Whisper hallucinations or whispered words; --keep-unvoiced keeps them).")
    return kept or words


# ---------------------------------------------------------------------------
# English pronunciation
# ---------------------------------------------------------------------------

_CMU = None
_G2P_MULTI = sorted([
    ("tch", "CH"), ("igh", "AY"), ("ch", "CH"), ("sh", "SH"), ("th", "TH"), ("ph", "F"), ("wh", "W"),
    ("ck", "K"), ("ng", "NG"), ("qu", "K W"), ("gh", ""), ("ee", "IY"), ("ea", "IY"), ("oo", "UW"),
    ("ou", "AW"), ("ow", "OW"), ("oi", "OY"), ("oy", "OY"), ("ai", "EY"), ("ay", "EY"), ("ey", "EY"),
    ("ei", "EY"), ("au", "AO"), ("aw", "AO"), ("ie", "IY"), ("oa", "OW"), ("ue", "UW"), ("ew", "UW"),
], key=lambda item: -len(item[0]))
_G2P_SINGLE = {
    "a": "AE", "e": "EH", "i": "IH", "o": "AA", "u": "AH", "y": "IY", "b": "B", "c": "K", "d": "D",
    "f": "F", "g": "G", "h": "HH", "j": "JH", "k": "K", "l": "L", "m": "M", "n": "N", "p": "P",
    "q": "K", "r": "R", "s": "S", "t": "T", "v": "V", "w": "W", "x": "K S", "z": "Z",
}


def cmu_dictionary():
    global _CMU
    if _CMU is None:
        try:
            import cmudict
            _CMU = cmudict.dict()
        except Exception:
            _CMU = {}
    return _CMU


def fallback_g2p(word):
    """Rough letter-to-sound rules for words the dictionary does not know."""
    w = word
    if len(w) > 2 and w.endswith("e") and w[-2] not in "aeiouy" and re.search(r"[aeiouy]", w[:-1]):
        w = w[:-1]                       # silent final e
    out, i = [], 0
    while i < len(w):
        for graph, phones in _G2P_MULTI:
            if w.startswith(graph, i):
                out += phones.split()
                i += len(graph)
                break
        else:
            ch = w[i]
            if ch == "y" and i == 0:
                out.append("Y")
            elif ch == "c" and i + 1 < len(w) and w[i + 1] in "eiy":
                out.append("S")
            else:
                out += _G2P_SINGLE.get(ch, "").split()
            i += 1
    return out


def english_phones(word):
    """(ARPABET phones without stress marks, found in the dictionary?) for an English word."""
    phones, known = [], True
    table = cmu_dictionary()
    for part in re.split(r"[-_\s]+", word.lower().replace("’", "'")):
        key = re.sub(r"[^a-z']", "", part)
        if not key:
            continue
        entry = table.get(key) or table.get(key.strip("'")) or table.get(key.replace("'", ""))
        pron = [re.sub(r"\d", "", p) for p in entry[0]] if entry else None
        if pron is None and key.endswith("in'") and table.get(key[:-1] + "g"):     # singin' -> singing
            pron = [re.sub(r"\d", "", p) for p in table[key[:-1] + "g"][0]]
            if pron[-1] == "NG":
                pron[-1] = "N"
        if pron is None:
            known = False
            pron = fallback_g2p(key.replace("'", ""))
        phones += pron
    return (phones or ["AH"]), (known and bool(phones))


def note_start_phones(phones):
    """Indices of the phones OpenUTAU's DiffSinger phonemizer puts at a note start:
    each vowel, or the glide before it in a consonant+glide+vowel cluster."""
    is_vowel = [p in ARPA_VOWELS for p in phones]
    if not any(is_vowel):
        return [0]
    starts = []
    for i, vowel in enumerate(is_vowel):
        if vowel:
            if i >= 2 and phones[i - 1] in ARPA_GLIDES and not is_vowel[i - 2]:
                starts.append(i - 1)
            else:
                starts.append(i)
    return starts


# ---------------------------------------------------------------------------
# Phoneme forced alignment (English)
# ---------------------------------------------------------------------------

def phone_posteriors(y, sr, audio_path: Path, use_cache=True):
    """Per-10ms phoneme probabilities for the whole file. Returns (post, vocab)."""
    cache = cache_path(audio_path, "phones", "charsiu-fc10-v1", ".npz")
    def cached(file):
        with open(file, "rb") as handle, np.load(handle) as data:
            return data["post"].astype(np.float32), json.loads(str(data["vocab"]))

    found = read_cache(cache, cached) if use_cache else None
    if found is not None:
        print("Using cached phoneme probabilities.")
        return found

    import torch
    from huggingface_hub import hf_hub_download
    from transformers import Wav2Vec2ForCTC
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    print("Locating phonemes in the audio (wav2vec2 aligner; first run downloads ~380 MB)...")
    model = Wav2Vec2ForCTC.from_pretrained(ALIGNER_MODEL).eval()
    with open(hf_hub_download(ALIGNER_VOCAB, "vocab.json"), encoding="utf-8") as f:
        vocab = json.load(f)

    y16 = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=sr, target_sr=16000)
    hop, chunk, context = 160, 20 * 16000, 16000
    n_frames = len(y16) // hop + 1
    post = np.zeros((n_frames, len(vocab)), dtype=np.float32)
    for start in range(0, len(y16), chunk):
        a, b = max(0, start - context), min(len(y16), start + chunk + context)
        x = y16[a:b]
        if len(x) < 800:
            break
        x = (x - x.mean()) / (x.std() + 1e-7)
        with torch.no_grad():
            logits = model(torch.from_numpy(x[None].astype(np.float32))).logits[0]
        p = torch.softmax(logits, dim=-1).numpy()
        first = a // hop
        lo, hi = start // hop, min(n_frames, (start + chunk) // hop)
        take = min(len(p), hi - first) - (lo - first)
        if take > 0:
            post[lo:lo + take] = p[lo - first:lo - first + take]
    post[post.sum(axis=1) < 0.5, vocab["[SIL]"]] = 1.0     # frames past the last chunk
    if use_cache:
        write_cache(cache, lambda file: np.savez_compressed(file, post=post.astype(np.float16), vocab=json.dumps(vocab)))
    return post, vocab


def frame_activity(db, sung, n_frames, excluded=None):
    """Loudness and voicing on the aligner's 10 ms frames: (loud, held, quiet) masks.

    loud: close to the track's full level, or within 8 dB of the loudest
    moment in the surrounding 3 s (a voice at full level cannot be silence);
    held: loud and pitched; quiet: far below the track's level (cannot be a
    phoneme). `excluded` marks pitch frames found to be breath or noise: they
    count as quiet however loud they are.
    """
    from scipy.ndimage import maximum_filter1d
    t = np.arange(n_frames) * ALIGN_FRAME
    source = np.arange(len(db)) * FRAME_SEC
    level = np.interp(t, source, db)
    voiced = np.interp(t, source, sung.astype(float)) > 0.5
    peak = np.percentile(db, 95)
    local = maximum_filter1d(level, size=2 * int(1.5 / ALIGN_FRAME) + 1, mode="nearest")
    loud = ((level > local - 8.0) & (level > peak - 30.0)) | (level > peak - 12.0)
    quiet = level < peak - 50.0
    if excluded is not None and excluded.any():
        out = np.interp(t, source[:len(excluded)], excluded.astype(float)) > 0.5
        loud, quiet = loud & ~out, quiet | out
    return loud, loud & voiced, quiet


def phoneme_scores(post, vocab, activity=None):
    """What the aligner goes by: (probs, logp), each a [frame, symbol] array.

    probs are the phoneme model's probabilities, with every vowel given a share of the
    other vowels (a sustained sung vowel drifts between neighbouring vowel classes, and
    held notes must stay in one piece). logp is their logarithm, corrected by what the
    audio shows (`activity`, see frame_activity): no silence where the voice is loud, no
    phoneme where there is nothing, and where the model calls loud pitched singing silence
    (it was trained on speech: a long held note, a high "ooh" or stacked harmonies often
    look like that to it), a vowel of unknown colour - or no word at all.
    """
    sil = vocab["[SIL]"]
    vowel_ids = [vocab[p] for p in ARPA_VOWELS if p in vocab]
    probs = post.astype(np.float32).copy()
    vowel_sum = probs[:, vowel_ids].sum(axis=1, keepdims=True)
    probs[:, vowel_ids] += 0.25 * (vowel_sum - probs[:, vowel_ids])
    floor = float(np.log(1e-3))
    logp = np.log(probs + 1e-3)
    if activity is not None:
        loud, held, quiet = activity
        confused = np.flatnonzero(held & (post[:, sil] >= 0.4))
        logp[confused] = floor
        logp[np.ix_(confused, vowel_ids)] = np.log(0.5)
        logp[loud, sil] = floor - 6.0
        logp[confused, sil] = WORDLESS_LOGP
        logp[quiet] -= 4.0
        logp[quiet, sil] += 4.0
    return probs, logp


def forced_align(post, vocab, words, band=ALIGN_BAND, activity=None, use_limits=True, pull=(0.35, 0.1)):
    """Viterbi-align the words' phones to the phoneme probabilities.

    words: dicts with 'phones' and Whisper's rough 'start'/'end'. A word may
    not start more than `band` seconds before the previous word's rough end,
    nor run more than `band` past the next word's rough start. Inside those
    limits it is pulled towards its own rough span: firmly against starting
    early (Whisper's word starts are rarely late), only weakly against running
    long (a held note lasts far beyond the end Whisper reports) - `pull` is
    how far outside its rough span a word is free (seconds) and what each frame
    of running on beyond that costs. Inside that free stretch, starting before
    Whisper heard the word start costs a little (UNHEARD_PULL): it decides where
    the model cannot tell two words apart ("ah ah ah" on one held vowel), which
    would else start as early as they may, the last one drawn out. Lyric words
    Whisper did not hear ('matched' False) may sit anywhere between their
    neighbours. A word with 'limits' (its caption line's window) never leaves
    them, unless use_limits is off; a word of a caption line that Whisper did
    not hear may sit anywhere inside them: running on past its 'window' (the
    stretch between the heard words around it) costs, and starting before it
    costs a little (UNHEARD_PULL) - enough to leave the heard word before it
    its time where the model hears nothing of either. A word with
    'start_within' (earliest, latest) starts between those two moments.
    Every vowel lasts at least VOWEL_MIN_FRAMES (or the word's own
    'vowel_frames'), every consonant CONSONANT_MIN_FRAMES; silence between
    words is optional.

    Returns one [(start_sec, end_sec), ...] list per word (a span per phone)
    plus a 0..1 confidence per word, or None if no path exists.
    """
    n_frames = len(post)
    total = n_frames * ALIGN_FRAME
    sil = vocab["[SIL]"]
    probs, logp = phoneme_scores(post, vocab, activity)

    count = len(words)
    rough_start = [w["start"] for w in words]
    rough_end = [w["end"] for w in words]
    guessed = [not w.get("matched", True) for w in words]
    rough = []
    for wi in range(count):
        if not guessed[wi]:
            rough.append((rough_start[wi], rough_end[wi]))
            continue
        if words[wi].get("window"):
            rough.append(tuple(words[wi]["window"]))
            continue
        p, q = wi - 1, wi + 1
        while p >= 0 and guessed[p]:
            p -= 1
        while q < count and guessed[q]:
            q += 1
        rough.append((rough_end[p] if p >= 0 else 0.0, rough_start[q] if q < count else total))

    sym, optional, stay, lo, hi, owner, phone_index, inner_lo, inner_hi, start_from, reach = ([] for _ in range(11))

    def add(symbol, a, b, word=-1, phone=-1, soft_a=-1, soft_b=10 ** 9, is_optional=False, can_stay=True, own=None, far=0):
        sym.append(symbol)
        optional.append(is_optional)
        stay.append(can_stay)
        lo.append(a)
        hi.append(b)
        owner.append(word)
        phone_index.append(phone)
        inner_lo.append(soft_a)
        inner_hi.append(soft_b)
        start_from.append(-10 ** 9 if own is None else own)
        reach.append(far)

    for wi, word in enumerate(words):
        soft_start, soft_end = rough[wi]
        earliest = min(soft_start, rough_end[wi - 1] if wi else soft_start) - band
        latest = max(soft_end, rough_start[wi + 1] if wi + 1 < count else total) + band
        soft_a, soft_b = int((soft_start - pull[0]) / ALIGN_FRAME), int((soft_end + pull[0]) / ALIGN_FRAME)
        window_start, far = None, UNHEARD_REACH
        if not guessed[wi]:           # where nothing says otherwise, no earlier than Whisper heard it
            window_start = int(soft_start / ALIGN_FRAME)
            far = max(0, window_start - soft_a)
        if use_limits and word.get("limits"):
            if guessed[wi] and word.get("window"):
                # Its window is a guess from the heard words around it, and Whisper mishears:
                # anywhere in its line, then. Running on past the window costs; starting before
                # it costs next to nothing (UNHEARD_PULL), which decides only where the model
                # hears nothing - there the aligner would start it as early as it can, on top
                # of the heard word before it.
                (earliest, latest), window_start, far, soft_a = word["limits"], int(soft_start / ALIGN_FRAME), UNHEARD_REACH, -1
            else:
                earliest, latest = max(earliest, word["limits"][0]), min(latest, word["limits"][1])
        a, b = int(earliest / ALIGN_FRAME), int(latest / ALIGN_FRAME)
        vowel_frames = word.get("vowel_frames", VOWEL_MIN_FRAMES)
        add(sil, lo[-1] if lo else 0, b, is_optional=True)
        for pi, phone in enumerate(word["phones"]):
            # A minimum length is a chain of states that cannot repeat, then one that can.
            copies = vowel_frames if phone in ARPA_VOWELS else CONSONANT_MIN_FRAMES
            for c in range(copies):
                first, last = a, b
                if pi == 0 and c == 0 and copies > 1 and word.get("start_within"):
                    first = max(a, int(round(word["start_within"][0] / ALIGN_FRAME)))
                    last = min(b, int(round(word["start_within"][1] / ALIGN_FRAME)))
                # (A word's very first state lasts one frame, its start: that is what start_within
                # bounds and what starting too early is counted on.)
                add(vocab.get(phone, vocab["[UNK]"]), first, last, wi, pi, soft_a, soft_b, can_stay=(c == copies - 1),
                    own=window_start if pi == 0 and c == 0 and copies > 1 else None, far=far)
    add(sil, lo[-1], n_frames - 1, is_optional=True)

    sym = np.array(sym)
    stay = np.array(stay, dtype=bool)
    lo = np.clip(np.maximum.accumulate(np.array(lo)), 0, n_frames - 1)
    hi = np.clip(np.minimum.accumulate(np.array(hi)[::-1])[::-1], 0, n_frames - 1)
    lo[0], hi[-1] = 0, n_frames - 1
    inner_lo, inner_hi = np.array(inner_lo), np.array(inner_hi)
    start_from, reach = np.array(start_from), np.array(reach)
    n_states = len(sym)
    can_skip = np.zeros(n_states, dtype=bool)
    can_skip[2:] = np.array(optional[1:-1], dtype=bool)      # jump over an optional silence

    neg = np.float32(-1e30)
    early, late = np.float32(0.5), np.float32(pull[1])       # cost per frame outside the rough span
    apart = np.float32(UNHEARD_PULL)
    score = np.full(n_states, neg, dtype=np.float32)
    score[0] = logp[0, sym[0]]
    if n_states > 1 and lo[1] == 0:
        score[1] = logp[0, sym[1]]
    back = np.zeros((n_frames, n_states), dtype=np.int8)
    states = np.arange(n_states)
    for t in range(1, n_frames):
        hold = np.where(stay, score, neg)
        advance = np.empty_like(score)
        advance[0] = neg
        advance[1:] = score[:-1]
        skip = np.full_like(score, neg)
        skip[2:] = score[:-2]
        skip[~can_skip] = neg
        candidates = np.stack([hold, advance, skip])
        choice = candidates.argmax(axis=0)
        emission = logp[t, sym] - early * (t < inner_lo) - late * (t > inner_hi) - apart * np.clip(start_from - t, 0, reach)
        emission = np.where((t >= lo) & (t <= hi), emission, neg)
        score = candidates[choice, states] + emission
        back[t] = choice

    state = n_states - 1 if score[-1] >= score[-2] else n_states - 2
    if score[state] < -1e20:
        return None
    path = np.empty(n_frames, dtype=np.int32)
    for t in range(n_frames - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])

    first = np.full(n_states, -1)
    last = np.full(n_states, -1)
    change = np.flatnonzero(np.diff(path)) + 1
    for s, e in zip(np.concatenate([[0], change]), np.concatenate([change, [n_frames]])):
        first[path[s]], last[path[s]] = s, e

    spans = [[] for _ in words]
    confidence = [[] for _ in words]
    k = 0
    while k < n_states:
        if owner[k] < 0:
            k += 1
            continue
        j = k                                 # the states k..j are one phone
        while j + 1 < n_states and owner[j + 1] == owner[k] and phone_index[j + 1] == phone_index[k]:
            j += 1
        if first[k] < 0 or last[j] < 0:       # cannot happen for phones; keep it safe
            return None
        spans[owner[k]].append((first[k] * ALIGN_FRAME, last[j] * ALIGN_FRAME))
        confidence[owner[k]].append(float(probs[first[k]:last[j], sym[k]].mean()))
        k = j + 1
    return spans, [float(np.mean(c)) for c in confidence]


def hold_word_ends(words, sung, db, midi):
    """Let each word last as long as the singer holds it. Returns how many were extended.

    The phoneme aligner is a speech model: when a note is held or fades out it
    tends to call the rest silence. Where singing carries on right after a
    word's end - same note, not much quieter than the word itself - the word
    is extended to where that singing stops, or to the next word.
    """
    n = len(sung)
    extended = 0
    for i, word in enumerate(words):
        limit = words[i + 1]["first"] - 0.02 if i + 1 < len(words) else n * FRAME_SEC
        if limit - word["end"] < LEGATO_GAP:
            continue
        b = min(n, int(round(word["end"] / FRAME_SEC)))
        a = max(int(round(word["syllables"][-1] / FRAME_SEC)), b - int(0.4 / FRAME_SEC))
        body = np.arange(a, b)
        body = body[sung[body]]
        if len(body) < 3:
            continue
        level = np.median(db[body])
        pitch = midi[body][np.isfinite(midi[body])]
        pitch = float(np.median(pitch)) if len(pitch) else None
        last, misses = b, 0
        for k in range(b, min(n, int(limit / FRAME_SEC))):
            same_note = pitch is None or not np.isfinite(midi[k]) or abs(midi[k] - pitch) <= 2.5
            if sung[k] and db[k] >= level - 12.0 and same_note:
                last, misses = k + 1, 0
            else:
                misses += 1
                if misses > 3:
                    break
        if (last - b) * FRAME_SEC >= 0.05:
            word["end"] = last * FRAME_SEC
            extended += 1
    return extended


def put_back_pushed_words(words, spans, confidence, post, vocab, activity, use_limits=True):
    """Align again, close to Whisper's timing, the words that the word before them pushed off their place. Returns how many moved.

    The aligner follows the phoneme model almost freely: a word may sit ALIGN_BAND away from
    where Whisper heard its neighbours, for the price of a few frames' likelihood. On singing
    that model is often unsure, and now and then one word swallows the place of the next
    ones: its last syllable (the "+" note of a longer word) or its vowel (then cut into
    pitch slurs, "+~") runs on where they are sung, and they follow late, crammed in where
    nothing sounds like them - by 0.3 s, or by ten seconds. Whisper had heard them at the
    right time: where words are sung straight on, its word starts are good to 0.1 s.

    Such a word starts more than PUSHED_LATE after Whisper heard it start - and not before
    Whisper heard it end, for a word that starts inside the time Whisper gives it is one
    that Whisper heard early (it counts a rest or a held note in front of a word as part of
    it). And its phonemes do not fit the audio well where it was put (confidence under
    PUSHED_SURE): a late word that does fit knows better than Whisper. Such words in a row
    are aligned once more together with the word before them, which keeps its start: each
    now starts where Whisper heard it, PUSHED_EARLY before to PUSHED_BAND after, and what
    runs on into the next one's place pays for it (PUSHED_PULL). That is kept unless the
    words then fit the audio worse than where they were: Whisper can be the wrong one too.

    Lyric words Whisper did not hear have no time of their own, so the word that ran on
    takes them along: they stand where the first pushed word belongs, or later. They are
    aligned again with the others, anywhere before that word - the one that keeps its start
    is the word before them. And Whisper's time for a word covers the ones it missed just
    before it: such a word may start anywhere in that time.

    Where the next word starts late as well (inside the long time Whisper gives it), the
    last word put back would have to last until there, over that word's breath or lead-in -
    and fit the audio worse for it. If the words are not kept, they get a second try in
    which their place ends where Whisper heard that next word start; what sounds after it
    is left to hold_word_ends. `spans` and `confidence` (as forced_align returns them) are
    changed in place.
    """
    count = len(words)
    heard = [bool(word.get("matched", True)) for word in words]
    pushed_late = [heard[k] and confidence[k] < PUSHED_SURE and spans[k][0][0] - word["start"] > PUSHED_LATE
                   and spans[k][0][0] >= word["end"] - 0.05 for k, word in enumerate(words)]
    moved, i = 0, 1
    while i < count:
        if not pushed_late[i]:
            i += 1
            continue
        first = b = i
        while b + 1 < count and pushed_late[b + 1]:
            b += 1
        i = b + 1
        pushed = range(first, b + 1)
        a = first - 1                             # the word that ran on over them ...
        while a > 0 and not heard[a] and spans[a][0][0] >= words[first]["start"] - PUSHED_EARLY:
            a -= 1                                # ... stands before the ones Whisper missed that it took along
        fa = int(round(spans[a][0][0] / ALIGN_FRAME))
        ends = [min(len(post), int(round(spans[b + 1][0][0] / ALIGN_FRAME))) if b + 1 < count else len(post)]
        if b + 1 < count and heard[b + 1]:
            ends.append(max(int(round(words[b + 1]["start"] / ALIGN_FRAME)),
                            int(round((words[b]["start"] + PUSHED_BAND) / ALIGN_FRAME)) + 20))
        offset = fa * ALIGN_FRAME
        for fb in ends if len(ends) == 1 or ends[1] < ends[0] else ends[:1]:
            if fb - fa < 2:
                continue
            local, latest = [], 0.0
            for k in range(b, a - 1, -1):
                # (Whisper's ends are no guide to how long a note is held: a word's place ends where the next one's starts.)
                entry = {"phones": words[k]["phones"], "matched": k == a or k in pushed}
                if k in pushed:
                    start = words[k]["start"] - offset
                    latest = start + PUSHED_BAND
                    if not heard[k - 1]:
                        latest = max(latest, words[k]["end"] - offset - MIN_NOTE)
                    entry.update(start=start, start_within=(start - PUSHED_EARLY, latest),
                                 end=max(start + MIN_NOTE, words[k + 1]["start"] - offset) if k < b else (fb - fa) * ALIGN_FRAME)
                elif k == a:
                    entry.update(start=0.0, start_within=(0.0, 0.0), end=max(MIN_NOTE, words[first]["start"] - offset))
                else:                             # taken along: anywhere before the first word that is put back
                    entry.update(start=0.0, end=latest, window=(0.0, latest))
                if words[k].get("limits"):
                    entry["limits"] = tuple(t - offset for t in words[k]["limits"])
                local.insert(0, entry)
            result = forced_align(post[fa:fb], vocab, local, band=PUSHED_BAND, use_limits=use_limits, pull=PUSHED_PULL,
                                  activity=None if activity is None else tuple(mask[fa:fb] for mask in activity))
            if result is None or any(sum(result[1][k - a] - confidence[k] for k in group) < -PUSHED_WORSE * len(group)
                                     for group in (range(a, b + 1), pushed)):
                continue
            for k, (new, fit) in enumerate(zip(*result), start=a):
                new = [(s + offset, t + offset) for s, t in new]
                moved += int(abs(new[0][0] - spans[k][0][0]) > 0.1)
                spans[k], confidence[k] = new, fit
            break
    return moved


def squeezed_words(words, spans, confidence):
    """Which words the aligner squeezed in where it found no place for them: [True/False per word].

    Such a word is as short as the aligner can make it (VOWEL_MIN_FRAMES a vowel,
    CONSONANT_MIN_FRAMES a consonant) and does not sound like the audio there (SQUEEZED_FIT).
    A quick word that is really sung that short fits better than that.
    """
    out = []
    for word, span, fit in zip(words, spans, confidence):
        least = sum(VOWEL_MIN_FRAMES if p in ARPA_VOWELS else CONSONANT_MIN_FRAMES for p in word["phones"]) * ALIGN_FRAME
        out.append(bool(fit < SQUEEZED_FIT and span[-1][1] - span[0][0] <= least + 0.02))
    return out


def give_squeezed_words_room(words, spans, confidence, post, vocab, activity, use_limits=True):
    """Align again, with vowels long enough to sing, the words the aligner squeezed in. Returns how many got room.

    Where the phoneme model hears nothing of a word, the aligner gives it the least it can -
    0.06 s a vowel - wherever that costs least: a stutter no voice can sing, between
    neighbours that took its time. Such words in a row (squeezed_words) are aligned once more
    together with the word on either side. The word before keeps its start; a word Whisper
    heard close to where it stands (HEARD_NEAR) starts where Whisper heard it, PUSHED_EARLY
    either way; and every vowel lasts SINGABLE_VOWEL frames at least - the audio decides
    which neighbour gives up the time for that, and often shows another reading of the whole
    stretch, in which the squeezed words are heard after all. If the neighbours do not fit
    that way (they are sung fast), only the squeezed words' vowels are made that long. The
    result is kept unless the words then fit the audio worse than before (PUSHED_WORSE),
    another word ends up squeezed, a word that was not squeezed comes out too short to sing
    (shorter than it was, and than its phonemes take with vowels of SINGABLE_VOWEL: that
    is one stutter for another), or two or more of the squeezed words were neither heard
    by Whisper nor found now (FOUND_FIT): those are sung somewhere under the long note next
    to them, which spread_squeezed_syllables shares out. One such word is given its room
    where it stands: it is no reason to move a neighbour that was not squeezed further than
    HEARD_NEAR. `spans` and `confidence` (as forced_align returns them) are changed in place.
    """
    count = len(words)
    squeezed = squeezed_words(words, spans, confidence)
    heard_near = [bool(word.get("matched", True)) and abs(span[0][0] - word["start"]) <= HEARD_NEAR
                  for word, span in zip(words, spans)]
    given, i = 0, 0
    while i < count:
        if not squeezed[i]:
            i += 1
            continue
        a = b = i
        while b + 1 < count and squeezed[b + 1]:
            b += 1
        i = b + 1
        lo, hi = max(0, a - 1), min(count - 1, b + 1)       # with the word on either side
        fa = int(round(spans[lo][0][0] / ALIGN_FRAME))
        if hi + 1 < count:
            fb = min(len(post), int(round(spans[hi + 1][0][0] / ALIGN_FRAME)))
        else:
            fb = min(len(post), int(round(spans[hi][-1][1] / ALIGN_FRAME)) + 100)
        if fb - fa < 2:
            continue
        offset, length = fa * ALIGN_FRAME, (fb - fa) * ALIGN_FRAME
        singable = [sum(SINGABLE_VOWEL if p in ARPA_VOWELS else CONSONANT_MIN_FRAMES for p in words[k]["phones"]) * ALIGN_FRAME
                    for k in range(lo, hi + 1)]
        for everyone in (True, False):              # singable vowels for the whole stretch, or for the squeezed words only
            local = []
            for k in range(lo, hi + 1):
                entry = {"phones": words[k]["phones"], "matched": False, "start": 0.0, "end": length, "window": (0.0, length)}
                if k < a:
                    entry["start_within"] = (0.0, 0.0)
                elif heard_near[k]:
                    start = words[k]["start"] - offset
                    entry["start_within"] = (start - PUSHED_EARLY, start + PUSHED_EARLY)
                if everyone or squeezed[k]:
                    entry["vowel_frames"] = SINGABLE_VOWEL
                if words[k].get("limits"):
                    entry["limits"] = tuple(t - offset for t in words[k]["limits"])
                local.append(entry)
            result = forced_align(post[fa:fb], vocab, local, band=1e6, use_limits=use_limits,
                                  activity=None if activity is None else tuple(mask[fa:fb] for mask in activity))
            if result is None:
                continue
            fits = result[1]
            lost = sum(1 for k in range(a, b + 1) if fits[k - lo] < FOUND_FIT and not heard_near[k])
            if lost >= 2 or sum(fits[k - lo] - confidence[k] for k in range(lo, hi + 1)) < -PUSHED_WORSE * (hi + 1 - lo):
                continue
            if any(squeezed_words(words[lo:hi + 1], *result)):
                continue
            if any(result[0][k - lo][-1][1] - result[0][k - lo][0][0]
                   < min(spans[k][-1][1] - spans[k][0][0], singable[k - lo]) - 1e-6
                   for k in range(lo, hi + 1) if not squeezed[k]):
                continue
            if lost and any(abs(result[0][k - lo][0][0] + offset - spans[k][0][0]) > HEARD_NEAR
                            for k in range(lo, hi + 1) if not squeezed[k]):
                continue
            for k, (new, fit) in enumerate(zip(*result), start=lo):
                spans[k], confidence[k] = [(s + offset, t + offset) for s, t in new], fit
            given += b + 1 - a
            break
    return given


def soft_onset(post, vocab, activity, level, pitch, phones, times):
    """Frames into its first vowel at which a word that begins with "h" really starts; None if where it was put.

    For a word sung straight on from a word that ends in a vowel. An "h" between two
    vowels is hardly a sound of its own in singing: a breath, a dip in the voice, to the
    phoneme model a weak "n" or "d" at most. The aligner then has nothing to place it by,
    and where the word before ends in a sound close to this word's vowel ("aye" before
    "he's") it puts the "h" anywhere in that sound: the word starts a note early, on the
    falling tail of the word before, and its own sound follows on a pitch slur. Such a
    word starts where its vowel (any of its group: "ee" is IY or IH) is first clearly
    heard, SOFT_ONSET or more into the vowel as aligned - if the "h" was not heard where
    it was put and the voice does not set in there; the vowel was not half as clear
    before; the voice breaks off or a consonant is heard right before it; and it is sung
    on another note (SOFT_NOTE) than the one the word was put on. A word drawn out over
    several notes fails one of these and stays. level: dB, and pitch: MIDI pitch (NaN
    where there is none), per aligner frame; times: the (start, end) of the word's phones.
    """
    if activity is None or level is None or pitch is None or len(phones) < 2 or phones[0] != "HH" or phones[1] not in ARPA_VOWELS:
        return None
    (h0, h1), (a, b) = ([int(round(t / ALIGN_FRAME)) for t in span] for span in times[:2])
    if post[h0:max(h1, h0 + 1), vocab.get("HH", vocab["[UNK]"])].mean() >= 0.2:
        return None                                   # the "h" was heard where it was put
    if level[a:a + 10].max() - level[max(0, a - 10):a + 1].min() >= LEAD_ATTACK / 2:
        return None                                   # the voice sets in there
    family = next((group for _, group in VOCALISE if phones[1] in group), (phones[1],))
    heard = post[:, [vocab[p] for p in family if p in vocab]].sum(axis=1)
    clear = np.convolve(heard, np.ones(3) / 3.0, mode="same")[a:b] >= SOFT_CLEAR
    k = next((s for s, e in runs_of(clear) if e - s >= 4), None)
    if k is None or k < int(round(SOFT_ONSET / ALIGN_FRAME)) or b - a - k < VOWEL_MIN_FRAMES:
        return None
    if heard[a:a + k - 8].mean() > 0.5 * heard[a + k:a + k + VOWEL_MIN_FRAMES].mean():
        return None                                   # heard before as well: one vowel, held
    consonants = [i for p, i in vocab.items() if p not in ARPA_VOWELS and not p.startswith("[")]
    before = slice(a + k - 10, a + k)
    if ((post[before][:, consonants].sum(axis=1) >= 0.3) | ~activity[1][before]).sum() < 2:
        return None                                   # nothing between them
    was, now = pitch[a:a + VOWEL_MIN_FRAMES], pitch[a + k:a + k + VOWEL_MIN_FRAMES]
    if not (np.isfinite(was).any() and np.isfinite(now).any()) or abs(np.nanmedian(now) - np.nanmedian(was)) < SOFT_NOTE:
        return None                                   # the same note
    return k


def start_words_where_heard(words, spans, confidence, post, vocab, activity, level=None, pitch=None):
    """Start a word where its first vowel is first heard, not in wordless singing before it. Returns how many moved.

    Loud singing has to belong to some word, so a hum or an "ooh" that is not in the lyrics
    goes to a neighbour. To the word before it: then that word's last note just lasts longer.
    Or to the word after it: then that word starts a second early - its text on the hum, its
    own sound on a slur ("+~") at the end. Where the phoneme model hears, for LEAD_IN or more
    from the start of a word's first vowel, something that is clearly not that vowel (and not
    a held note it cannot name, which could be any vowel), and after that the vowel itself,
    the word starts there. A held note the model cannot name is no objection where the voice
    sets in anew as the vowel becomes clear (`level`, dB per aligner frame, jumps by
    LEAD_ATTACK): a vowel that is merely held does not do that - the hum before the word
    ended there. What lies before is left to the word before it and to the notes for
    wordless singing (hold_word_ends, hum_notes). A word that begins with an "h" nobody
    heard, sung straight on from a vowel, may have been started on the tail of the word
    before it instead (soft_onset; `pitch`: MIDI pitch per aligner frame): that tail is
    the word before, which then lasts until this one. `spans` and `confidence` are
    changed in place.
    """
    if activity is None:
        return 0
    probs = phoneme_scores(post, vocab)[0]
    unnamed = activity[1] & (post[:, vocab["[SIL]"]] >= 0.4)
    least = int(round(LEAD_IN / ALIGN_FRAME))
    moved = 0
    for wi, word in enumerate(words):
        phones = word["phones"]
        vowel = next((k for k, phone in enumerate(phones) if phone in ARPA_VOWELS), None)
        if vowel is None:
            continue
        a, b = (int(round(t / ALIGN_FRAME)) for t in spans[wi][vowel])
        own = probs[a:b, vocab.get(phones[vowel], vocab["[UNK]"])]
        clear = np.convolve(own, np.ones(5) / 5.0, mode="same") >= 0.25 if b - a >= least + 20 else np.zeros(0, dtype=bool)
        k = next((s for s, e in runs_of(clear) if e - s >= 5), None)
        if k is not None and (k < least or own[:k].mean() >= 0.08 or own[k:k + 20].mean() < 0.3):
            k = None
        if k is not None and unnamed[a:a + k].mean() >= 0.5:
            at = a + k
            if level is None or level[at:at + 10].max() - level[max(a, at - 10):at + 1].min() < LEAD_ATTACK:
                k = None
        tail = False                                # what lies before it is the end of the word before
        if k is None and wi and spans[wi][0][0] - spans[wi - 1][-1][1] < 0.03 and words[wi - 1]["phones"][-1] in ARPA_VOWELS:
            k, tail = soft_onset(post, vocab, activity, level, pitch, phones, spans[wi]), True
        if k is None:
            continue
        times = list(spans[wi])
        t = (a + k) * ALIGN_FRAME
        times[vowel] = (t, times[vowel][1])
        for j in range(vowel - 1, -1, -1):          # its consonants come along
            t, end = t - min(times[j][1] - times[j][0], LEAD_ROOM), t
            times[j] = (t, end)
        spans[wi] = times
        if tail:
            spans[wi - 1] = spans[wi - 1][:-1] + [(spans[wi - 1][-1][0], t)]
        confidence[wi] = float(np.mean([probs[int(round(s / ALIGN_FRAME)):max(int(round(s / ALIGN_FRAME)) + 1, int(round(t / ALIGN_FRAME))),
                                              vocab.get(phone, vocab["[UNK]"])].mean() for phone, (s, t) in zip(phones, times)]))
        moved += 1
    return moved


def align_syllables(words, post, vocab, sung, db, onsets, midi=None, excluded=None):
    """Forced-align the words and work out where every syllable's note starts.

    Adds to each word: 'syllables' (note start times), 'first' (start of the
    word's first phone, i.e. including leading consonants) and updates 'end'.
    `onsets` are the precise starts of the sung stretches (see voiced_onsets);
    `excluded` marks frames that are breath or noise, where no word belongs.
    """
    for word in words:
        word["phones"], word["known"] = english_phones(word["text"])
    activity = frame_activity(db, sung, len(post), excluded)
    result = None
    for band, use_limits in ((ALIGN_BAND, True), (ALIGN_BAND * 3, True), (ALIGN_BAND * 3, False), (1e6, False)):
        result = forced_align(post, vocab, words, band=band, activity=activity, use_limits=use_limits)
        if result is not None:
            if not use_limits and any(w.get("limits") for w in words):
                print("  (No way to fit every word inside its caption line's time; the lines' times were let go.)")
            break
    if result is None:
        return None
    spans, confidence = result
    put_back = put_back_pushed_words(words, spans, confidence, post, vocab, activity, use_limits)
    given_room = give_squeezed_words_room(words, spans, confidence, post, vocab, activity, use_limits)
    level = np.interp(np.arange(len(post)) * ALIGN_FRAME, np.arange(len(db)) * FRAME_SEC, db)
    pitch = None if midi is None else np.asarray(midi, dtype=float)[
        np.minimum(len(midi) - 1, np.round(np.arange(len(post)) * ALIGN_FRAME / FRAME_SEC).astype(int))]
    started = start_words_where_heard(words, spans, confidence, post, vocab, activity, level, pitch)
    squeezed = squeezed_words(words, spans, confidence)
    onset_times = np.sort(onsets[np.isfinite(onsets)])

    # What comes before each note-start phone decides how its start is found:
    # after silence or an unvoiced consonant the vowel begins exactly where
    # voicing begins, which the audio shows to within a few milliseconds.
    plan, deltas = [], []
    for wi, word in enumerate(words):
        phones, times = word["phones"], spans[wi]
        entry = []
        for idx in note_start_phones(phones):
            if idx > 0:
                before = phones[idx - 1]
            elif wi > 0 and times[0][0] - spans[wi - 1][-1][1] < 0.03:
                before = words[wi - 1]["phones"][-1]
            else:
                before = None
            kind = "silence" if before is None else "unvoiced" if before in ARPA_UNVOICED else "voiced"
            t = times[idx][0]
            entry.append((t, kind))
            if kind == "unvoiced":
                onset = nearest_within(t, onset_times, 0.05)
                if onset is not None:
                    deltas.append(t - onset)
        plan.append(entry)
    # The aligner's own clock offset, measured where the audio is unambiguous.
    bias = float(np.clip(np.median(deltas), -0.03, 0.03)) if len(deltas) >= 8 else 0.0

    snapped = 0
    for wi, (word, entry) in enumerate(zip(words, plan)):
        times, starts = spans[wi], []
        for t, kind in entry:
            t -= bias
            window = {"silence": 0.09, "unvoiced": 0.05}.get(kind)
            onset = nearest_within(t, onset_times, window) if window else None
            if onset is not None:
                snapped += 1
                t = onset
            starts.append(t)
        word["syllables"] = starts
        word["first"] = min(times[0][0] - bias, starts[0])
        word["end"] = times[-1][1] - bias
        word["confidence"] = confidence[wi]
        word["squeezed"] = squeezed[wi]

    # Keep everything in order with a minimum note length.
    previous = None
    for word in words:
        fixed = []
        for t in word["syllables"]:
            if previous is not None:
                t = max(t, previous + MIN_NOTE)
            fixed.append(t)
            previous = t
        word["syllables"] = fixed
        word["end"] = max(word["end"], fixed[-1] + MIN_NOTE)
        word["first"] = min(word["first"], fixed[0])
    for cur, nxt in zip(words, words[1:]):
        if cur["end"] > nxt["syllables"][0]:
            cur["end"] = nxt["syllables"][0]
        nxt["first"] = max(nxt["first"], min(cur["end"], nxt["syllables"][0]))
    held = hold_word_ends(words, sung, db, midi) if midi is not None else 0

    total = sum(len(w["syllables"]) for w in words)
    spread = float(np.percentile(np.abs(np.array(deltas) - bias), 75)) * 1000 if deltas else 0.0
    print(f"Aligned {len(words)} words / {total} syllables to the audio: {snapped} starts locked to the exact "
          f"moment voicing begins, the rest placed by the phoneme aligner "
          f"(its offset {bias * 1000:+.0f} ms, typical disagreement with the audio {spread:.0f} ms)."
          + (f" {held} word ends moved to where the singer lets the note go." if held else ""))
    if put_back:
        print(f"  {put_back} word{'s' if put_back > 1 else ''} that the word before had pushed late (it ran on over "
              f"{'their' if put_back > 1 else 'its'} place) {'were' if put_back > 1 else 'was'} put back where Whisper heard "
              f"{'them' if put_back > 1 else 'it'}.")
    if given_room:
        print(f"  {given_room} word{'s' if given_room > 1 else ''} the aligner had squeezed in, too short to sing, "
              f"{'were' if given_room > 1 else 'was'} given the time the audio leaves {'them' if given_room > 1 else 'it'}.")
    if started:
        print(f"  {started} word{'s' if started > 1 else ''} that began in wordless singing before "
              f"{'them' if started > 1 else 'it'} now start{'' if started > 1 else 's'} where "
              f"{'they are' if started > 1 else 'it is'} heard.")
    weak = [w for w in words if w["confidence"] < 0.08]
    if weak:
        print(f"  {len(weak)} words matched the audio poorly (wrong lyric, or sung under harmonies) - "
              "their timing is less certain: "
              + ", ".join(f"{w['text']}@{w['syllables'][0]:.1f}s" for w in weak)[:300])
    unknown = sorted({w["text"].lower() for w in words if not w["known"]})
    if unknown:
        print("  Not in the pronunciation dictionary (guessed from spelling): " + ", ".join(unknown)[:300])
    return words


def syllable_spans(words):
    """Every syllable as (word, index in the word, start, end), laid out as build_notes lays out the notes."""
    spans = []
    for i, word in enumerate(words):
        nxt = words[i + 1] if i + 1 < len(words) else None
        end = word["end"]
        if nxt is not None:
            pause = nxt["first"] - word["end"]
            end = nxt["syllables"][0] if pause < LEGATO_GAP else min(end, nxt["syllables"][0])
        bounds = list(word["syllables"]) + [max(end, word["syllables"][-1] + MIN_NOTE)]
        for k in range(len(word["syllables"])):
            spans.append((word, k, bounds[k], bounds[k + 1]))
    return spans


def move_syllable_start(previous, unit, t):
    """Put the start of the syllable `unit` at t, and with it the end of `previous`, which runs into it."""
    word, k = unit[0], unit[1]
    word["syllables"][k] = t
    if k == 0:                        # the first syllable of a word: the word before ends here
        word["first"] = t
        previous[0]["end"] = t


def respace(group, midi):
    """Share out the time of syllables that run into each other (spans from syllable_spans) evenly.

    A cut goes where the pitch steps to a new note if it does so near the even spot, so in
    a melisma every syllable gets a note of its own.
    """
    t0, t1 = group[0][2], group[-1][3]
    count = len(group)
    even = (t1 - t0) / count
    a, b = int(round(t0 / FRAME_SEC)), min(len(midi), int(round(t1 / FRAME_SEC)))
    steps = [(a + p) * FRAME_SEC for p in split_points(midi[a:b])] if b - a > 4 else []
    previous = t0
    for m in range(1, count):
        target = t0 + m * even
        near = [s for s in steps if abs(s - target) <= 0.6 * even and previous + 0.1 <= s <= t1 - 0.1 * (count - m)]
        cut = min(near, key=lambda s: abs(s - target)) if near else max(target, previous + 0.1)
        move_syllable_start(group[m - 1], group[m], cut)
        previous = cut


def spread_squeezed_syllables(words, midi):
    """Give syllables the aligner found no place for their share of the long note next to them.

    Under layered vocals, or in a "whoa-oh-oh" sung as one long melisma, the phoneme aligner
    hears none of the syllables and squeezes them into its minimum of 60 ms each, in front
    of (or behind) one long note - a stutter no singer could sing. Two or more such syllables
    in a row share that note's time instead; a single one is given 0.14 s out of the long
    note before it (or else after it), enough to be heard. Short syllables next to them
    share as well, unless the aligner did find them there (SQUEEZED_FIT; one of 0.2 s or
    more shares only if it was not found at all, FOUND_FIT).

    The syllables of the words the aligner found no place for (squeezed_words) count as
    squeezed too, though their consonants make their notes a little longer than SQUEEZED.
    Those can be sung as they stand, and words that are sung quickly look just like them,
    so they move only where nothing says they are sung where they stand: none of them was
    found (FOUND_FIT); they take time from the long note before them only if they do not
    begin where the pitch steps to a new note; and from the long note after them only if
    that was not found either and does not begin on a new note.
    Returns how many were given room.
    """
    spans = syllable_spans(words)
    count = len(spans)
    window = max(3, int(round(SPLIT_WINDOW / FRAME_SEC)))

    def length(i):
        return spans[i][3] - spans[i][2]

    def touching(i):                  # syllable i runs straight into syllable i + 1
        return i + 1 < count and abs(spans[i + 1][2] - spans[i][3]) < 1e-6

    def fit(i):
        return spans[i][0].get("confidence", 0.0)

    def stutter(i):                   # the aligner's minimum: nobody sings that
        return length(i) < SQUEEZED

    def squeezed_in(i):
        return stutter(i) or (bool(spans[i][0].get("squeezed")) and length(i) < 0.14)

    def movable(i):                   # short, and not a quick word the aligner heard right there
        return (length(i) < 0.2 and fit(i) < SQUEEZED_FIT) or (length(i) < 0.3 and fit(i) < FOUND_FIT)

    def new_note_at(t):               # the pitch steps to another note here (as split_points sees it): a syllable begins
        frame = int(round(t / FRAME_SEC))
        left, right = midi[max(0, frame - window):frame], midi[frame:frame + window]
        left, right = left[np.isfinite(left)], right[np.isfinite(right)]
        return bool(len(left) >= window // 2 and len(right) >= window // 2
                    and abs(np.median(right) - np.median(left)) >= SPLIT_SEMITONES)

    fixed, i = 0, 0
    while i < count:
        if not squeezed_in(i):
            i += 1
            continue
        lo = hi = i                   # the run of short syllables around this squeezed one
        while lo > 0 and touching(lo - 1) and (movable(lo - 1) or squeezed_in(lo - 1)):
            lo -= 1
        while touching(hi) and (movable(hi + 1) or squeezed_in(hi + 1)):
            hi += 1
        run = range(lo, hi + 1)
        squeezed = sum(1 for k in run if squeezed_in(k))
        stutters = [k for k in run if stutter(k)]
        after = hi + 1 if touching(hi) and length(hi + 1) >= 0.3 else None
        before = lo - 1 if lo > 0 and touching(lo - 1) and length(lo - 1) >= 0.3 else None
        if len(stutters) < 2:         # squeezed by squeezed_words' reckoning: quick words, unless nothing says so
            if any(fit(k) >= FOUND_FIT for k in run if squeezed_in(k)):
                after = before = None
            if before is not None and new_note_at(spans[lo][2]):
                before = None
            if after is not None and (fit(after) >= FOUND_FIT or new_note_at(spans[after][2])):
                after = None
        one = i if squeezed == 1 else stutters[0] if len(stutters) == 1 else None
        if squeezed >= 2 and (after is not None or before is not None):
            if after is not None and (before is None or length(after) >= length(before)):
                group = spans[lo:after + 1]
            else:
                group = spans[before:hi + 1]
            if (group[-1][3] - group[0][2]) / len(group) >= 0.12:
                respace(group, midi)
                fixed += squeezed
        elif one is not None and length(one) < 0.14:
            room = 0.14 - length(one)
            if touching(one) and length(one + 1) >= 2.0:      # a word swallowed by a very long melisma: share it
                respace(spans[one:one + 2], midi)
                fixed += 1
            elif one > 0 and touching(one - 1) and length(one - 1) >= 2.0:
                respace(spans[one - 1:one + 1], midi)
                fixed += 1
            elif one > 0 and touching(one - 1) and length(one - 1) >= 0.4:
                move_syllable_start(spans[one - 1], spans[one], spans[one][2] - room)
                fixed += 1
            elif touching(one) and length(one + 1) >= 0.3:
                move_syllable_start(spans[one], spans[one + 1], spans[one + 1][2] + room)
                fixed += 1
        spans = syllable_spans(words)
        i = max(hi, i) + 1
    return fixed


def spread_background_lines(words, background, sung, midi):
    """Space the syllables of a background chant evenly. Returns how many lines were respaced.

    A distant "whoa-oh-oh" is one long tone to the phoneme aligner, which then puts the
    syllables anywhere - typically two in the first third of a second and the last one
    held for five. Lines sung in the background (see background_mask) whose syllables are
    that uneven are shared out over the line instead.
    """
    lines = {}
    for span in syllable_spans(words):
        if "line" in span[0]:
            lines.setdefault(span[0]["line"], []).append(span)
    respaced = 0
    for group in lines.values():
        if len(group) < 2:
            continue
        t0, t1 = group[0][2], group[-1][3]
        a, b = int(t0 / FRAME_SEC), min(len(background), int(t1 / FRAME_SEC))
        if b - a < 10 or np.count_nonzero(background[a:b]) < 0.6 * max(1, np.count_nonzero(sung[a:b])):
            continue
        if min(span[3] - span[2] for span in group) >= 0.4 * (t1 - t0) / len(group):
            continue
        if any(abs(v[2] - u[3]) > 1e-6 for u, v in zip(group, group[1:])):
            continue                  # there are rests inside the line: the words have their places
        respace(group, midi)
        respaced += 1
    return respaced


def release_word_ends(words, midi, background):
    """End each word where its singing ends. Returns how many words were shortened.

    The phoneme aligner sometimes keeps a word going over what follows it: a breath, a hiss,
    an echo. Or it gives that to the first consonant of the next word, and the word's last
    note - the "+" of a longer word, often - is then held all the way into it, since nothing
    lies between the two (see build_notes). No syllable is sung through a quarter of a second
    without pitch, and no consonant takes that long: so the word ends just after its last
    pitched moment before such a gap, leaving room for its closing consonants, and the next
    word's own consonants begin LEAD_ROOM before its vowel. (Not in background singing,
    which is too quiet for its pitch to be followed without gaps.)
    """
    gap, least = int(round(0.25 / FRAME_SEC)), int(round(0.1 / FRAME_SEC))
    shortened = 0
    for word, nxt in zip(words, words[1:] + [None]):
        reach = word["end"]                        # how far the word's last note goes
        runs_on = nxt is not None and nxt["first"] - word["end"] < LEGATO_GAP
        if runs_on:
            leading = note_start_phones(nxt["phones"])[0] if nxt.get("phones") else 1
            reach = max(reach, nxt["syllables"][0] - LEAD_ROOM * max(1, leading))
        a = int(round(word["syllables"][-1] / FRAME_SEC))
        b = min(len(midi), int(round(reach / FRAME_SEC)))
        if b - a <= gap or np.mean(background[a:b]) > 0.2:
            continue
        pitched = np.isfinite(midi[a:b])
        for s, e in runs_of(~pitched):
            if e - s >= gap and np.count_nonzero(pitched[:s]) >= least:
                end = (a + s) * FRAME_SEC + 0.1
                if end < reach - 0.1:
                    word["end"] = end
                    if runs_on:
                        nxt["first"] = max(nxt["first"], reach)
                    shortened += 1
                break
    return shortened


# ---------------------------------------------------------------------------
# Whisper-only timing refinement (non-English, or --no-align)
# ---------------------------------------------------------------------------

def refine_words(words, sung, onset_times, snap_window):
    """Move word boundaries onto audio landmarks (no phoneme alignment).

    OpenUTAU puts a note's *vowel* at the note start and steals time for the
    leading consonants from the previous note, while Whisper's word start is
    the start of the consonant. So a word that begins a voiced stretch starts
    at that stretch's voicing onset; a word inside a continuous voiced stretch
    snaps to the nearest spectral onset instead.
    """
    regions = [(s * FRAME_SEC, e * FRAME_SEC) for s, e in runs_of(sung)]
    region_starts = np.array([r[0] for r in regions])
    region_ends = np.array([r[1] for r in regions])
    onset_times = np.asarray(onset_times, dtype=float)
    moved = []

    for w in words:
        raw = w["start"]
        new = raw
        lo, hi = raw - VOWEL_ONSET_EARLY, min(raw + VOWEL_ONSET_LATE, w["end"] - 0.03)
        cands = region_starts[(region_starts >= lo) & (region_starts <= hi)] if len(regions) else []
        cands = [c for c in cands if c <= raw or sung_seconds(sung, raw, c) < 0.06]
        if cands:
            new = min(cands, key=lambda c: (c - raw) if c >= raw else 2 * (raw - c))
        elif snap_window > 0 and len(onset_times):
            k = int(np.argmin(np.abs(onset_times - raw)))
            if abs(onset_times[k] - raw) <= snap_window and onset_times[k] < w["end"] - 0.03:
                new = float(onset_times[k])
        moved.append(abs(new - raw))
        w["start"] = float(new)

    for i, w in enumerate(words):
        raw = max(w["end"], w["start"] + MIN_NOTE)
        limit = words[i + 1]["start"] if i + 1 < len(words) else float("inf")
        new = min(raw, limit)
        if len(regions):
            ok = (region_ends > w["start"] + MIN_NOTE) & (np.abs(region_ends - raw) <= END_WINDOW) \
                 & (region_ends <= limit + 1e-6)
            if ok.any():
                c = region_ends[ok]
                new = float(c[np.argmin(np.abs(c - raw))])
        w["end"] = float(new)

    if moved:
        print(f"Refined {len(words)} word boundaries (median start shift "
              f"{np.median(moved) * 1000:.0f} ms, max {np.max(moved) * 1000:.0f} ms).")
    return words


def words_to_syllable_plan(words):
    """Whisper-only path: every word is one syllable starting at the word start."""
    words.sort(key=lambda w: w["start"])
    previous = None
    for w in words:
        if previous is not None and w["start"] < previous["start"] + MIN_NOTE:
            w["start"] = previous["start"] + MIN_NOTE
        w["end"] = max(w["end"], w["start"] + MIN_NOTE)
        if previous is not None and previous["end"] > w["start"]:
            previous["end"] = w["start"]
        w["syllables"] = [w["start"]]
        w["first"] = w["start"]
        previous = w
    return words


# ---------------------------------------------------------------------------
# Notes
# ---------------------------------------------------------------------------

def split_points(midi_seg, step=SPLIT_SEMITONES):
    """Frame indices inside a note where the sung pitch steps (by `step` semitones) to a new note.

    Compares the median pitch in a window before and after each frame; a
    window longer than half a vibrato cycle keeps vibrato from splitting.
    """
    n = len(midi_seg)
    w = max(3, int(round(SPLIT_WINDOW / FRAME_SEC)))
    if n < 2 * w:
        return []
    diff = np.zeros(n)
    for t in range(w, n - w + 1):
        left, right = midi_seg[t - w:t], midi_seg[t:t + w]
        left, right = left[np.isfinite(left)], right[np.isfinite(right)]
        if len(left) >= w // 2 and len(right) >= w // 2:
            diff[t] = abs(np.median(right) - np.median(left))
    points = []
    for t in np.argsort(diff)[::-1]:
        if diff[t] < step:
            break
        if all(abs(t - p) >= w for p in points):
            points.append(int(t))
    return sorted(points)


def pitch_pieces(start, end, midi, do_split=True, plain=None, fixes=None):
    """Cut [start, end) where the pitch steps. Returns [(start, end, tone or None)].

    `plain` marks frames whose pitch is rough (only an estimate, or singing far in the
    background): there only clear steps between notes of some length count. A short piece
    that lies more than a fifth from the rest of its syllable is a crack, not a note: it
    joins its neighbour, and (first frame, end frame, tone) goes into `fixes` so that the
    pitch curve can be made to agree.
    """
    a = max(0, int(round(start / FRAME_SEC)))
    b = min(len(midi), max(a + 1, int(round(end / FRAME_SEC))))
    seg = midi[a:b]
    coarse = plain is not None and a < len(plain) and float(np.mean(plain[a:b])) > 0.5

    def tone_of(part):
        part = part[np.isfinite(part)]
        return int(round(float(np.median(part)))) if len(part) >= 2 else None

    step = COARSE_SPLIT_SEMITONES if coarse else SPLIT_SEMITONES
    bounds = [0] + (split_points(seg, step) if do_split else []) + [len(seg)]
    pieces = [[s, e, tone_of(seg[s:e])] for s, e in zip(bounds, bounds[1:])]

    # Merge pieces that are too short, unpitched, or the same note as a neighbour.
    min_frames = int(round((MIN_COARSE_NOTE if coarse else MIN_SPLIT_NOTE) / FRAME_SEC))
    changed = True
    while changed and len(pieces) > 1:
        changed = False
        for i, (s, e, tone) in enumerate(pieces):
            prev_p = pieces[i - 1] if i > 0 else None
            next_p = pieces[i + 1] if i + 1 < len(pieces) else None
            same_prev = prev_p is not None and prev_p[2] == tone
            if e - s >= min_frames and tone is not None and not same_prev:
                continue
            if prev_p is not None and (next_p is None or tone is None or prev_p[2] is None
                                       or next_p[2] is None or same_prev
                                       or abs(prev_p[2] - tone) <= abs(next_p[2] - tone)):
                prev_p[1] = e
                if prev_p[2] is None:
                    prev_p[2] = tone
            else:
                next_p[0] = s
                if next_p[2] is None:
                    next_p[2] = tone
            del pieces[i]
            changed = True
            break

    crack = int(round(CRACK_LENGTH / FRAME_SEC))
    changed = True
    while changed and len(pieces) > 1:
        changed = False
        for i, (s, e, tone) in enumerate(pieces):
            prev_p = pieces[i - 1] if i > 0 else None
            next_p = pieces[i + 1] if i + 1 < len(pieces) else None
            around = [p for p in (prev_p, next_p) if p is not None]
            if (e - s >= crack or tone is None or any(p[2] is None or abs(p[2] - tone) <= 7 for p in around)
                    or all(p[1] - p[0] <= e - s for p in around)):
                continue
            target = max(around, key=lambda p: p[1] - p[0])
            if fixes is not None:
                fixes.append((a + s, a + e, float(target[2])))
            if target is prev_p:
                prev_p[1] = e
            else:
                next_p[0] = s
            del pieces[i]
            changed = True
            break

    out = []
    for k, (s, e, tone) in enumerate(pieces):
        piece_start = start if k == 0 else (a + s) * FRAME_SEC
        piece_end = end if k == len(pieces) - 1 else (a + e) * FRAME_SEC
        out.append((piece_start, piece_end, tone))
    return out


def build_notes(words, midi, flat=None, do_split=True, slur_lyric="+~", fixes=None):
    """Turn the syllable plan into notes: {'start','end','tone','lyric', ...}.

    Lyrics follow OpenUTAU: the word on its first syllable, "+" for each later
    syllable, and `slur_lyric` where one syllable is sung over several pitches.
    A word's last note runs into the next word when the pause between them is
    too short to be a rest, because OpenUTAU takes the next word's leading
    consonants out of the end of the previous note.

    Extra keys: 'lead' (where the word's first consonant starts) on a word's
    first note, 'hint' (its phonemes) on multi-syllable dictionary words, and
    'flat' when the note is to be sung plainly: `flat` marks the frames whose
    pitch is only a whole-note estimate or background singing (see pitch_pieces,
    which also explains `fixes`).
    """
    notes = []
    for i, word in enumerate(words):
        nxt = words[i + 1] if i + 1 < len(words) else None
        end = word["end"]
        spoken = bool(word.get("spoken"))
        if nxt is not None:
            pause = nxt["first"] - word["end"]
            joined = SPOKEN_JOIN if spoken and nxt.get("spoken") else LEGATO_GAP
            end = nxt["syllables"][0] if pause < joined else min(end, nxt["syllables"][0])
        bounds = list(word["syllables"]) + [max(end, word["syllables"][-1] + MIN_NOTE)]
        for k, (s, e) in enumerate(zip(bounds, bounds[1:])):
            for j, (ps, pe, tone) in enumerate(pitch_pieces(s, e, midi, do_split and not spoken, flat, fixes)):
                lyric = slur_lyric if j > 0 else (word["text"] if k == 0 else "+")
                note = {"start": ps, "end": pe, "tone": tone, "lyric": lyric}
                if k == 0 and j == 0:
                    note["lead"] = min(word["first"], ps)
                    if len(word["syllables"]) > 1 and word.get("known"):
                        note["hint"] = " ".join(p.lower() for p in word["phones"])
                if flat is not None:
                    a, b = int(ps / FRAME_SEC), max(int(ps / FRAME_SEC) + 1, int(pe / FRAME_SEC))
                    note["flat"] = bool(np.mean(flat[a:b]) > 0.5) if a < len(flat) else False
                notes.append(note)
    return notes


SPOKEN_PITCHED = 0.35     # a phrase whose loud frames have a singing pitch less often than this is spoken
SPOKEN_JOIN = 0.3         # spoken words this close run into each other (speech has no rests between words)


def speech_contour(y, start_frame, end_frame):
    """A speaking-pitch curve (MIDI per frame) for frames [start, end) of the vocals.

    Speech - above all a voice through a radio or telephone effect - defeats a pitch
    tracker made for singing. A harmonic comb (which f0 explains the spectrum's peaks best,
    with or without a fundamental) gives a rough curve; jumps to other octaves are folded
    back towards its median and it is smoothed to the slow rise and fall of speech.
    """
    a, b = max(0, start_frame), max(start_frame + 1, end_frame)
    seg = y[a * HOP_LENGTH:b * HOP_LENGTH + SPEC_FFT]
    S = np.log1p(100.0 * np.abs(librosa.stft(seg, n_fft=SPEC_FFT, hop_length=HOP_LENGTH)))[:, :b - a]
    bin_hz = SAMPLE_RATE / SPEC_FFT
    candidates = np.arange(40.0, 80.0, 0.25)
    scores = np.zeros((len(candidates), S.shape[1]))
    for i, m in enumerate(candidates):
        f0 = librosa.midi_to_hz(m)
        for h in range(1, 13):
            k = int(round(h * f0 / bin_hz))
            if k + 1 < S.shape[0]:
                scores[i] += S[k - 1:k + 2].max(axis=0) / np.sqrt(h)
    raw = candidates[np.argmax(scores, axis=0)]
    middle = float(np.median(raw))
    folded = raw - 12.0 * np.round((raw - middle) / 12.0)
    width = max(1, int(round(0.25 / FRAME_SEC)))
    padded = np.pad(folded, width, mode="edge")
    smooth = np.array([np.median(padded[i:i + 2 * width + 1]) for i in range(len(folded))])
    kernel = np.hanning(2 * width + 1)
    smooth = np.convolve(np.pad(smooth, width, mode="edge"), kernel / kernel.sum(), mode="valid")
    out = np.full(end_frame - start_frame, np.nan)
    out[:len(smooth)] = smooth[:len(out)]
    return out


def speak_phrases(words, heard, y, db, sung, midi, flat, plain, voice_range=None, pitched=None):
    """Find spoken lines and prepare them to be spoken, not sung. Returns how many words.

    A spoken line ("Morning! Today's forecast calls for blue skies") is loud but has almost
    no singing pitch, so its notes would all get one borrowed pitch - a sung monotone - and
    the aligner, which leans on that pitch, places its words late. Here each word takes the
    time Whisper heard it at (made to fit the burst of speech), the line gets a speaking
    pitch curve (speech_contour) in a comfortable speaking height for the voice, and the
    words are marked 'spoken': their notes run into each other and are not split at pitch steps.
    """
    if not words:
        return 0
    pitched = sung if pitched is None else pitched     # the singing pitch before any masking
    peak = np.percentile(db, 95)
    loud = db > peak - 30.0

    def norm(text):
        return re.sub(r"[^\w]", "", text.lower())

    phrases, current = [], [words[0]]
    for word in words[1:]:
        if word["start"] - current[-1]["end"] >= 1.0:
            phrases.append(current)
            current = []
        current.append(word)
    phrases.append(current)
    spoken = 0
    for phrase in phrases:
        if len(phrase) < 3:
            continue
        a = max(0, int((phrase[0]["start"] - 0.1) / FRAME_SEC))
        b = min(len(db), int((phrase[-1]["end"] + 0.1) / FRAME_SEC))
        here = loud[a:b]
        if here.sum() < int(0.5 / FRAME_SEC) or float(np.mean(pitched[a:b][here])) >= SPOKEN_PITCHED:
            continue
        # Timing: the words where Whisper heard them, fitted to the bursts of speech: each word
        # takes the loud stretches inside its Whisper time that begin after the word before it.
        pool = [w for w in heard if a * FRAME_SEC - 1.0 <= w["start"] <= b * FRAME_SEC + 1.0]
        used, previous_end = -1, phrase[0]["start"] - 0.2
        for word in phrase:
            match = next((i for i in range(used + 1, len(pool)) if norm(pool[i]["text"]) == norm(word["text"])), None)
            if match is None:
                previous_end = max(previous_end, word["end"])
                continue
            used = match
            ws, we = pool[match]["start"], pool[match]["end"]
            i0 = int(max(0.0, ws - 0.15, previous_end) / FRAME_SEC)
            i1 = min(len(db), int((we + 0.1) / FRAME_SEC))
            bursts = [(s, e) for s, e in runs_of(loud[i0:i1]) if e - s >= int(0.03 / FRAME_SEC)] if i1 > i0 else []
            if bursts:
                ws, we = (i0 + bursts[0][0]) * FRAME_SEC, (i0 + bursts[-1][1]) * FRAME_SEC
            previous_end = we
            count = max(1, len(word["syllables"]))
            we = max(we, ws + 0.12 * count)
            word["start"] = word["first"] = ws
            word["end"] = we
            word["syllables"] = list(ws + (we - ws) * np.arange(count) / count)
        for previous, word in zip(phrase, phrase[1:]):         # keep the sung order
            if word["start"] < previous["end"]:
                previous["end"] = max(previous["start"] + 0.08, word["start"])
        # Pitch: a speaking curve, placed where this voice speaks comfortably.
        a = max(0, int(phrase[0]["start"] / FRAME_SEC))
        b = min(len(midi), int(np.ceil(phrase[-1]["end"] / FRAME_SEC)))
        curve = speech_contour(y, a, b)
        if voice_range is not None:
            target = voice_range[0] + 6.0                     # speaking sits low in the singing range
            curve += 12.0 * np.round((target - np.nanmedian(curve)) / 12.0)
        for word in phrase:
            s, e = int(word["start"] / FRAME_SEC) - a, int(np.ceil(word["end"] / FRAME_SEC)) - a
            s, e = max(0, s), min(len(curve), e)
            midi[a + s:a + e] = curve[s:e]
            sung[a + s:a + e] = True
            flat[a + s:a + e] = False
            plain[a + s:a + e] = False
            word["spoken"] = True
            spoken += 1
    return spoken


AUDIBLE_NOTE = 0.2        # seconds: a syllable before a rest gets at least this long (when the rest has room)
REST_KEPT = 0.06          # ... while this much of the rest stays silent


def lengthen_short_notes(notes):
    """Give clipped syllables before a rest enough time to be heard. Returns how many.

    A singer's staccato "da" of 80 ms is heard; a synthetic voice spends that long just
    starting the sound, and the syllable comes out as a faint blip. The last note before a
    rest is lengthened into the rest (from its start, to AUDIBLE_NOTE), leaving a short
    silence before the next note; notes inside a run of singing keep their timing.
    """
    changed = 0
    for i, note in enumerate(notes):
        if note.get("breath") or note["end"] - note["start"] >= AUDIBLE_NOTE:
            continue
        following = next((n for n in notes[i + 1:] if not n.get("breath")), None)
        if following is not None and following["start"] - note["end"] < 0.03:
            continue                                   # sung straight on into the next note
        limit = following["start"] - REST_KEPT if following is not None else note["end"] + AUDIBLE_NOTE
        new_end = min(note["start"] + AUDIBLE_NOTE, limit)
        if new_end > note["end"] + 0.01:
            note["end"] = new_end
            changed += 1
    return changed


TINY_GAP_TICKS = 30       # a gap between notes shorter than this, TuneLab Q asks about (tunelab_project.TINY_GAP)


def close_tiny_gaps(notes, ticks_per_second):
    """Hold a note up to the next one where what lies between them is no rest. Returns how many.

    The words' timings leave gaps of a few milliseconds between notes that were sung
    straight on. No voice makes a rest of that, and TuneLab Q stops on opening such a
    project to ask whether to close them (anything up to 30 ticks: 31 ms at tempo 120).
    """
    def tick(t):
        return int(round(max(0.0, t) * ticks_per_second))

    count, previous = 0, None
    for note in notes:
        if previous is not None and not note.get("breath") and not previous.get("breath") \
                and 0 < tick(note["start"]) - tick(previous["end"]) <= TINY_GAP_TICKS:
            previous["end"] = note["start"]
            count += 1
        previous = note
    return count


def join_short_slurs(notes, ticks_per_second):
    """Join slur notes ("+~") shorter than MIN_NOTE to the note before them. Returns how many.

    Such a note is a pitch blip that got a note of its own. The pitch curve still shows the
    blip; as a note it is too short to be sung, and where no curve is drawn over it an
    editor's own pitch model leaps there and back. The TuneLab Q project never had them
    (tunelab_project.join_short_slurs); with the .ust and .ustx keeping them, the three
    files of a new cover differed, and step 3 "copied the changes" before the first render.
    """
    def tick(t):
        return int(round(max(0.0, t) * ticks_per_second))

    count, i = 0, 1
    while i < len(notes):
        note, previous = notes[i], notes[i - 1]
        if note["lyric"] == "+~" and not previous.get("breath") and tick(previous["end"]) == tick(note["start"]) \
                and tick(note["end"]) - tick(note["start"]) < MIN_NOTE * ticks_per_second:
            previous["end"] = note["end"]
            del notes[i]
            count += 1
        else:
            i += 1
    return count


def finalize_tones(notes, transpose=0):
    """Give unpitched notes the pitch of the nearest pitched note, then transpose.

    (Octave errors are repaired in the pitch track itself, see repair_pitch:
    judging them from neighbouring notes turns real octave leaps into errors.)
    """
    pitched = [i for i, n in enumerate(notes) if n["tone"] is not None]
    fallback = int(round(np.median([notes[i]["tone"] for i in pitched]))) if pitched else 60
    for i, n in enumerate(notes):
        if n["tone"] is not None:
            continue
        before = max((j for j in pitched if j < i), default=None)
        after = min((j for j in pitched if j > i), default=None)
        if before is None and after is None:
            n["tone"] = fallback
        elif after is None or (before is not None
                               and n["start"] - notes[before]["end"] <= notes[after]["start"] - n["end"]):
            n["tone"] = notes[before]["tone"]
        else:
            n["tone"] = notes[after]["tone"]
    for n in notes:
        n["tone"] = int(max(24, min(96, n["tone"] + transpose)))
    return notes


def detect_breaths(y, sr, notes, sung, db):
    """Find audible breaths taken just before a phrase and return them as notes.

    A breath is an unvoiced, noise-like stretch of 0.12-0.8 s that sits in a
    rest and ends at most 0.25 s before the next phrase's first consonant.
    The breath note runs up to the phrase's first note, so OpenUTAU renders
    breath and phrase as one gesture.
    """
    if not notes:
        return []
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    n = min(len(flatness), len(db), len(sung))
    peak = np.percentile(db[:n], 95)
    noise = (~sung[:n]) & (db[:n] > peak - 48) & (db[:n] < peak - 12) & (flatness[:n] > 0.02)
    noise = clean_mask(noise, fill=3, min_run=int(0.10 / FRAME_SEC))
    breaths = []
    for i, note in enumerate(notes):
        previous_end = notes[i - 1]["end"] if i > 0 else 0.0
        lead = note.get("lead", note["start"])        # leading consonants are not breath
        if lead - previous_end < 0.3 or note["lyric"].startswith("+"):
            continue
        a = int(max(previous_end + 0.05, lead - 1.0) / FRAME_SEC)
        b = int((lead - 0.02) / FRAME_SEC)
        runs = [(s + a, e + a) for s, e in runs_of(noise[a:b])]
        if not runs:
            continue
        s, e = runs[-1]
        start, end = s * FRAME_SEC, e * FRAME_SEC
        if lead - end > 0.25 or not (0.12 <= end - start <= 0.8):
            continue
        breaths.append({"start": start, "end": note["start"], "tone": note["tone"],
                        "lyric": "AP", "breath": True})
    return breaths


# ---------------------------------------------------------------------------
# UST writing
# ---------------------------------------------------------------------------

def write_ust(notes, output_path, audio_duration, tempo=DEFAULT_TEMPO):
    if not notes:
        print("No notes to write (no usable lyric segments). UST not generated.")
        return False

    ticks_per_second = 480.0 * tempo / 60.0
    ticks_per_measure = 480 * 4

    def to_tick(t):
        return int(round(max(0.0, t) * ticks_per_second))

    blocks = []

    def add(length, lyric, tone, rest, vibrato=False):
        lines = [f"[#{len(blocks):04d}]", f"Length={length}", f"Lyric={lyric}", f"NoteNum={tone}",
                 "PreUtterance=", "VoiceOverlap=", "Intensity=100", "Modulation=0", "Velocity=100", "Flags="]
        if not rest:
            lines += ["PBS=-40;0", "PBW=80", "PBY=0", "PBM="]
            if vibrato:
                lines.append("VBR=65,175,25,20,20,0,0")
        blocks.append("\n".join(lines))

    def add_rest(length):
        while length > 0:               # measure-sized chunks keep UTAU editors happy
            chunk = min(length, ticks_per_measure)
            add(chunk, "R", 60, True)
            length -= chunk

    # Every boundary comes from absolute time and is rounded once, so rounding
    # error can never accumulate, and every gap becomes an explicit rest.
    prev_tick = 0
    for note in notes:
        start_tick = max(to_tick(note["start"]), prev_tick)
        end_tick = max(to_tick(note["end"]), start_tick + 1)
        add_rest(start_tick - prev_tick)
        add(end_tick - start_tick, note["lyric"], note["tone"], False,
            vibrato=(note["end"] - note["start"]) >= VIBRATO_MIN_LENGTH and not note.get("breath"))
        prev_tick = end_tick
    add_rest(to_tick(audio_duration) - prev_tick)

    header = "\n".join([
        "[#VERSION]", "UST Version 1.2", "[#SETTING]", f"Tempo={tempo:.2f}", "TimeSignature=4/4",
        "Tracks=1", "ProjectName=Generated from Vocals", "VoiceDir=%VOICE%\\Default", "OutFile=",
        "CacheDir=%CACHE%", "Tool1=wavtool.exe", "Tool2=resampler.exe", "Mode2=True",
    ])
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(header + "\n" + "\n".join(blocks) + "\n[#TRACKEND]\n")
    return True


# ---------------------------------------------------------------------------
# OpenUTAU project (.ustx) writing
# ---------------------------------------------------------------------------

def documents_dir():
    if os.name == "nt":
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(260)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0 and buf.value:
                return Path(buf.value)
        except Exception:
            pass
    return Path.home() / "Documents"


def find_diffsinger_singers():
    """Installed OpenUTAU DiffSinger singers: [{'id','colors','phonemes'}]."""
    roots = {documents_dir() / "OpenUtau", Path.home() / "Documents" / "OpenUtau",
             Path.home() / "OneDrive" / "Documents" / "OpenUtau"}
    if os.environ.get("OPENUTAU_HOME"):
        roots.add(Path(os.environ["OPENUTAU_HOME"]))
    found = {}
    for root in roots:
        singers = root / "Singers"
        if not singers.is_dir():
            continue
        for folder in sorted(singers.iterdir()):
            if not (folder / "dsconfig.yaml").exists():
                continue
            colors, phonemes = [], set()
            try:
                text = (folder / "character.yaml").read_text(encoding="utf-8", errors="replace")
                colors = [m.strip().strip("'\"") for m in re.findall(r"^\s*-?\s*color:\s*(.+)$", text, flags=re.M)]
            except OSError:
                pass
            for candidate in (folder / "dsdur" / "phonemes.json", folder / "dsmain" / "phonemes.json"):
                if candidate.exists():
                    try:
                        phonemes = set(json.loads(candidate.read_text(encoding="utf-8")))
                    except (OSError, ValueError):
                        pass
                    break
            found[folder.name] = {"id": folder.name, "colors": colors, "phonemes": phonemes}
    return list(found.values())


def simplify_curve(xs, ys, keep, tolerance=3.0):
    """Ramer-Douglas-Peucker on a curve; indices in `keep` always survive."""
    n = len(xs)
    if n < 3:
        return xs, ys
    xs_a, ys_a = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    kept = np.zeros(n, dtype=bool)
    kept[0] = kept[-1] = True
    kept[list(keep)] = True
    anchors = np.flatnonzero(kept)
    stack = list(zip(anchors[:-1], anchors[1:]))
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        x, yv = xs_a[a + 1:b], ys_a[a + 1:b]
        line = ys_a[a] + (ys_a[b] - ys_a[a]) * (x - xs_a[a]) / (xs_a[b] - xs_a[a])
        dist = np.abs(yv - line)
        k = int(np.argmax(dist))
        if dist[k] > tolerance:
            mid = a + 1 + k
            kept[mid] = True
            stack += [(a, mid), (mid, b)]
    idx = np.flatnonzero(kept)
    return [int(xs[i]) for i in idx], [int(ys[i]) for i in idx]


def pitch_deviation_curve(notes, midi, ticks_per_second, transpose=0):
    """The PITD curve (cents) that makes OpenUTAU's final pitch equal the singer's.

    OpenUTAU builds a note's pitch as a flat step per note (our notes carry no
    portamento), then adds PITD. So PITD = sung pitch - note pitch, sampled
    every 5 ticks, with a pair of points one tick apart at every note change so
    the step in PITD lands exactly on the step in the notes.
    """
    def tick(t):
        return int(round(max(0.0, t) * ticks_per_second))

    xs, ys, keep = [], [], set()
    chains, chain = [], []
    for note in notes:
        if note.get("breath"):
            continue
        if chain and tick(chain[-1]["end"]) != tick(note["start"]):
            chains.append(chain)
            chain = []
        chain.append(note)
    if chain:
        chains.append(chain)

    last_x = -10
    for chain in chains:
        start_tick, end_tick = tick(chain[0]["start"]), tick(chain[-1]["end"])
        lead = int(0.45 * ticks_per_second)
        first_x = max(last_x + 10, start_tick - lead)
        first_x += (-first_x) % 5
        a = max(0, int(first_x / ticks_per_second / FRAME_SEC) - 2)
        b = min(len(midi), int(end_tick / ticks_per_second / FRAME_SEC) + 3)
        seg = midi[a:b].copy()
        valid = np.isfinite(seg)
        # Drop glitches: frames far from the local median are tracking errors.
        if valid.sum() >= 5:
            filled = np.interp(np.arange(len(seg)), np.flatnonzero(valid), seg[valid])
            pad = 7
            padded = np.pad(filled, pad, mode="edge")
            local = np.array([np.median(padded[i:i + 2 * pad + 1]) for i in range(len(seg))])
            valid &= np.abs(seg - local) < 5.0
        if valid.sum() < 2:
            continue
        idx = np.flatnonzero(valid)
        target = np.interp(np.arange(len(seg)), idx, seg[idx])           # holds the edge values
        target = np.convolve(np.pad(target, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")

        boundaries = [tick(n["start"]) for n in chain[1:]]
        sample = set(range(first_x, end_tick, 5))
        for bt in boundaries:
            sample.update((bt - 1, bt))
        sample.add(end_tick - 1)
        sample = sorted(x for x in sample if first_x <= x < end_tick)
        starts = np.array([tick(n["start"]) for n in chain])
        tones = np.array([n["tone"] - transpose for n in chain], dtype=float)
        plain = [bool(n.get("flat")) for n in chain]       # sung as written: no copied pitch movement
        for x in sample:
            k = max(0, int(np.searchsorted(starts, x, side="right")) - 1)
            f = np.interp(x / ticks_per_second / FRAME_SEC - a, np.arange(len(seg)), target)
            value = 0 if plain[k] else int(round(float(np.clip((f - tones[k]) * 100.0, -1200, 1200))))
            if xs and x <= xs[-1]:
                continue
            xs.append(x)
            ys.append(value)
            if x in boundaries or x + 1 in boundaries or x == end_tick - 1:
                keep.add(len(xs) - 1)
        if not xs:
            continue
        # Return to zero outside the phrase so rests do not inherit an offset.
        chain_first = next(i for i, x in enumerate(xs) if x >= first_x)
        keep.add(chain_first)
        if first_x - 5 > last_x:
            xs.insert(chain_first, first_x - 5)
            ys.insert(chain_first, 0)
            keep = {i + 1 if i >= chain_first else i for i in keep}
            keep.add(chain_first)
        xs.append(end_tick)
        ys.append(0)
        keep.add(len(xs) - 1)
        last_x = end_tick
    if not xs:
        return [], []
    return simplify_curve(xs, ys, keep)


SYNC_SR = 11025
SYNC_HOP = 110                         # feature frames of 9.98 ms
SYNC_FRAME = SYNC_HOP / SYNC_SR
SYNC_CLEAR = 20.0                      # correlation peak this many sigmas high = certain match


def onset_features(y, sr=SYNC_SR):
    """Onset strength in 40 mel bands (zero-mean per band), one column per SYNC_FRAME."""
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=4 * SYNC_HOP, hop_length=SYNC_HOP, n_mels=40,
                                         fmin=120, fmax=min(5000, sr / 2))
    flux = np.maximum(0.0, np.diff(np.log1p(mel * 1000.0), axis=1))
    return flux - flux.mean(axis=1, keepdims=True)


def _peak(cc, k):
    """Sub-frame position of the peak at index k (parabolic interpolation)."""
    n = len(cc)
    left, right = cc[(k - 1) % n], cc[(k + 1) % n]
    denom = left - 2 * cc[k] + right
    if not (np.isfinite(left) and np.isfinite(right)) or denom == 0:
        return 0.0
    return float(np.clip(0.5 * (left - right) / denom, -0.5, 0.5))


def find_offset(reference, other, sr=SYNC_SR):
    """How many seconds into `reference` the start of `other` falls.

    Cross-correlates per-band onset envelopes, so it works when `other` is one
    ingredient of `reference` (vocals or instrumental vs. the full mix).
    Returns (offset_seconds, confidence); confidence is the height of the
    correlation peak in standard deviations (above ~20 is a certain match).
    """
    fa, fb = onset_features(reference, sr), onset_features(other, sr)
    n = int(2 ** np.ceil(np.log2(fa.shape[1] + fb.shape[1])))
    spectrum = (np.fft.rfft(fa, n, axis=1) * np.conj(np.fft.rfft(fb, n, axis=1))).sum(axis=0)
    cc = np.fft.irfft(spectrum, n)
    k = int(np.argmax(cc))
    confidence = float((cc[k] - np.median(cc)) / (np.std(cc) + 1e-9))
    lag = k - n if k > n // 2 else k
    return float((lag + _peak(cc, k)) * SYNC_FRAME), confidence


def offset_map(reference, other, sr=SYNC_SR, window=4.0, step=1.0):
    """Piecewise map of `other` onto `reference`, for files that were cut or re-edited.

    Slides a window over `other`, finds where each window sits in `reference`,
    and joins windows that agree. Returns [(start, end, offset, confidence)] in
    seconds of `other`: audio between start and end sits at time + offset in
    `reference`. One element means the two files simply start at different times.
    """
    fa, fb = onset_features(reference, sr), onset_features(other, sr)
    na, nb = fa.shape[1], fb.shape[1]
    w = min(int(window / SYNC_FRAME), nb)
    s = max(1, int(step / SYNC_FRAME))
    n = int(2 ** np.ceil(np.log2(na + w)))
    fa_fft = np.fft.rfft(fa, n, axis=1)
    level = librosa.feature.rms(y=other, frame_length=4 * SYNC_HOP, hop_length=SYNC_HOP)[0]
    level = np.pad(level, (0, max(0, nb - len(level))), mode="edge")[:nb]
    level = 20 * np.log10(np.maximum(level, 1e-7))
    silent = level < np.percentile(level, 95) - 45.0

    starts = list(range(0, max(1, nb - w + 1), s))
    curves, peaks = [], []
    for w0 in starts:
        seg = fb[:, w0:w0 + w]
        cc = np.fft.irfft((fa_fft * np.conj(np.fft.rfft(seg, n, axis=1))).sum(axis=0), n)[:max(1, na - w + 1)]
        z = (cc - np.median(cc)) / (np.std(cc) + 1e-9)
        if silent[w0:w0 + w].mean() > 0.9:                    # (almost) silent window: no evidence
            z = np.zeros_like(z)
        curves.append(z)
        order = np.argsort(z)[::-1][:400]
        found = []
        for k in order:
            if z[k] < 8 or len(found) == 3:
                break
            if all(abs(k - f) > 30 for f in found):
                found.append(int(k))
        peaks.append([(k - w0, float(z[k])) for k in found])

    candidates = sorted({d for p in peaks for d, _ in p})
    clusters = []
    for d in candidates:
        if clusters and d - clusters[-1][-1] <= 3:
            clusters[-1].append(d)
        else:
            clusters.append([d])
    if not clusters:
        offset, confidence = find_offset(reference, other, sr)
        return [(0.0, len(other) / sr, offset, confidence)]
    centers = [int(round(np.median(c))) for c in clusters]

    def fits(i, j):
        """Whether window i lies inside the reference at offset j, so that it can be looked for there."""
        return centers[j] + starts[i] - 2 >= 0 and centers[j] + starts[i] + 3 <= len(curves[i])

    emission = np.full((len(starts), len(centers)), -3.0)
    for i, w0 in enumerate(starts):
        for j, d in enumerate(centers):
            if fits(i, j):
                emission[i, j] = min(100.0, float(curves[i][d + w0 - 2:d + w0 + 3].max()))
    switch = 15.0
    best = emission[0].copy()
    back = np.zeros(emission.shape, dtype=int)
    for i in range(1, len(starts)):
        j_best = int(np.argmax(best))
        stay = best
        jump = best[j_best] - switch
        back[i] = np.where(stay >= jump, np.arange(len(centers)), j_best)
        best = np.maximum(stay, jump) + emission[i]
    j = int(np.argmax(best))
    path = [j]
    for i in range(len(starts) - 1, 0, -1):
        j = int(back[i, j])
        path.append(j)
    path.reverse()

    # Runs of windows that agree -> segments with a refined offset.
    runs = []
    for i, j in enumerate(path):
        if runs and runs[-1][0] == j:
            runs[-1][2] = i
        else:
            runs.append([j, i, i])
    # The windows at either end of a file that starts before the reference or runs on after it stick out
    # past the reference at their own offset: they could not be looked for there, so they went to the next
    # best place - the fade-out of a vocal file was "found" in the middle of the song, and pasted over the
    # singing there. Such a run was never compared with the offset next to it: it is no cut.
    while len(runs) > 1 and not any(fits(i, runs[-2][0]) for i in range(runs[-1][1], runs[-1][2] + 1)):
        end = runs.pop()[2]
        runs[-1][2] = end
    while len(runs) > 1 and not any(fits(i, runs[1][0]) for i in range(runs[0][1], runs[0][2] + 1)):
        begin = runs.pop(0)[1]
        runs[0][1] = begin
    segments = []
    for j, i0, i1 in runs:
        estimates, weights = [], []
        for i in range(i0, i1 + 1):
            k0 = centers[j] + starts[i]
            a, b = max(0, k0 - 2), min(len(curves[i]), k0 + 3)
            if b <= a:
                continue
            k = a + int(np.argmax(curves[i][a:b]))
            if curves[i][k] >= 8:
                estimates.append(k - starts[i] + _peak(curves[i], k))
                weights.append(curves[i][k])
        if not estimates:
            continue
        offset = float(np.average(estimates, weights=weights))
        segments.append([starts[i0], starts[i1] + w, offset, float(np.mean(weights))])
    if not segments:
        offset, confidence = find_offset(reference, other, sr)
        return [(0.0, len(other) / sr, offset, confidence)]

    # Place each cut: the frame where the earlier offset stops explaining the
    # audio and the later one starts, moved to the quietest moment that fits.
    for a, b in zip(segments, segments[1:]):
        lo, hi = max(0, b[0]), min(nb, a[1])
        if hi <= lo:
            lo, hi = min(a[1], b[0]), max(a[1], b[0])
        lo, hi = max(0, lo - 100), min(nb, hi + 100)
        t = np.arange(lo, hi)

        def similarity(offset):
            idx = t + int(round(offset))
            ok = (idx >= 0) & (idx < na)
            out = np.zeros(len(t))
            out[ok] = (fb[:, t[ok]] * fa[:, idx[ok]]).sum(axis=0)
            return out

        gain = np.cumsum(similarity(a[2]) - similarity(b[2]))
        gain = np.concatenate([[0.0], gain])
        top = gain.max()
        cut = lo + int(np.argmax(gain))
        # If there is silence close to that point, cut there instead of mid-sound.
        plateau = np.flatnonzero(gain >= top - 0.10 * (top - gain.min() + 1e-9))
        smooth = np.convolve(level, np.ones(21) / 21, mode="same")
        quietest = lo + int(plateau[np.argmin(smooth[np.clip(lo + plateau, 0, nb - 1)])])
        if smooth[min(quietest, nb - 1)] < smooth[min(cut, nb - 1)] - 15.0:
            cut = quietest
        a[1] = b[0] = cut
    segments[0][0], segments[-1][1] = 0, nb + 1
    return [(s0 * SYNC_FRAME, min(s1 * SYNC_FRAME, len(other) / sr), offset * SYNC_FRAME, confidence)
            for s0, s1, offset, confidence in segments if s1 > s0]


def doubled_pieces(segments):
    """Indexes of the pieces that would land where a longer piece of the same file already is.

    segments = [(start, end, offset, ...)]: the audio between start and end belongs at time + offset.
    Every moment of the song holds one moment of the vocal file, so a short piece on top of a longer
    one is a look-alike - a chorus the file repeats, a quiet bar that resembles another - and writing
    it there would wipe out the singing that really belongs in that place.
    """
    placed, doubled = [], []
    for i in sorted(range(len(segments)), key=lambda i: segments[i][0] - segments[i][1]):     # the longest first
        start, end, offset = segments[i][:3]
        a, b = start + offset, end + offset
        if sum(max(0.0, min(b, there) - max(a, here)) for here, there in placed) > 0.5 * (b - a):
            doubled.append(i)
        else:
            placed.append((a, b))
    return sorted(doubled)


def plan_sync(vocal_path, backing_path, song_path, info=None):
    """Where each stretch of the vocal file belongs on the backing track's timeline.

    Returns [(start, end, offset)] in seconds of the vocal file (audio between
    start and end sits at time + offset in the backing), or None when the files
    cannot be matched. With a full song, info['backing_in_song'] is set to where
    the backing track starts in the song.
    """
    vocals, _, _ = load_audio(Path(vocal_path), sr=SYNC_SR)
    if song_path:
        song, _, _ = load_audio(Path(song_path), sr=SYNC_SR)
        segments = offset_map(song, vocals)
        doubled = doubled_pieces(segments)
        look_alikes = [segments[i] for i in doubled]
        segments = [piece for i, piece in enumerate(segments) if i not in doubled]
        backing_in_song = 0.0
        if backing_path:
            backing, _, _ = load_audio(Path(backing_path), sr=SYNC_SR)
            backing_map = offset_map(song, backing)
            main = max(backing_map, key=lambda seg: seg[1] - seg[0])
            backing_in_song = main[2]
            print(f"Sync: the backing track starts {backing_in_song:+.3f}s into the song (match {main[3]:.0f}).")
            if len(backing_map) > 1:
                print("  Warning: the backing track is itself cut differently from the song "
                      f"({len(backing_map)} pieces); the vocals are lined up with its longest piece.")
            # A stem split off this very song - as long as it, starting with it - belongs nowhere else,
            # however little of the song's rhythm is left in it once the singing is gone.
            own_stem = abs(backing_in_song) < SYNC_FRAME and abs(len(backing) - len(song)) <= SYNC_SR // 10
            if main[3] < SYNC_CLEAR and not own_stem:
                print("  Warning: weak match between the backing track and the song - check the sync by ear.")
        weakest = min(seg[3] for seg in segments)
        if len(segments) == 1:
            print(f"Sync: the vocals start {segments[0][2]:+.3f}s into the song (match {segments[0][3]:.0f}).")
        else:
            print(f"Sync: the vocal file is cut differently from the song - {len(segments)} pieces:")
            for start, end, offset, confidence in segments:
                print(f"    vocals {start:7.2f}-{end:7.2f}s  ->  song {start + offset:7.2f}-{end + offset:7.2f}s"
                      f"  (match {confidence:.0f})")
        for start, end, offset, _ in look_alikes:
            print(f"    vocals {start:7.2f}-{end:7.2f}s also sound like song {start + offset:.2f}-{end + offset:.2f}s, but a "
                  "longer piece of the vocals is already there: " +
                  ("left out." if len(segments) > 1 else "they stay where they are."))
        if weakest < (SYNC_CLEAR if len(segments) == 1 else SYNC_CLEAR / 2):
            print("  Warning: weak match between the vocals and the song - check the sync by ear, "
                  "or set --backing-offset yourself.")
        if info is not None:
            info["backing_in_song"] = backing_in_song
        return [(start, end, offset - backing_in_song) for start, end, offset, _ in segments]

    # No full mix to compare with: vocals and an instrumental only share bleed,
    # so this only works when the separation left some of one in the other.
    backing, _, _ = load_audio(Path(backing_path), sr=SYNC_SR)
    offset, confidence = find_offset(backing, vocals)
    if confidence < SYNC_CLEAR:
        print(f"Sync: could not line the vocals up with the backing track (match {confidence:.0f}; they share "
              "too little). Pass the full song with --song, or set --backing-offset yourself.")
        return None
    print(f"Sync: the vocals start {offset:+.3f}s into the backing track (match {confidence:.0f}).")
    return [(0.0, len(vocals) / SYNC_SR, offset)]


def write_synced_vocals(vocal_path, segments, output_path):
    """Re-assemble the vocal file on the backing track's timeline (silence where it was cut)."""
    import soundfile as sf
    try:
        data, sr = sf.read(str(vocal_path), always_2d=True, dtype="float32")
    except Exception:
        y, sr, _ = load_audio(Path(vocal_path))
        data = y[:, None]
    length = int(round(max(end + offset for _, end, offset in segments) * sr)) + 1
    out = np.zeros((max(length, 1), data.shape[1]), dtype=np.float32)
    fade = max(1, int(0.005 * sr))
    for start, end, offset in segments:
        a, b = int(round(start * sr)), min(len(data), int(round(end * sr)))
        piece = data[a:b].copy()
        if len(piece) > 2 * fade:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
            piece[:fade] *= ramp
            piece[-fade:] *= ramp[::-1]
        at = a + int(round(offset * sr))
        if at < 0:
            piece, at = piece[-at:], 0
        piece = piece[:max(0, len(out) - at)]
        out[at:at + len(piece)] = piece
    # Keep an identical existing file untouched, so the analysis cache stays valid.
    output_path = Path(output_path)
    temp = output_path.with_name(output_path.stem + ".tmp.wav")
    sf.write(str(temp), out, sr, subtype="PCM_16")
    if output_path.exists() and output_path.stat().st_size == temp.stat().st_size and \
            hashlib.sha1(output_path.read_bytes()).digest() == hashlib.sha1(temp.read_bytes()).digest():
        temp.unlink()
        return False
    temp.replace(output_path)
    return True


def write_ustx(notes, output_path, vocal_path, tempo, curve, singer, phonemizer,
               backing_path=None, backing_offset=0.0, backing_is_song=False,
               reference_track=True, has_pitch_curve=True):
    """Write an OpenUTAU project. Returns True on success.

    Track 1 is the cover vocal (notes + pitch curve). The backing audio goes on
    track 2 (muted when it is the full original song rather than an
    instrumental), the analysed vocals on a muted track for A/B comparison.
    """
    if not notes:
        return False
    output_path = Path(output_path)
    ticks_per_second = 480.0 * tempo / 60.0
    bar = 480 * 4

    def tick(t):
        return int(round(max(0.0, t) * ticks_per_second))

    def text(value):
        return json.dumps(str(value), ensure_ascii=False)

    def relative(path):
        try:
            return os.path.relpath(Path(path).resolve(), output_path.resolve().parent)
        except ValueError:                      # different drive
            return str(Path(path).resolve())

    # If the backing file starts before the vocal file, the vocals move right.
    vocal_shift = max(0.0, backing_offset) if backing_path else 0.0
    backing_shift = max(0.0, -backing_offset) if backing_path else 0.0
    part_position = tick(vocal_shift)

    lines = [
        f"name: {text(output_path.stem)}",
        'comment: "Generated from vocals by diffsingerGenbasedoffvocals.py"',
        "output_dir: Vocal", "cache_dir: UCache", 'ustx_version: "0.6"',
        f"bpm: {tempo:g}", "beat_per_bar: 4", "beat_unit: 4",
        "expressions: {}",
        "key: 0",
        "time_signatures:", "- bar_position: 0", "  beat_per_bar: 4", "  beat_unit: 4",
        "tempos:", "- position: 0", f"  bpm: {tempo:g}",
        "tracks:",
    ]

    def add_track(name, color, mute=False, volume=0.0, singer_info=None, vocal=False):
        if singer_info:
            lines.append(f"- singer: {text(singer_info['id'])}")
            lines.append(f"  phonemizer: {phonemizer}")
            lines.extend(["  renderer_settings:", "    renderer: DIFFSINGER"])
        else:
            lines.append(f"- phonemizer: {phonemizer if vocal else 'OpenUtau.Core.DefaultPhonemizer'}")
        lines.extend([f"  track_name: {text(name)}", f"  track_color: {color}",
                      f"  mute: {'true' if mute else 'false'}", "  solo: false",
                      f"  volume: {volume:g}", "  pan: 0"])
        colors = (singer_info or {}).get("colors") or [""]
        lines.append("  voice_color_names:")
        lines.extend(f"  - {text(c)}" for c in colors)

    add_track("Cover vocal", "Blue", singer_info=singer, vocal=True)
    track_count = 1
    wave_parts = []
    if backing_path:
        if backing_is_song:
            add_track("Original song (muted reference)", "Green", mute=True)
        else:
            add_track("Instrumental", "Green")
        wave_parts.append((backing_path, track_count, tick(backing_shift)))
        track_count += 1
    if reference_track:
        add_track("Original vocals (muted reference)", "Orange", mute=True)
        wave_parts.append((vocal_path, track_count, part_position))
        track_count += 1

    last_end = tick(notes[-1]["end"])
    duration = ((last_end + bar) // bar + 1) * bar
    lines += ["voice_parts:", f"- duration: {duration}", '  name: "Vocal"', '  comment: ""',
              "  track_no: 0", f"  position: {part_position}", "  notes:"]
    previous_end = 0
    for note in notes:
        position = max(tick(note["start"]), previous_end)
        end = max(tick(note["end"]), position + 15)      # OpenUTAU's minimum note is 10 ticks
        previous_end = end
        lyric = note["lyric"] + (f"[{note['hint']}]" if note.get("hint") else "")
        lines += [f"  - position: {position}", f"    duration: {end - position}", f"    tone: {note['tone']}",
                  f"    lyric: {text(lyric)}", "    pitch:", "      data:"]
        if has_pitch_curve:
            # Flat pitch points: the real pitch movement lives in the PITD curve.
            lines += ["      - {x: 0, y: 0, shape: io}", "      - {x: 30, y: 0, shape: io}",
                      "      snap_first: false"]
        else:
            lines += ["      - {x: -40, y: 0, shape: io}", "      - {x: 40, y: 0, shape: io}",
                      "      snap_first: true"]
        # Vibrato only where no real pitch movement was copied for the note.
        vibrato = 0
        if (not has_pitch_curve or note.get("flat")) and not note.get("breath") \
                and note["end"] - note["start"] >= VIBRATO_MIN_LENGTH:
            vibrato = 65
        lines.append(f"    vibrato: {{length: {vibrato}, period: 175, depth: 25, in: 20, out: 20, "
                     "shift: 0, drift: 0, vol_link: 0}")
        lines += ["    phoneme_expressions: []", "    phoneme_overrides: []"]
    xs, ys = curve if curve else ([], [])
    if xs:
        lines += ["  curves:", f"  - xs: [{', '.join(map(str, xs))}]", f"    ys: [{', '.join(map(str, ys))}]",
                  "    abbr: pitd"]
    else:
        lines.append("  curves: []")

    if wave_parts:
        lines.append("wave_parts:")
        for path, track_no, position in wave_parts:
            lines += [f"- name: {text(Path(path).name)}", '  comment: ""', f"  track_no: {track_no}",
                      f"  position: {position}", f"  relative_path: {text(relative(path))}",
                      f"  file_duration_ms: {audio_duration_seconds(Path(path)) * 1000:.3f}"]
    else:
        lines.append("wave_parts: []")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def resolve_audio_path(audio_arg, script_dir):
    if not audio_arg:
        for name in ("vocals.wav", "vocals.mp3"):
            if (script_dir / name).exists():
                print(f"Found {name}")
                return script_dir / name
        return script_dir / "vocals.wav"
    audio_path = Path(audio_arg).expanduser()
    if not audio_path.exists() and (script_dir / audio_arg).exists():
        return script_dir / audio_arg
    return audio_path


def choose_singer(requested):
    """Resolve --singer into {'id','colors','phonemes'} or None."""
    if requested.lower() == "none":
        return None
    installed = find_diffsinger_singers()
    if requested.lower() == "auto":
        if len(installed) == 1:
            print(f"Using the installed DiffSinger singer '{installed[0]['id']}'.")
            return installed[0]
        if installed:
            print("Several DiffSinger singers are installed (" + ", ".join(s["id"] for s in installed)
                  + "); pick one with --singer. The project is written without a singer.")
        return None
    for info in installed:
        if info["id"].lower() == requested.lower():
            return info
    return {"id": requested, "colors": [], "phonemes": set()}


# ---------------------------------------------------------------------------
# Second voices (a layer split off the vocals, sung on its own track)
# ---------------------------------------------------------------------------

LAYER_SAME = 0.8           # semitones: a layer this close to the main line (or an octave off) only doubles it
LAYER_BURIED_DB = 22.0     # a layer this far below the main vocals at that moment is separation leakage
LAYER_MIN_STRETCH = 0.25   # seconds: shorter bits of a second voice are not sung
LAYER_MIN_TOTAL = 4.0      # seconds: a layer with less than this is not worth a track


def layer_mask(midi, sung, db, main_midi, main_sung, main_db):
    """Frames where a second voice sings something the main line does not.

    `midi/sung/db` describe the layer (backing voices split off the vocals), `main_*` the
    full vocals the main notes are made from - on the same timeline. Left out: frames where
    the layer only doubles the main line (the same note or an octave away), frames where
    it is buried far under the main vocals (leakage from the split), and bits too short to
    sing. Kept: harmonies, a voice humming or talking under different words, and singing
    the main line did not follow. Returns (keep mask, seconds doubled, seconds buried).
    """
    n = min(len(midi), len(main_midi))
    keep = np.zeros(len(midi), dtype=bool)
    layer = sung[:n] & np.isfinite(midi[:n])
    both = layer & main_sung[:n] & np.isfinite(main_midi[:n])
    interval = midi[:n] - main_midi[:n]
    folded = np.abs(interval - 12.0 * np.round(interval / 12.0))
    doubled = both & (folded <= LAYER_SAME)
    buried = layer & main_sung[:n] & (db[:n] < main_db[:n] - LAYER_BURIED_DB)
    keep[:n] = layer & ~doubled & ~buried
    # A second voice is a line of its own: fill short gaps, then drop scraps.
    hole = int(round(0.08 / FRAME_SEC))
    for a, b in runs_of(~keep):
        if 0 < a and b < len(keep) and b - a <= hole and sung[a:b].all():
            keep[a:b] = True
    least = int(round(LAYER_MIN_STRETCH / FRAME_SEC))
    both_full = np.zeros(len(keep), dtype=bool)
    both_full[:n] = both
    folded_full = np.full(len(keep), np.inf)
    folded_full[:n] = np.where(both, folded, np.inf)
    for a, b in runs_of(keep):
        if b - a < least:
            keep[a:b] = False
            continue
        # A stretch whose pitch scatters around the main line's (or an octave off) is still a double.
        here = both_full[a:b]
        if here.mean() > 0.5 and np.median(folded_full[a:b][here]) <= 1.0:
            keep[a:b] = False
    return keep, np.count_nonzero(doubled) * FRAME_SEC, np.count_nonzero(buried) * FRAME_SEC


def trim_layer_notes(notes, keep, lyric="ooh"):
    """Cut a second voice's notes to the stretches where it sings apart from the main line.

    A word's note may run on over a stretch that was left out (where the voice only doubles
    the main line); there it would sing the main line's note once more. Each note keeps only
    the part inside the kept stretch it starts in; a note left after a gap - the rest of a
    word whose start was cut away - is sung as `lyric`.
    """
    out = []
    for note in notes:
        a = int(note["start"] / FRAME_SEC)
        b = max(a + 1, int(np.ceil(note["end"] / FRAME_SEC)))
        inside = keep[a:b]
        if not inside.any():
            continue
        first = a + int(np.argmax(inside))
        last = first
        while last < b and last < len(keep) and keep[last]:
            last += 1
        note = dict(note, start=max(note["start"], first * FRAME_SEC), end=min(note["end"], last * FRAME_SEC))
        if note["end"] - note["start"] < 0.06:
            continue
        if note["lyric"] in ("+", "+~") and (not out or note["start"] - out[-1]["end"] > 0.05):
            note["lyric"] = lyric                    # its word's start was cut away
        out.append(note)
    return out


# Wordless singing: the vowel heard (phoneme groups of the aligner) and the word that sings it.
VOCALISE = (("ah", ("AA", "AO", "AE", "AH")), ("ooh", ("UW", "UH", "W")), ("oh", ("OW",)),
            ("ee", ("IY", "IH", "Y")), ("eh", ("EH", "EY")), ("um", ("M", "N", "NG")))
HELD_ON = 0.15             # seconds: singing this soon after a note is that note held on, not a new "ooh"


def vocalise_lyric(post, vocab, start, end, default="ooh"):
    """The vowel a wordless stretch is sung on ("ah", "ooh", "oh", "ee", "eh", or "um" for
    humming), from the aligner's phoneme probabilities; `default` when it is unclear."""
    if post is None or not vocab:
        return default
    seg = post[int(start / ALIGN_FRAME):max(int(start / ALIGN_FRAME) + 1, int(end / ALIGN_FRAME))]
    if not len(seg):
        return default
    scores = {lyric: float(sum(seg[:, vocab[p]].sum() for p in phones if p in vocab)) for lyric, phones in VOCALISE}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 0.2 * len(seg) else default


VOWEL_CHANGE = 0.25        # seconds: a new vowel held this long inside wordless singing starts a new note
VOWEL_OPENING = 0.1        # seconds: what is heard for less than this before the first vowel is no vowel of its own


def vowel_segments(post, vocab, start, end, default="ooh"):
    """[(start, end, vowel word)] covering [start, end): where the sung vowel changes.

    The aligner's phoneme probabilities, summed per vowel group and smoothed over 150 ms,
    give the vowel heard at each moment; a change that lasts VOWEL_CHANGE or longer starts
    a new segment ("ooh" opening into "ah"). What is heard for less than VOWEL_OPENING
    before the first such vowel is the voice finding it (the "w" of a "wah"), no vowel of
    its own: as a segment it would be a note of a few hundredths of a second, which no
    voice can sing. Without probabilities: one segment.
    """
    if post is None or not vocab:
        return [(start, end, default)]
    a = int(start / ALIGN_FRAME)
    b = max(a + 1, min(len(post), int(end / ALIGN_FRAME)))
    if b - a < 2:
        return [(start, end, vocalise_lyric(post, vocab, start, end, default))]
    groups = [(word, [vocab[p] for p in phones if p in vocab]) for word, phones in VOCALISE]
    scores = np.stack([post[a:b][:, idx].sum(axis=1) if idx else np.zeros(b - a) for _, idx in groups], axis=1)
    width = 7
    scores = np.stack([np.convolve(np.pad(col, width, mode="edge"), np.ones(2 * width + 1) / (2 * width + 1),
                                   mode="valid") for col in scores.T], axis=1)
    best = np.argmax(scores, axis=1)
    least = int(round(VOWEL_CHANGE / ALIGN_FRAME))
    opening = int(round(VOWEL_OPENING / ALIGN_FRAME))
    cuts, current = [0], best[0]
    i = 0
    while i < len(best):
        if best[i] != current:
            j = i
            while j < len(best) and best[j] == best[i]:
                j += 1
            if j - i >= least:                            # a vowel held long enough to count
                if i >= opening:                          # (sooner, it is the first vowel itself)
                    cuts.append(i)
                current = best[i]
            i = j
        else:
            i += 1
    cuts.append(len(best))
    out = []
    for s, e in zip(cuts, cuts[1:]):
        seg_start = start if s == 0 else (a + s) * ALIGN_FRAME
        seg_end = end if e == len(best) else (a + e) * ALIGN_FRAME
        out.append((seg_start, seg_end, vocalise_lyric(post, vocab, seg_start, seg_end, default)))
    return out


def hum_notes(notes, sung, midi, plain, lyric="ooh", do_split=True, post=None, vocab=None, estimated=None):
    """Notes for what is sung without words ("ooh"s, "aah"s, humming). Returns (notes, how many added).

    Only words become notes, so a stretch of singing without words would be left out.
    Singing that runs straight on from a note (within HELD_ON) is that note held longer: it
    is joined on with slurs. Anything else gets the vowel it is sung on (vowel_segments) on
    its first note, a new note where the vowel changes, and slurs over its pitch changes.
    Where its pitch was tracked clearly (`estimated` frames are the exceptions), the pitch
    curve is drawn from the original even in background singing, so it sounds as sung.
    """
    covered = np.zeros(len(sung), dtype=bool)
    for note in notes:
        covered[int(note["start"] / FRAME_SEC):int(np.ceil(note["end"] / FRAME_SEC))] = True
    ends = sorted(((note["end"], i) for i, note in enumerate(notes) if not note.get("breath")))
    added = []
    least = int(round(0.3 / FRAME_SEC))
    for a, b in runs_of(sung & ~covered):
        if b - a < least:
            continue
        start = a * FRAME_SEC
        before = [notes[i] for end, i in ends if start - HELD_ON <= end <= start + FRAME_SEC]
        held = bool(before)
        if held:
            start = before[-1]["end"]                      # close the gap: one held note
        if plain is not None and estimated is not None and float(np.mean(estimated[a:b])) < 0.3:
            plain[a:b] = False                             # a clear pitch: copy it
        for k, (vs, ve, word) in enumerate(vowel_segments(post, vocab, start, b * FRAME_SEC, lyric)):
            pieces = pitch_pieces(vs, ve, midi, do_split, plain)
            for j, (s, e, tone) in enumerate(pieces):
                continuing = j > 0 or (k == 0 and held)
                added.append({"start": s, "end": e, "tone": tone, "lyric": "+~" if continuing else word,
                              "flat": bool(plain[a:b].mean() > 0.5) if plain is not None else False})
    return sorted(notes + added, key=lambda note: note["start"]), len(added)


def main(argv=None):
    args = parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    audio_path = resolve_audio_path(args.audio, script_dir)
    use_cache = not args.no_cache
    print(f"Audio file: {audio_path}")
    if not audio_path.exists():
        print("Audio file not found. Pass one with --audio <path>, or place "
              "'vocals.wav'/'vocals.mp3' next to the script.")
        return 1
    if args.tempo <= 0:
        print("--tempo must be positive.")
        return 1
    backing_path = Path(args.backing).expanduser() if args.backing else None
    song_path = Path(args.song).expanduser() if args.song else None
    for label, value in (("--backing", backing_path), ("--song", song_path)):
        if value is not None and not value.exists():
            print(f"{label} file not found: {value}")
            return 1

    if args.out:
        ust_file = Path(args.out).expanduser()
        if not ust_file.is_absolute():
            ust_file = Path.cwd() / ust_file
    else:
        ust_file = audio_path.parent / (audio_path.stem + ".ust")

    # Line the vocals up with the backing track before anything else: when the
    # vocal file was cut differently, the analysis runs on a re-assembled copy.
    timeline_path = backing_path or song_path
    backing_offset = 0.0
    # Where the analysed vocal file starts in the full song (None = unknown): timed captions
    # belong to the song's video, so this is what puts them on the vocal file's timeline.
    vocal_in_song = None if song_path is not None else 0.0
    if timeline_path is not None and not args.no_ustx:
        sync_info = {}
        if args.backing_offset is not None:
            backing_offset = args.backing_offset
            plan = None
        else:
            try:
                plan = plan_sync(audio_path, backing_path, song_path, sync_info)
            except Exception as exc:
                print(f"Could not sync with the backing track ({type(exc).__name__}: {exc}); "
                      "placing it at the start.")
                plan = None
        if plan and len(plan) > 1:
            synced = audio_path.with_name(audio_path.stem + "_synced.wav")
            changed = write_synced_vocals(audio_path, plan, synced)
            print(f"{'Wrote' if changed else 'Reusing'} {synced.name}: the vocals re-assembled on the backing "
                  "track's timeline.\n  The notes are made from this copy, so they stay in sync with the backing.")
            audio_path = synced
            if "backing_in_song" in sync_info:
                vocal_in_song = sync_info["backing_in_song"]
        else:
            if plan:
                backing_offset = plan[0][2]
                if "backing_in_song" in sync_info:
                    vocal_in_song = backing_offset + sync_info["backing_in_song"]
            print(f"Backing track: the vocal file starts {backing_offset:+.3f}s after the backing file starts.")

    print("Loading audio...")
    y, sr, decode_path = load_audio(audio_path)
    audio_duration = len(y) / sr
    print(f"Audio duration: {audio_duration:.2f}s")

    correct, cues = None, None
    if args.lyrics:
        lyrics_text, cues = get_lyrics_from_source(args.lyrics, script_dir)
        if lyrics_text:
            correct = lyric_words(lyrics_text)

    # Showing Whisper the real lyrics makes it transcribe (and time) them far better.
    prompt = " ".join(correct[:150]) if correct else None
    try:
        words, language = transcribe_words(decode_path, args.model, args.language, prompt, use_cache, args.device)
    except Exception as exc:
        print(f"Whisper failed: {exc}")
        return 1
    language = (args.language or language or "").lower()
    if language and not args.language:
        print(f"Whisper language: {language} - if that is wrong, force it with --language.")
    words = clean_words(words)
    print(f"Whisper found {len(words)} words.")
    heard = [dict(w) for w in words]          # Whisper's own timing: the best for speech

    midi, sung, db, flat = extract_pitch(y, sr, decode_path, use_cache)
    pitched = sung.copy()
    midi, sung, lead_ins = drop_lead_ins(midi, sung, db)
    midi, sung, noise = drop_noise(y, sr, midi, sung, db, flat)
    not_voice = pitched & ~sung              # breaths, gasps, hisses: no word belongs there
    flat = flat & sung
    layer_gain = 0.0
    if args.layer_of:
        # A second voice: keep only what it sings apart from the main line.
        main_path = Path(args.layer_of).expanduser()
        main_y, main_sr, main_decode = load_audio(main_path)
        main_midi, main_sung, main_db, _ = extract_pitch(main_y, main_sr, main_decode, use_cache)
        keep, doubled_s, buried_s = layer_mask(midi, sung, db, main_midi, main_sung, main_db)
        n = min(len(keep), len(main_db))
        under = keep[:n] & main_sung[:n]
        level = float(np.median(db[:n][under] - main_db[:n][under])) if under.any() else -10.0
        layer_gain = float(np.clip(level, -18.0, 0.0))
        midi = np.where(keep, midi, np.nan)
        sung, flat = sung & keep, flat & keep
        kept = np.count_nonzero(keep) * FRAME_SEC
        print(f"Second voice: {kept:.1f}s sung apart from the main line (left out {doubled_s:.1f}s that only "
              f"doubles it and {buried_s:.1f}s buried under it); it sits {level:+.1f} dB under the main vocals.")
        if kept < LAYER_MIN_TOTAL:
            print("Too little of a second voice to give it a track of its own.")
            if args.layer_into and Path(args.layer_into).exists():
                import tunelab_project as tlq
                tlq.add_vocal_track(args.layer_into, [], args.tempo, args.layer_name)   # removes an old one
            LAST_RUN.clear()
            LAST_RUN.update(layer_notes=0)
            return 0
    print(f"Sung audio: {np.count_nonzero(sung) * FRAME_SEC:.1f}s in {len(runs_of(sung))} voiced stretches.")

    # One cover voice sings it all: a single melody line, in a register that voice can reach.
    singer = None if args.no_ustx else choose_singer(args.singer)
    voice_range = cover_voice_range(args.voice_range, cover_voice_ids(singer, args.tunelab_voice), script_dir)
    if voice_range == "vocals":
        midi, voice_range, message = keep_register(y, sr, midi, flat)
        if message:
            print(message)
    elif voice_range is not None:
        midi, message = fit_register(y, sr, midi, flat, voice_range)
        if message:
            print(message)
    midi, blips = drop_pitch_blips(midi)
    # Where the pitch is rough - an estimate, or singing far in the background - the cover
    # voice gets plain notes and sings them with its own pitch model.
    background = background_mask(db, sung)
    plain = flat | background
    cleaned = []
    if lead_ins:
        cleaned.append(f"left out {lead_ins:.1f}s of quiet sounds that run into a loud phrase (breaths, risers)")
    if noise:
        cleaned.append(f"left out {noise:.1f}s of gasps and hisses that had been given a note")
    if blips:
        cleaned.append(f"smoothed over {blips} pitch blips too quick to be sung")
    if background.any():
        cleaned.append(f"{np.count_nonzero(background) * FRAME_SEC:.1f}s of background singing gets plain notes")
    if cleaned:
        print("Against voice cracks: " + "; ".join(cleaned) + ".")
    if cues and vocal_in_song is None:
        print("The captions are timed, but where the vocals sit in the song is unknown - "
              "matching the lyrics by their words instead.")
        cues = None
    if cues:
        # Timed lyrics from another recording (lrclib.net, or captions of another cut) can be
        # seconds off this one; move them to where they agree best with what Whisper heard.
        shift = -vocal_in_song
        count = sum(len(line) for _, _, line in cues)
        best, at_best, at_given = best_cue_shift(cues, words, shift)
        if at_best >= at_given + max(4, 0.02 * count) and abs(best - shift) >= 0.1:
            print(f"The lyric times run {best - shift:+.2f}s off this recording - moved them "
                  f"({at_given} -> {at_best} of {count} words now where Whisper heard them).")
            shift = best
        if max(at_best, at_given) < 0.25 * count:
            print(f"The lyric times do not match this recording (at best {max(at_best, at_given)} of {count} words "
                  "where Whisper heard them) - matching the lyrics by their words instead.")
            cues = None
        else:
            cues = fit_cues(cues, shift, sung, audio_duration)
    if cues:
        words = clean_words(align_cued_lyrics(words, cues))
    elif correct and words:
        words = clean_words(align_lyrics(words, correct))
    if not words:
        print("No words found in the audio. Nothing generated.")
        return 1
    if not args.keep_unvoiced and not correct:      # words from a lyric sheet are never hallucinations
        words = drop_unsung_words(words, sung)

    english = language.startswith("en")
    aligned = None
    post, vocab = None, None
    if english and not args.no_align:
        try:
            post, vocab = phone_posteriors(y, sr, decode_path, use_cache)
            aligned = align_syllables(words, post, vocab, sung, db, voiced_onsets(y, sr, sung), midi, not_voice)
            if aligned is None:
                print("Phoneme alignment found no valid path; falling back to Whisper's timings.")
        except ImportError as exc:
            print(f"Phoneme alignment needs extra packages ({exc}). Install them with:\n"
                  "    pip install transformers cmudict\nFalling back to Whisper's word timings.")
        except Exception as exc:
            print(f"Phoneme alignment failed ({type(exc).__name__}: {exc}); falling back to Whisper's timings.")
    elif not english and not args.no_align:
        print("Phoneme alignment is English-only; using refined Whisper word timings.")

    if aligned is not None:
        words = aligned
        slur = "+~"
        released = release_word_ends(words, midi, background)
        given_room = spread_squeezed_syllables(words, midi)
        respaced = spread_background_lines(words, background, sung, midi)
        if released or given_room or respaced:
            print("  Syllables the aligner could not place by ear: " + "; ".join(part for part in (
                f"{released} words that ran on over a breath or an echo end where their singing ends" if released else "",
                f"{given_room} squeezed into a stutter were given room in the long note next to them" if given_room else "",
                f"{respaced} background chant lines spaced evenly" if respaced else "") if part) + ".")
    else:
        if args.no_refine:
            print("Boundary refinement disabled (--no-refine); using Whisper timings.")
        else:
            words = refine_words(words, sung, detect_onsets(y, sr), args.snap)
        words = words_to_syllable_plan(words)
        slur = "+"       # without syllable timing, let "+" walk through the word's syllables

    spoken = speak_phrases(words, heard, y, db, sung, midi, flat, plain, voice_range, pitched=pitched)
    if spoken:
        print(f"Spoken lines: {spoken} words are spoken, not sung - timed by Whisper, joined like speech and given "
              "a speaking pitch curve.")
    fixes = []
    notes = build_notes(words, midi, plain, do_split=not args.no_split, slur_lyric=slur, fixes=fixes)
    if args.layer_of:
        notes = trim_layer_notes(notes, sung, args.hum_lyric)
    if not args.no_wordless:
        # Singing without words ("ooh"s, "aah"s, humming, a note held past its word) gets notes too.
        notes, hummed = hum_notes(notes, sung & ~not_voice, midi, plain, args.hum_lyric,
                                  do_split=not args.no_split, post=post, vocab=vocab, estimated=flat)
        if hummed:
            sung_on = collections.Counter(n["lyric"] for n in notes if n["lyric"] in dict(VOCALISE) or
                                          n["lyric"] == args.hum_lyric)
            print(f"Singing without words: {hummed} notes added (held notes and "
                  + ", ".join(f"{count} '{word}'" for word, count in sung_on.most_common()) + ").")
    notes = finalize_tones(notes, transpose=args.transpose)
    for a, b, tone in fixes:                 # the pitch curve follows the notes where a crack was taken out
        frames = np.arange(a, min(b, len(midi)))
        midi[frames[np.isfinite(midi[frames])]] = tone
    lengthened = lengthen_short_notes(notes)
    if lengthened:
        print(f"{lengthened} short syllables before a rest lengthened to {AUDIBLE_NOTE:.2f}s so the voice can sound them.")
    closed = close_tiny_gaps(notes, 480.0 * args.tempo / 60.0)
    if closed:
        print(f"{closed} gap{'s' if closed > 1 else ''} between notes too short to be a rest closed "
              "(the note before is held).")
    joined = join_short_slurs(notes, 480.0 * args.tempo / 60.0)
    if joined:
        print(f"{joined} pitch slur{'s' if joined > 1 else ''} too short to be sung joined to the note before.")
    syllable_notes = sum(1 for n in notes if n["lyric"] == "+")
    slur_notes = sum(1 for n in notes if n["lyric"] == "+~")
    print(f"{len(words)} words -> {len(notes)} notes "
          f"({syllable_notes} extra syllables, {slur_notes} pitch slurs)."
          + (f" {len(fixes)} cracks inside syllables (a short jump of more than a fifth) taken out."
             if fixes else ""))

    phonemes ={p.lower() for p in (singer or {}).get("phonemes", ())}
    arpabet = {p.lower() for p in ARPA_VOWELS | ARPA_GLIDES | ARPA_UNVOICED | ARPA_VOICED}
    can_hint = bool(phonemes) and all(p in phonemes or "en/" + p in phonemes for p in arpabet)
    if not (args.hints == "on" or (args.hints == "auto" and can_hint)):
        for note in notes:
            note.pop("hint", None)

    want_breaths = not args.layer_of and (args.breaths == "on" or (
        args.breaths == "auto" and singer is not None and "AP" in singer.get("phonemes", ())))
    if want_breaths:
        breaths = detect_breaths(y, sr, notes, sung, db)
        # A breath heard before a background chant is not the breath of whoever sings it.
        breaths = [b for b in breaths if not background[min(len(background) - 1, int(b["end"] / FRAME_SEC) + 2)]]
        if breaths:
            notes = sorted(notes + breaths, key=lambda n: n["start"])
            print(f"Added {len(breaths)} breath notes (AP) where the singer breathes in.")

    print(f"Writing UST: {ust_file}")
    ok = write_ust(notes, str(ust_file), audio_duration, tempo=args.tempo)

    if ok and not args.no_ustx:
        ticks_per_second = 480.0 * args.tempo / 60.0
        curve = None
        if not args.no_pitch_curve:
            curve = pitch_deviation_curve(notes, midi, ticks_per_second, transpose=args.transpose)
            print(f"Copied the singer's pitch curve ({len(curve[0])} points).")
        phonemizer = args.phonemizer
        if phonemizer == "auto":
            phonemizer = ENGLISH_PHONEMIZER if english else "OpenUtau.Core.DefaultPhonemizer"
        ustx_file = ust_file.with_suffix(".ustx")
        print(f"Writing OpenUTAU project: {ustx_file}")
        ok = write_ustx(notes, ustx_file, audio_path, args.tempo, curve, singer, phonemizer,
                        backing_path=timeline_path, backing_offset=backing_offset,
                        backing_is_song=backing_path is None,
                        reference_track=not args.no_reference_track, has_pitch_curve=curve is not None)

    if ok and args.tunelab != "off":
        try:
            import tunelab_project as tlq
            voices = tlq.find_tunelab_voices()
            if args.tunelab == "on" or voices:
                voice = args.tunelab_voice
                if voice == "auto":
                    wanted = (singer or {}).get("id")
                    voice = wanted if wanted in voices else (voices[0] if len(voices) == 1 else None)
                ticks_per_second = 480.0 * args.tempo / 60.0
                lines = None if args.no_pitch_curve else tlq.pitch_lines(
                    notes, midi, FRAME_SEC, ticks_per_second, transpose=args.transpose, flat=plain)
                vocal_shift = max(0.0, backing_offset) if timeline_path else 0.0
                audio_tracks = []
                if timeline_path:
                    audio_tracks.append(("Original song (muted reference)" if backing_path is None
                                         else "Instrumental", timeline_path, max(0.0, -backing_offset),
                                         backing_path is None))
                if not args.no_reference_track:
                    audio_tracks.append(("Original vocals (muted reference)", audio_path, vocal_shift, True))
                if args.layer_into:
                    added = tlq.add_vocal_track(args.layer_into, notes, args.tempo, args.layer_name, voice_id=voice,
                                                pitch=lines, steps=args.tunelab_steps, gain_db=layer_gain)
                    print(f"Added the track '{args.layer_name}' ({len(notes)} notes, {layer_gain:+.1f} dB) to the "
                          f"TuneLab Q project {Path(args.layer_into).name}." if added else
                          "No notes for the second voice - the project is left as it was.")
                else:
                    tlpx_file = ust_file.with_suffix(".tlpx")
                    print(f"Writing TuneLab Q project: {tlpx_file}"
                          + (f" (voice '{voice}')" if voice else " (pick a voice in TuneLab Q)"))
                    tlq.write_tlpx(notes, tlpx_file, args.tempo, voice_id=voice, pitch=lines,
                                   audio_tracks=audio_tracks, part_offset=vocal_shift,
                                   export_name=ust_file.stem + "_vocal", steps=args.tunelab_steps,
                                   breaths=args.tunelab_breaths == "on")
        except Exception as exc:
            print(f"Could not write the TuneLab Q project ({type(exc).__name__}: {exc}).")

    if ok:
        # For scripts that call main() and carry on with the result (make_cover.py).
        LAST_RUN.clear()
        LAST_RUN.update(ust=ust_file, analysed_vocal=audio_path, backing=timeline_path,
                        backing_is_song=backing_path is None and timeline_path is not None,
                        backing_offset=backing_offset if timeline_path else 0.0, tempo=args.tempo,
                        layer_notes=len(notes) if args.layer_of else None, layer_gain=layer_gain)
        print("Done! Open the .ustx in OpenUTAU or the .tlpx in TuneLab Q and render with DiffSinger.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
