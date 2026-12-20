"""Make a DiffSinger cover of a song in one go.

    python make_cover.py                                   (asks for everything)
    python make_cover.py --title "Song" --artist "Artist"
    python make_cover.py --song <link> --vocals <link> --instrumental <link>

Give a song name and artist, or links/files for the full song, the vocals
only (acapella) and the instrumental - any mix of the two. What is missing is
searched on YouTube; what cannot be found is split off the full song with
Demucs. Then:

  1. the notes are made from the vocals (timing + pitch curve copied),
  2. the project opens in OpenUTAU or TuneLab Q - you press Export there,
  3. the exported vocal is mixed with the instrumental -> "<name> (cover).mp3",
     and the two halves of that mix on their own -> "<name> (cover vocals).mp3"
     and "<name> (cover instrumental).mp3".

Everything for one song lands in covers/<Artist - Song>/.
Only download and cover music you have the right to use.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLES = ("song", "vocals", "instrumental")
ROLE_TEXT = {"song": "full song", "vocals": "vocals only (acapella)", "instrumental": "instrumental"}
QUERY = {"song": "{artist} {title} official audio", "vocals": "{artist} {title} acapella vocals only",
         "instrumental": "{artist} {title} official instrumental"}
WANT = {"song": ("official audio", "audio", "lyric", "official"),
        "vocals": ("acapella", "a cappella", "acappella", "vocals only", "vocal only", "isolated vocal", "only vocals"),
        "instrumental": ("instrumental", "karaoke", "off vocal", "backing track", "no vocals")}
AVOID = {"song": ("cover", "remix", "live", "slowed", "sped", "nightcore", "instrumental", "karaoke", "acapella",
                  "a cappella", "reaction", "8d", "hour", "loop", "mashup", "concert", "reverb", "edit"),
         "vocals": ("cover", "remix", "live", "slowed", "sped", "nightcore", "instrumental", "karaoke", "reaction",
                    "8d", "hour", "mashup", "reverb", "tutorial", "filtered"),
         "instrumental": ("cover", "remix", "live", "slowed", "sped", "nightcore", "acapella", "a cappella",
                          "reaction", "8d", "hour", "piano", "guitar", "violin", "orchestra", "lofi", "music box",
                          "lower key", "higher key", "mashup", "tutorial", "reverb")}


def say(text=""):
    print(text, flush=True)


def ask(prompt, default=""):
    if not sys.stdin or not sys.stdin.isatty():
        return default
    try:
        answer = input(prompt).strip().strip('"')
    except EOFError:
        return default
    return answer or default


def read_text(path):
    """A text file's contents, whatever Notepad saved it as: UTF-8 (with or without its mark), UTF-16 or ANSI."""
    raw = Path(path).read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def is_link(text):
    return bool(re.match(r"https?://", text or "", flags=re.I))


def safe_name(text):
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", text).strip(" .")
    return re.sub(r"\s+", " ", text)[:80] or "cover"


def words_of(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower().replace("'", ""))


# ---------------------------------------------------------------------------
# Finding and downloading audio
# ---------------------------------------------------------------------------

def search(query, count=10):
    import yt_dlp
    options = {"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True}
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(f"ytsearch{count}:{query}", download=False)
    return [e for e in (info or {}).get("entries") or [] if e and e.get("id")]


def pick(role, title, artist, song_seconds=None):
    """Best YouTube match for a role, or None. Returns {'url','title','channel','duration'}."""
    try:
        entries = search(QUERY[role].format(artist=artist, title=title))
    except Exception as exc:
        say(f"  Search failed ({type(exc).__name__}: {exc}).")
        return None
    title_words, artist_words = set(words_of(title)), set(words_of(artist))
    best, best_score = None, 0.0
    for rank, entry in enumerate(entries):
        name = (entry.get("title") or "").lower()
        channel = (entry.get("channel") or entry.get("uploader") or "").lower()
        found = set(words_of(name))
        if not title_words <= found:
            continue
        if artist_words and not artist_words <= (found | set(words_of(channel))):
            continue
        extra = name
        for word in title_words | artist_words:                 # a song called "Live" is not a live version
            extra = re.sub(rf"\b{re.escape(word)}\b", " ", extra)
        if any(re.search(rf"\b{re.escape(bad)}", extra) for bad in AVOID[role]):
            continue
        wanted = any(key in name for key in WANT[role])
        if role != "song" and not wanted:
            continue
        duration = entry.get("duration")
        if duration and not 60 <= duration <= 900:
            continue
        if duration and song_seconds and not 0.6 <= duration / song_seconds <= 1.25:
            continue
        score = 10.0 - rank * 0.5 + (3.0 if wanted else 0.0)
        if role == "song" and (channel.endswith("- topic") or "official audio" in name):
            score += 4.0
        if duration and song_seconds:
            score -= abs(duration / song_seconds - 1.0) * 6.0
        if score > best_score:
            best_score = score
            best = {"url": f"https://www.youtube.com/watch?v={entry['id']}", "title": entry.get("title") or "",
                    "channel": entry.get("channel") or entry.get("uploader") or "", "duration": duration}
    return best


def download(url, folder, name, captions_language=None):
    """Download a link's audio as <name>.wav. Returns (wav path, captions path or None, video title)."""
    import yt_dlp
    options = {"format": "bestaudio/best", "outtmpl": str(folder / f"{name}.%(ext)s"), "noplaylist": True,
               "quiet": True, "no_warnings": True, "noprogress": True, "overwrites": True,
               "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}]}
    if captions_language:
        options.update(writesubtitles=True, subtitleslangs=[captions_language + ".*", captions_language],
                       subtitlesformat="vtt")
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
    wav = folder / f"{name}.wav"
    if not wav.exists():
        raise RuntimeError(f"download produced no audio for {url}")
    captions = sorted(folder.glob(f"{name}.*.vtt"))
    return wav, (captions[0] if captions else None), (info or {}).get("title") or ""


def bring(source, folder, name, captions_language=None):
    """A link is downloaded, a file is used where it is. Returns (path, captions, title)."""
    if is_link(source):
        say(f"  Downloading {name} ...")
        return download(source, folder, name, captions_language)
    path = Path(source).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{name}: file not found: {source}")
    # Captions downloaded with it earlier (song.en.vtt next to song.wav) still belong to it.
    captions = sorted(path.parent.glob(f"{path.stem}.*.vtt")) if captions_language else []
    return path, (captions[0] if captions else None), path.stem


def video_info(url):
    """What YouTube says about a link (title, artist, track, uploader), without downloading it."""
    import yt_dlp
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True, "skip_download": True}) as ydl:
        return ydl.extract_info(url, download=False) or {}


VIDEO_WORDS = {"lyrics", "lyric", "video", "audio", "visualizer", "visualiser", "official", "hd", "hq", "4k", "mv"}
VIDEO_FILLERS = {"music", "with", "w", "full"}


def about_the_video(text):
    """True if the words only say what kind of video it is: "Lyrics", "Official Music Video", "HD".

    One of "Audio", "Video" or "Official" alone is not taken for that: it can be the song's name.
    """
    words = words_of(text)
    if not words or (len(words) == 1 and words[0] in ("audio", "video", "official")):
        return False
    return all(w in VIDEO_WORDS or w in VIDEO_FILLERS for w in words) and any(w in VIDEO_WORDS for w in words)


def without_video_words(text):
    """ "Lanterns Lyrics" -> "Lanterns", "Lanterns with lyrics HD" -> "Lanterns": the name before such an ending."""
    words = text.split()
    for at in range(1, len(words)):
        if about_the_video(" ".join(words[at:])):
            return " ".join(words[:at]).rstrip(" -+,")
    return text


def title_and_artist(info):
    """(song title, artist) from a video's details: its music tags, else "Artist - Title" in its name."""
    def tidy(text):
        text = re.sub(r"\s*[\(\[][^\)\]]*(official|video|audio|lyric|visuali[sz]er|version|remaster|hd|4k|mv|"
                      r"explicit|clean|feat\.?|ft\.?)[^\)\]]*[\)\]]", "", text or "", flags=re.I)
        return re.sub(r"\s+", " ", text).strip(" -|")
    track, artist = info.get("track"), info.get("artist") or info.get("creator")
    if track and artist:
        return tidy(track), tidy(artist.split(",")[0])
    name = re.sub(r"\s+[–—]\s+|\s*\|\s*", " - ", tidy(info.get("title") or ""))
    uploader = re.sub(r"\s*-\s*Topic$|VEVO$|\s*Official$", "", info.get("uploader") or "", flags=re.I).strip()
    parts = [part.strip() for part in name.split(" - ") if part.strip()]
    # "Artist - Song - Lyrics", "Artist - Song | Official Video": what only describes the video is not
    # the song (a lyric video's song was looked up, and its folder named, as "Song - Lyrics").
    channel = set(words_of(uploader)) - {"the"}
    named = [part for part in parts if not about_the_video(part)]
    while len(named) > 2 and words_of(named[-1]) in (["audio"], ["video"], ["official"]):
        named.pop()
    if len(named) == 1 and channel and set(words_of(named[0])) - {"the"} == channel:
        named = parts                               # "Artist - Lyrics" on the artist's channel: a song of that name
    parts = [without_video_words(part) for part in named or parts[:1]]
    by_channel = [i for i, part in enumerate(parts) if channel and set(words_of(part)) - {"the"} == channel]
    if len(parts) >= 3 and by_channel:              # "Something - Song (extra) - Channel Name"
        i = by_channel[0]
        return tidy(parts[i - 1] if i > 0 else parts[i + 1]), uploader
    if len(parts) == 2 and by_channel == [1]:       # "Song - Artist", on the artist's own channel
        return tidy(parts[0]), uploader
    if len(parts) >= 2:
        return tidy(" - ".join(parts[1:])), tidy(parts[0])
    return (parts[0] if parts else name), uploader


def separate(song, folder):
    """Split the full song into vocals and instrumental with Demucs. Returns (vocals, instrumental)."""
    out = folder / "separated"
    vocals, backing = out / "htdemucs" / "vocals.wav", out / "htdemucs" / "no_vocals.wav"
    if vocals.exists() and backing.exists() and vocals.stat().st_mtime >= Path(song).stat().st_mtime:
        say("  Using the stems separated earlier.")
        return vocals, backing
    try:
        import demucs  # noqa: F401
    except ImportError:
        raise RuntimeError("separating needs Demucs: run install.bat again, or  pip install demucs")
    say("  Separating vocals and instrumental with Demucs (several minutes on a CPU) ...")
    # "-d cpu": the split stays on the CPU on every PC, also where PyTorch can use a graphics card.
    subprocess.run([sys.executable, "-m", "demucs", "--two-stems", "vocals", "-d", "cpu", "-o", str(out),
                    "--filename", "{stem}.{ext}", str(song)], check=True)
    if not (vocals.exists() and backing.exists()):
        raise RuntimeError("Demucs finished without writing the stems")
    return vocals, backing


def audio_seconds(path):
    import soundfile as sf
    info = sf.info(str(path))
    return info.frames / info.samplerate


def lrclib_lyrics(title, artist, song_seconds=None):
    """Lyrics from lrclib.net, an open lyrics database. Returns (text, timed) or (None, False).

    timed: the text is .lrc with the time of every line (used only when the database's
    recording is as long as this one, so the times fit); otherwise plain lyrics.
    """
    import requests
    title = re.sub(r"\s*[\(\[][^\)\]]*[\)\]]", "", title).strip() or title       # "Song (FNAF3)" -> "Song"
    want_title = set(words_of(title.replace("&", " and ")))
    want_artist = set(words_of(artist.replace("&", " and "))) - {"the", "and"}
    headers = {"User-Agent": "VocalsToUst cover maker (personal use)"}
    best, best_key = None, None
    for params in ({"track_name": title, "artist_name": artist}, {"q": f"{artist} {title}"}, {"track_name": title}):
        try:
            answer = requests.get("https://lrclib.net/api/search", params=params, headers=headers, timeout=20)
            answer.raise_for_status()
            results = answer.json()
        except Exception as exc:
            say(f"  lrclib.net did not answer ({type(exc).__name__}).")
            return None, False
        for item in results if isinstance(results, list) else []:
            if item.get("instrumental") or not (item.get("syncedLyrics") or item.get("plainLyrics")):
                continue
            if not want_title <= set(words_of(item.get("trackName") or "")):
                continue
            if want_artist and not want_artist & set(words_of((item.get("artistName") or "").replace("&", " and "))):
                continue
            off = abs(float(item.get("duration") or 0) - song_seconds) if song_seconds else 99.0
            fits = bool(item.get("syncedLyrics")) and off <= 3.0
            key = (fits, -off)
            if best_key is None or key > best_key:
                best, best_key = (item, fits), key
        if best:
            break
    if not best:
        return None, False
    item, fits = best
    if fits:
        return item["syncedLyrics"], True
    text = item.get("plainLyrics") or re.sub(r"\[\d+:\d+(?:[.:]\d+)?\]", "", item["syncedLyrics"])
    return (text, False) if len(text.split()) >= 30 else (None, False)


def paste_lyrics(folder):
    """Let the user paste the lyrics into <folder>/lyrics.txt. Returns the file, or None if left empty."""
    path = folder / "lyrics.txt"
    if not path.exists():
        path.write_text("", encoding="utf-8")
    say(f"\nPaste the song's lyrics into the file that opens (one sung line per line), save it and close it:\n"
        f"    {path}")
    if os.name == "nt":
        subprocess.run(["notepad.exe", str(path)])
    else:
        ask("Press Enter when the file is saved. ")
    text = read_text(path)
    return path if len(text.split()) >= 10 else None


def own_lyrics(folder):
    """Lyrics the user put in the cover folder: lyrics.txt (or .lrc/.vtt/.srt) with some words in it."""
    for ext in (".txt", ".lrc", ".vtt", ".srt"):
        path = folder / f"lyrics{ext}"
        if path.exists() and len(read_text(path).split()) >= 10:
            return path
    return None


def genius_lyrics(title, artist):
    """Lyrics from the song's Genius page, if the usual address exists."""
    slug = "-".join(words_of((artist or "").replace("&", " and ")) + words_of((title or "").replace("&", " and ")))
    if not slug:
        return None
    import diffsingerGenbasedoffvocals as gen
    text = gen.fetch_lyrics_from_genius(f"https://genius.com/{slug.capitalize()}-lyrics")
    return text if text and len(text.split()) >= 30 else None


# ---------------------------------------------------------------------------
# Editors
# ---------------------------------------------------------------------------

def find_openutau():
    if os.environ.get("OPENUTAU_EXE") and Path(os.environ["OPENUTAU_EXE"]).exists():
        return Path(os.environ["OPENUTAU_EXE"])
    for root in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("LOCALAPPDATA", ""),
                 str(Path.home() / "Downloads"), str(Path.home() / "Desktop")):
        for pattern in ("OpenUtau/OpenUtau.exe", "OpenUtau*/OpenUtau.exe", "Programs/OpenUtau/OpenUtau.exe"):
            for hit in Path(root).glob(pattern) if root else ():
                return hit
    return None


def is_running(image):
    try:
        out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {image}", "/NH"], capture_output=True, text=True)
        return image.lower() in out.stdout.lower()
    except OSError:
        return False


def tunelab_title():
    """The title of TuneLab Q's window ('' when it is not running)."""
    try:
        out = subprocess.run(["tasklist", "/v", "/fo", "csv", "/nh", "/fi", "IMAGENAME eq TuneLab Q.exe"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    fields = re.findall(r'"([^"]*)"', out.splitlines()[0]) if out.strip() else []
    return fields[-1] if len(fields) >= 9 else ""


def open_project(app, project):
    """Start the editor with the project. Returns the instructions to show."""
    import tunelab_project as tlq
    if app == "tunelab":
        exe, image = tlq.find_tunelab_exe(), "TuneLab Q.exe"
        steps = ["Wait until TuneLab Q has finished rendering the whole song (the note colours stop changing).",
                 "Open the Export panel (the arrow-out-of-a-box icon on the left) and press Export.",
                 "File name, folder and track are already filled in - leave them as they are."]
        try:    # projects made or saved before export settings were fixed: 96000 Hz, 32-bit float
            tlq.set_export_format(project)
            # The export folder and the audio files, with their full paths: a project is kept without
            # them (they name this PC's folders, see tlq.forget_folder) and gets them to be rendered.
            tlq.follow_folder(project)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        # Handing TuneLab Q the project it has open already can make it quit: say what to do instead.
        if Path(project).name.lower() in tunelab_title().lower():
            return [f"The project is open in TuneLab Q already:", f"    {project}",
                    "If it was changed outside TuneLab Q since it was opened (step 3, layers on/off), load it "
                    "again with File > Open there."] + steps
    else:
        exe, image = find_openutau(), "OpenUtau.exe"
        steps = ["In OpenUTAU choose  File > Export Audio > Export Wav Files  and wait for the progress bar."]
    opened = False
    # TuneLab Q runs once: a second start hands the project to the open window, which loads it
    # (whatever project was open there is replaced - save it first if you changed it).
    if exe and (app == "tunelab" or not is_running(image)):
        try:
            subprocess.Popen([str(exe), str(project)], cwd=str(Path(exe).parent))
            opened = True
        except OSError:
            pass
    editor = "TuneLab Q" if app == "tunelab" else "OpenUTAU"
    head = [f"The project is opening in {editor}." if opened else
            f"Open the project in {editor} (File > Open):", f"    {project}"]
    if opened:
        head.insert(1, "If it does not load by itself, use File > Open:")
    return head + steps


# ---------------------------------------------------------------------------
# After the export
# ---------------------------------------------------------------------------

def unrendered_share(cover, reference, reference_offset=0.0):
    """Share of the time the original sings in which the exported cover is completely silent."""
    import librosa
    import numpy as np
    rate, hop = 11025, 1024
    a, _ = librosa.load(str(cover), sr=rate, mono=True)
    b, _ = librosa.load(str(reference), sr=rate, mono=True)
    shift = int(round(reference_offset * rate))
    b = np.concatenate([np.zeros(max(0, shift), dtype=b.dtype), b[max(0, -shift):]])
    n = min(len(a), len(b))
    level = lambda y: 20 * np.log10(librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0] + 1e-9)
    la, lb = level(a[:n]), level(b[:n])
    sung = lb > np.percentile(lb, 95) - 25
    if len(a) < len(b):                                    # the export stopped early
        tail = level(b[n:]) if len(b) - n > 4096 else np.array([])
        missing = int((tail > np.percentile(lb, 95) - 25).sum())
    else:
        missing = 0
    total = int(sung.sum()) + missing
    return (int((sung & (la < -75)).sum()) + missing) / max(1, total)


def _settled(wav, pause=3.0):
    """(modified, size) of a file that has stopped changing for `pause` seconds: the editor has finished
    writing it. None while it is still being written, or when it is gone."""
    try:
        stat = wav.stat()
        time.sleep(pause)
        again = wav.stat()
    except OSError:
        return None
    key = (again.st_mtime, again.st_size)
    return key if key == (stat.st_mtime, stat.st_size) else None


def _exports(export, since=None):
    """{file: (modified, size)} of the exported .wav files in an Export folder, those written since `since`.

    A file the editor is replacing at this moment (gone, or not to be read) is left out: it is
    there again at the next look.
    """
    found = {}
    for wav in Path(export).glob("*.wav") if Path(export).is_dir() else ():
        try:
            stat = wav.stat()
        except OSError:
            continue
        if stat.st_size >= 100_000 and (since is None or stat.st_mtime >= since):
            found[wav] = (stat.st_mtime, stat.st_size)
    return found


def _export_order(state, found):
    """(sort key putting the main vocal first, test for a re-export of the main vocal under another name)."""
    main_name = Path(state.get("project", "")).stem + "_vocal"

    def main_first(w):                                     # ("... Cover vocal copy" is a track of the user's own)
        stem = w.stem.lower()
        return w.stem != main_name, not stem.endswith("cover vocal"), "cover vocal" not in stem, -found[w][1]

    def copy_of_main(w):                                   # "<name>_vocal (1).wav": an earlier export again
        return re.fullmatch(re.escape(main_name) + r"\s*(\(\d+\)|-\d+|copy)", w.stem, flags=re.I) is not None
    return main_first, copy_of_main


def latest_export(folder, state):
    """The newest export in <folder>/Export, without waiting: [main vocal, other vocal tracks...] or []."""
    found = _exports(Path(folder) / "Export")
    if not found:
        return []
    main_first, copy_of_main = _export_order(state, found)
    newest = max(modified for modified, _ in found.values())
    batch = [w for w in found if newest - found[w][0] <= 60]            # one export writes all its tracks at once
    main = sorted(batch, key=main_first)[0]
    others = [w for w in batch if w != main and not copy_of_main(w)] if state.get("layers") else []
    return [main] + sorted(others)


def wait_for_export(folder, since, state):
    """Block until the editor's export shows up in <folder>/Export. Returns [main vocal, other vocal tracks...].

    A project with second voices exports one file per vocal track; they are all picked up.
    The main vocal is checked for parts the editor had not rendered yet.
    """
    export = folder / "Export"
    export.mkdir(exist_ok=True)
    seen = {}
    say("\nWaiting for the exported vocal in:")
    say(f"    {export}")
    say("(Ctrl+C stops waiting; run  make_cover.bat --finish \"" + str(folder) + "\"  later to mix.)\n")

    while True:
        found = _exports(export, since)
        main_first, copy_of_main = _export_order(state, found)
        for wav in sorted(found, key=main_first):
            if seen.get(wav) == found[wav]:
                continue
            key = _settled(wav)
            if key is None:
                continue
            seen[wav] = key
            try:
                share = unrendered_share(wav, state["analysed_vocal"], state["reference_offset"] - state["offset"])
            except Exception as exc:                   # not a sound file (yet), or the original vocal is gone
                say(f"  {wav.name} could not be checked ({type(exc).__name__}: {exc}).\n"
                    "  Export again, and I will pick it up.")
                continue
            if share > 0.15:
                say(f"  {wav.name}: {share:.0%} of the singing is still silent - the editor had not finished "
                    "rendering.\n  Wait for the render to finish, export again, and I will pick it up.")
                continue
            # The other vocal tracks of the same export: written within a minute of this one.
            others = []
            if state.get("layers"):
                time.sleep(5)
                others = [w for w, (modified, _) in _exports(export, since).items()
                          if w != wav and abs(modified - key[0]) <= 60 and not copy_of_main(w) and _settled(w, 1.0)]
            say(f"  Found {wav.name}" + (" and " + ", ".join(w.name for w in others) if others else "") + ".")
            return [wav] + sorted(others)
        time.sleep(2)


def mix_parts(state):
    """The files the two halves of a cover's mix go into: (the vocals alone, the instrumental alone)."""
    folder = Path(state["folder"])
    return folder / f"{state['name']} (cover vocals).wav", folder / f"{state['name']} (cover instrumental).wav"


def forget_project_folder(state):
    """The export is in: take this PC's folders out of the TuneLab Q project again.

    It held them to be rendered (open_project). Left there they go wherever the .tlpx goes -
    another PC, someone it is shared with - and name the user's folders. TuneLab Q, if it
    still has the project open, keeps what it loaded, and exports again to the same place.
    """
    project = Path(str(state.get("project") or ""))
    if project.suffix.lower() != ".tlpx" or not project.is_file():
        return
    try:
        import tunelab_project as tlq
        tlq.forget_folder(project)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass


def mix(state, vocals, extra=()):
    """Mix the exported vocal track(s) with the instrumental. Returns the MP3 (or WAV).

    Next to the mix its two halves are written on their own (mix_parts): the vocals as they
    are in the mix, and the instrumental - to use one without the other, or to balance them again.
    extra: more mix_cover.py options, such as ["--vocal-gain", "2"].
    """
    folder = Path(state["folder"])
    vocals = vocals if isinstance(vocals, (list, tuple)) else [vocals]
    forget_project_folder(state)
    if not state.get("instrumental"):
        say("No instrumental, so there is nothing to mix. The cover vocal is:\n    " + str(vocals[0]))
        return vocals[0]
    out = folder / f"{state['name']} (cover).wav"
    # "--name=value": a negative offset such as -4.5e-06 would otherwise be read as an option name.
    command = [sys.executable, str(HERE / "mix_cover.py")]
    for vocal in vocals:
        command += ["--vocal", str(vocal)]
    vocals_alone, backing_alone = mix_parts(state)
    command += ["--backing", state["instrumental"],
               "--out", str(out), "--out-vocal", str(vocals_alone), "--out-backing", str(backing_alone),
               f"--offset={float(state['offset']):.6f}",
               "--reference-vocal", state["analysed_vocal"],
               f"--reference-offset={float(state['reference_offset']):.6f}", "--mp3"]
    if state.get("song"):
        command += ["--reference-song", state["song"]]
    command += [str(option) for option in extra]
    say("Mixing ...")
    subprocess.run(command, check=True)
    mp3 = out.with_suffix(".mp3")
    say("Next to the mix, its two halves on their own (together they are the mix):\n"
        f"    {vocals_alone.stem}   - the cover's vocals as mixed, no instrumental\n"
        f"    {backing_alone.stem}   - the instrumental, no vocals")
    return mp3 if mp3.exists() else out


def finish(folder):
    state = read_state(folder)
    if not state:
        say(f"No cover.json in {folder} - that is not a folder made by make_cover.")
        return 1
    vocal = wait_for_export(Path(state["folder"]), state.get("opened_at") or 0.0, state)
    result = mix(state, vocal)
    say(f"\nDone! Your cover:\n    {result}")
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

LAYER_TRACKS = (("backing", "Backing vocal"), ("lead", "Extra lead"))


def add_layers(gen, args, folder, name, run):
    """Give the voices the main line does not follow tracks of their own. Returns the track names added.

    The vocals are split into the lead voice and the voices around it (vocal_layers.py);
    each part is compared with the main line, and whatever it sings apart from it -
    harmonies, humming, talking, a melody under a louder harmony - becomes a vocal track
    in the TuneLab Q project.
    """
    tlpx = folder / f"{name}.tlpx"
    if args.layers == "off" or not tlpx.exists():
        return []
    import vocal_layers
    if not vocal_layers.available():
        if args.layers == "on":
            say("Vocal layers need onnxruntime (pip install onnxruntime) and the model "
                f"{vocal_layers.MODEL} - see vocal_layers.py. Making the cover with one vocal track.")
        return []
    try:
        parts = dict(zip(("lead", "backing"), vocal_layers.split(run["analysed_vocal"], folder / "separated" / "layers")))
    except Exception as exc:
        say(f"Could not split the vocals into layers ({type(exc).__name__}: {exc}); one vocal track only.")
        return []
    added = []
    for part, track in LAYER_TRACKS:
        say(f"\nSecond voices: the {part} part ...")
        command = ["--audio", str(parts[part]), "--layer-of", str(run["analysed_vocal"]), "--layer-into", str(tlpx),
                   "--layer-name", track, "--out", str(folder / f"{name} ({track.lower()}).ust"),
                   "--model", args.model]
        if args.language:
            command += ["--language", args.language]
        if args.device:
            command += ["--device", args.device]
        if args.steps:
            command += ["--tunelab-steps", str(args.steps)]
        if args.voice_range:
            command += ["--voice-range", args.voice_range]
        try:
            if gen.main(command) == 0 and gen.LAST_RUN.get("layer_notes"):
                added.append(track)
        except Exception as exc:
            say(f"  The {part} part could not be made into notes ({type(exc).__name__}: {exc}).")
    say(f"\nVocal tracks: the main vocal" + (" + " + " + ".join(added) if added else " only (no second voice found)")
        + ".")
    return added


def ask_voice_kind(gen):
    """Ask once what kind of voice the installed DiffSinger voice is, and keep the answer in voice_ranges.txt."""
    try:
        installed = gen.find_diffsinger_singers()
        ids = gen.cover_voice_ids(installed[0] if len(installed) == 1 else None)
        known = gen.read_voice_ranges(HERE)
    except Exception:
        return
    if not ids or any(voice.lower() in known for voice in ids):
        return
    say(f"\nWhat kind of voice is '{ids[0]}'? The melody is put in a register it can sing.")
    answer = ask("  1 = female   2 = male   3 = gender-neutral   4 = very high female   5 = very deep male   [1]: ", "1")
    kind = {"1": "female", "2": "male", "3": "neutral", "4": "high", "5": "deep"}.get(answer) or gen.voice_kind(answer)
    if kind is None and gen.parse_voice_range(answer):
        kind = answer                                     # two notes, such as F3-E5
    kind = kind or "female"
    gen.remember_voice_range(HERE, ids[0], kind)
    say(f"  Noted in voice_ranges.txt:  {ids[0]}: {kind}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--title", help="song name")
    parser.add_argument("--artist", help="who the song is by")
    for role in ROLES:
        parser.add_argument(f"--{role}", help=f"link or file: {ROLE_TEXT[role]}")
    parser.add_argument("--lyrics", help="lyrics: text/caption file or Genius URL (default: found automatically)")
    parser.add_argument("--paste-lyrics", action="store_true",
                        help="open lyrics.txt in the cover folder in Notepad to paste the song's lyrics, and use them")
    parser.add_argument("--language", default=None, help="language code of the song, e.g. en (default: detected)")
    parser.add_argument("--model", default="turbo", help="Whisper model (turbo = best words, small = faster)")
    parser.add_argument("--device", choices=("cpu", "cuda", "xpu"), default=None,
                        help="where Whisper runs (default: cpu, or what this PC's device.txt says - setup.bat writes it)")
    parser.add_argument("--steps", type=int, default=None,
                        help="DiffSinger sampling steps for the TuneLab Q project (more = cleaner, slower render)")
    parser.add_argument("--voice-range", default=None, metavar="MODE",
                        help="the register the cover sings in: vocals (the default: as the original vocals), or "
                             "gendered pitch - female, male, neutral (gender-neutral), high (a very high female "
                             "voice), deep (a very deep male voice), two notes like F3-E5, or voice (the cover "
                             "voice's line in voice_ranges.txt, asked once per voice) - which moves the melody by "
                             "octaves into that voice's range; off = no change. The PC's default is the 'default:' "
                             "line in voice_ranges.txt")
    parser.add_argument("--layers", choices=("auto", "on", "off"), default="auto",
                        help="second voices on vocal tracks of their own (harmonies, humming, talking under the "
                             "singing) in the TuneLab Q project. auto = what layers.txt says (layers_on.bat / "
                             "layers_off.bat write it), else on when the separation model is installed")
    parser.add_argument("--app", choices=("ask", "openutau", "tunelab"), default="ask",
                        help="editor that renders the cover")
    parser.add_argument("--yes", action="store_true", help="accept the search results without asking")
    parser.add_argument("--no-search", action="store_true",
                        help="do not search YouTube: use only the links/files given (the rest is split off the song)")
    parser.add_argument("--no-separate", action="store_true", help="never split the song with Demucs")
    parser.add_argument("--no-wait", action="store_true", help="stop after making the project")
    parser.add_argument("--finish", metavar="FOLDER", help="only wait for the export of an earlier cover and mix it")
    parser.add_argument("--out", default=None, help="folder for the cover (default: covers/<Artist - Song>)")
    parser.add_argument("--redo", metavar="FOLDER",
                        help="make the notes of an earlier cover again from its downloaded audio (no download), e.g. "
                             "after putting lyrics.txt there or with --paste-lyrics; other options override its settings")
    return parser.parse_args(argv)


def layers_default():
    """'on' / 'off' as layers.txt next to the scripts says (layers_on.bat / layers_off.bat), else 'auto'."""
    try:
        word = read_text(HERE / "layers.txt").split()[0].strip().lower()
    except (OSError, IndexError):
        return "auto"
    return word if word in ("on", "off") else "auto"


STATE_FILES = ("project", "analysed_vocal", "instrumental", "song")


def read_state(folder):
    """An earlier cover's cover.json as a dict ({} if there is none), for the folder it is in now."""
    try:
        state = json.loads((Path(folder) / "cover.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return moved_state(state, folder) if isinstance(state, dict) else {}


def write_state(folder, state):
    (Path(folder) / "cover.json").write_text(json.dumps(state, indent=1), encoding="utf-8")


def moved_state(state, folder):
    """A cover's state for the folder the cover is in now.

    cover.json names its files with their full paths. After the cover folder - or a folder
    above it - was moved or renamed, those paths lead nowhere: the files that lay inside the
    old folder are taken from this one. A file kept somewhere else (vocals or an instrumental
    given by hand) stays where it is.
    """
    here = Path(folder).resolve()
    old = state.get("folder")
    if not old or Path(old) == here:
        return state
    for key in STATE_FILES:
        value = state.get(key)
        if not value:
            continue
        try:
            inside = Path(value).relative_to(old)
        except ValueError:
            continue
        if (here / inside).exists() or not Path(value).exists():
            state[key] = str(here / inside)
    state["folder"] = str(here)
    return state


def choose_cover(given=None, prompt="Which cover?"):
    """A cover folder: the one given (a folder, or a file in it), else picked by number from covers\\. None if none."""
    if given and given.strip().lower() not in ("ask", "?"):
        path = Path(given.strip().strip('"')).expanduser()
        if not path.exists() and (HERE / path).exists():
            path = HERE / path
        path = path.resolve()
        folder = path.parent if path.is_file() else path
        if not folder.is_dir():
            say(f"No such cover folder: {folder}")
            return None
        return folder
    root = HERE / "covers"
    folders = sorted(p for p in root.iterdir() if p.is_dir() and (p / "cover.json").exists()) if root.is_dir() else []
    if not folders:
        say("There are no covers in covers\\ yet.")
        return None
    say(prompt)
    for number, folder in enumerate(folders, 1):
        say(f"  {number:2d}  {folder.name}")
    answer = ask("Number: ")
    if not answer.isdigit() or not 1 <= int(answer) <= len(folders):
        say("No cover chosen.")
        return None
    return folders[int(answer) - 1]


def given_vocals(analysed):
    """The vocal file a cover was made from: the one that was analysed, or the file that one was made of.

    Vocals cut differently from the song are analysed as "<name>_synced.wav", a copy the generator
    re-assembles on the backing track's timeline. Making the cover again starts from the file that
    copy was made of, when it is still next to it, so that the two are lined up afresh - a copy that
    was put together wrongly once would stay wrong for good.
    """
    if not analysed or not Path(analysed).stem.endswith("_synced"):
        return analysed
    stem = Path(analysed).stem[:-len("_synced")]
    made_of = sorted(p for p in Path(analysed).parent.glob(glob.escape(stem) + ".*")
                     if p.suffix.lower() in (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".wma", ".aiff"))
    return str(made_of[0]) if made_of else analysed


def redo_from(args):
    """Fill in args to make an earlier cover again from the files in its folder. Returns False if impossible."""
    if args.redo.strip().lower() in ("", "ask", "?"):
        chosen = choose_cover()
        if chosen is None:
            return False
        args.redo = str(chosen)
    folder = Path(args.redo).expanduser().resolve()
    state = read_state(folder)
    if not folder.is_dir():
        say(f"No such cover folder: {folder}")
        return False
    if " - " in folder.name:
        folder_artist, folder_title = folder.name.split(" - ", 1)
    else:
        folder_artist, folder_title = "", folder.name
    args.title = args.title or state.get("title") or folder_title
    args.artist = args.artist if args.artist is not None else (state.get("artist") or folder_artist)
    args.out, args.no_search = str(folder), True
    if args.app == "ask" and state.get("app"):
        args.app = state["app"]
    for key in ("steps", "voice_range", "language"):
        if getattr(args, key) is None and state.get(key) is not None:
            setattr(args, key, state[key])
    song = state.get("song") or str(folder / "song.wav")
    if not args.song and Path(song).exists():
        args.song = song
    separated = (folder / "separated" / "htdemucs" / "vocals.wav").resolve()
    vocal = given_vocals(state.get("analysed_vocal"))
    if not args.vocals and state.get("vocals_given") and vocal and Path(vocal).exists() and Path(vocal).resolve() != separated:
        args.vocals = vocal
    backing = state.get("instrumental")
    if not args.instrumental and backing and Path(backing).exists() and "separated" not in Path(backing).parts:
        args.instrumental = backing
    if not (args.song or args.vocals):
        say(f"{folder} has no downloaded song or vocals to work from.")
        return False
    say(f"Making the notes of '{folder.name}' again from its downloaded audio.")
    return True


def main(argv=None):
    args = parse_args(argv)
    if args.finish:
        return finish(args.finish)
    if args.layers == "auto":
        args.layers = layers_default()
    sys.path.insert(0, str(HERE))
    interactive = bool(sys.stdin and sys.stdin.isatty()) and not args.yes

    if args.redo:
        if not redo_from(args):
            return 1
    given = {role: getattr(args, role) for role in ROLES}
    link = next((given[role] for role in ("song", "vocals") if given[role] and is_link(given[role])), None)
    if link and not (args.title and args.artist):
        try:
            found_title, found_artist = title_and_artist(video_info(link))
        except Exception as exc:
            say(f"Could not read the video's details ({type(exc).__name__}); give --title and --artist.")
            found_title, found_artist = "", ""
        args.title, args.artist = args.title or found_title, args.artist or found_artist
        if args.title:
            say(f"Song: {args.title}" + (f"  by  {args.artist}" if args.artist else "") + "  (from the video)")
    if not args.title and not any(given.values()):
        say("Make a cover. Type a song name and artist - or leave them empty and paste links.\n")
        args.title = ask("Song name: ")
        args.artist = ask("Artist: ")
        if not args.title:
            for role in ROLES:
                given[role] = ask(f"Link or file - {ROLE_TEXT[role]} (Enter to skip): ") or None
    title, artist = (args.title or "").strip(), (args.artist or "").strip()
    if not title and not (given["vocals"] or given["song"]):
        say("Nothing to do: give a song name, or at least a link to the vocals or the full song.")
        return 1

    name = safe_name(f"{artist} - {title}" if artist and title else title or "cover " + time.strftime("%Y-%m-%d %H%M"))
    folder = (Path(args.out).expanduser() if args.out else HERE / "covers" / name).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    say(f"\nCover folder: {folder}\n")
    captions_language = (args.language or "en").lower()

    # 1. Collect the audio -----------------------------------------------------------------
    files, captions, song_seconds = {}, None, None
    for role in ROLES:
        source = given[role]
        if not source and title and not args.no_search:
            say(f"Searching YouTube for the {ROLE_TEXT[role]} ...")
            found = pick(role, title, artist, song_seconds)
            if found:
                length = f"{int(found['duration'] // 60)}:{int(found['duration'] % 60):02d}" if found["duration"] else "?"
                say(f"  Found: {found['title']}  [{found['channel']}, {length}]")
                source = found["url"]
                if interactive:
                    answer = ask("  Enter = use it, s = skip it, or paste another link/file: ")
                    source = None if answer.lower() == "s" else answer or source
            else:
                say("  Nothing suitable found.")
                if interactive:
                    source = ask("  Paste a link/file, or press Enter to go on without: ") or None
        if not source:
            continue
        try:
            path, subs, _ = bring(source, folder, role, captions_language if role == "song" else None)
        except Exception as exc:
            say(f"  Could not get the {ROLE_TEXT[role]} ({type(exc).__name__}: {exc}).")
            continue
        files[role] = path
        if role == "song":
            captions, song_seconds = subs, audio_seconds(path)

    given_files = dict(files)
    need_split = "vocals" not in files or "instrumental" not in files
    if need_split and "song" in files and not args.no_separate:
        say("\nNo separate " + " / ".join(ROLE_TEXT[r] for r in ("vocals", "instrumental") if r not in files)
            + " - taking it from the full song.")
        try:
            split_vocals, split_backing = separate(files["song"], folder)
            files.setdefault("vocals", split_vocals)
            files.setdefault("instrumental", split_backing)
        except Exception as exc:
            say(f"  Separation failed ({type(exc).__name__}: {exc}).")
    if "vocals" not in files:
        say("\nNo vocals to work from. Give a link to the vocals, or to the full song (needs Demucs).")
        return 1

    # 2. Lyrics ---------------------------------------------------------------------------
    # Your own lyrics come first: --lyrics, then lyrics.txt in the cover folder (pasted with
    # --paste-lyrics or put there by hand), then the video's captions, then the lyrics
    # databases. What is found online is saved as lyrics_found.* - copy it to lyrics.txt to fix it.
    lyrics = args.lyrics
    if not lyrics and args.paste_lyrics:
        pasted = paste_lyrics(folder)
        if pasted is None:
            say("  The file is empty - looking for the lyrics elsewhere.")
    if not lyrics and own_lyrics(folder):
        lyrics = str(own_lyrics(folder))
        say(f"Lyrics: your {Path(lyrics).name} in the cover folder.")
    if not lyrics and captions:
        lyrics = str(captions)
        say(f"Lyrics: the song video's captions ({captions.name}).")
    plain = None
    if not lyrics and title and artist:
        try:
            text, timed = lrclib_lyrics(title, artist, song_seconds)
        except Exception:
            text, timed = None, False
        if text and timed:
            (folder / "lyrics_found.lrc").write_text(text, encoding="utf-8")
            lyrics = str(folder / "lyrics_found.lrc")
            say("Lyrics: found on lrclib.net with the time of every line (saved as lyrics_found.lrc).")
        plain = None if timed else text
    if not lyrics and title and artist:
        try:
            text = genius_lyrics(title, artist)
        except Exception:
            text = None
        if text:
            (folder / "lyrics_found.txt").write_text(text, encoding="utf-8")
            lyrics = str(folder / "lyrics_found.txt")
            say("Lyrics: found on Genius (saved as lyrics_found.txt).")
    if not lyrics and plain:
        (folder / "lyrics_found.txt").write_text(plain, encoding="utf-8")
        lyrics = str(folder / "lyrics_found.txt")
        say("Lyrics: found on lrclib.net (saved as lyrics_found.txt).")
    if not lyrics and interactive and ask("No lyrics found. Paste them yourself?  y/N: ", "n").lower().startswith("y"):
        pasted = paste_lyrics(folder)
        lyrics = str(pasted) if pasted else None
    if not lyrics:
        say("Lyrics: none found - using what Whisper hears. For better words paste them with --paste-lyrics, "
            "or save them as lyrics.txt in the cover folder and run again.")

    # 3. Notes ----------------------------------------------------------------------------
    import diffsingerGenbasedoffvocals as gen
    command = ["--audio", str(files["vocals"]), "--model", args.model, "--out", str(folder / f"{name}.ust")]
    if args.language:
        command += ["--language", args.language]
    if args.device:
        command += ["--device", args.device]
    if args.steps:
        command += ["--tunelab-steps", str(args.steps)]
    if args.voice_range:
        command += ["--voice-range", args.voice_range]
    elif interactive and gen.default_pitch_mode(HERE) in gen.VOICE_MODE:
        ask_voice_kind(gen)                  # only the per-voice mode needs to know the kind of voice
    if lyrics:
        command += ["--lyrics", lyrics]
    if "instrumental" in files:
        command += ["--backing", str(files["instrumental"])]
    if "song" in files:
        command += ["--song", str(files["song"])]
    say("\nMaking the notes (a few minutes the first time) ...\n")
    if gen.main(command) != 0:
        say("\nThe generator could not make the notes - see the messages above.")
        return 1
    run = dict(gen.LAST_RUN)
    backing_offset = run["backing_offset"] if "instrumental" in files else 0.0
    layers = add_layers(gen, args, folder, name, run)

    # 4. Editor ---------------------------------------------------------------------------
    import tunelab_project as tlq
    ustx, tlpx = folder / f"{name}.ustx", folder / f"{name}.tlpx"
    choices = [app for app, ok in (("openutau", ustx.exists() and find_openutau()),
                                   ("tunelab", tlpx.exists() and tlq.find_tunelab_exe())) if ok]
    app = args.app
    if app == "ask":
        app = choices[0] if choices else "openutau"
        if len(choices) > 1 and interactive:
            answer = ask("\nRender in  1 = OpenUTAU  or  2 = TuneLab Q ?  [1]: ", "1")
            app = "tunelab" if answer.strip() in ("2", "t", "tunelab") else "openutau"
    project = tlpx if app == "tunelab" else ustx

    state = {"name": name, "folder": str(folder), "app": app, "project": str(project),
             "analysed_vocal": str(Path(run["analysed_vocal"]).resolve()),
             "instrumental": str(files["instrumental"]) if "instrumental" in files else None,
             "song": str(files["song"]) if "song" in files else None,
             # seconds from the start of the instrumental to the start of the exported vocal / the analysed vocal
             "offset": -max(0.0, -backing_offset), "reference_offset": backing_offset,
             "opened_at": time.time(),
             "title": title, "artist": artist, "steps": args.steps, "voice_range": args.voice_range,
             "language": args.language, "vocals_given": "vocals" in given_files, "layers": layers}
    import cover_steps
    # The pitch each file was given: step 3 tells by it whether pitch was drawn by hand since.
    state["pitch"] = cover_steps.pitch_marks(folder, name)
    write_state(folder, state)

    say("\n" + "=" * 70)
    if args.no_wait:
        say(f"Project ready:\n    {project}\n"
            "Next steps (each also works with the cover's folder dropped on it):\n"
            "    step2_edit_tlpx.bat / step2_edit_ustx.bat / step2_edit_ust.bat   change the notes by hand\n"
            "    step3_apply_edits.bat      after editing the .ust or .ustx: copy the changes into the other files\n"
            "    step4_render.bat           open it in the editor, wait for Export, mix\n"
            f"    step5_mix.bat              mix what was exported (or: make_cover.bat --finish \"{folder}\")")
        return 0
    for line in open_project(app, project):
        say(line)
    say("=" * 70)

    # 5. Mix ------------------------------------------------------------------------------
    try:
        vocal = wait_for_export(folder, state["opened_at"], state)
    except KeyboardInterrupt:
        say(f"\nStopped waiting. Mix later with:  make_cover.bat --finish \"{folder}\"")
        return 0
    result = mix(state, vocal)
    say(f"\nDone! Your cover:\n    {result}")
    if os.name == "nt":
        try:
            subprocess.Popen(["explorer", "/select,", str(result)])
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
