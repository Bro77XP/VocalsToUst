# VocalsToUst

Turns a sung vocal recording into notes for OpenUTAU / DiffSinger: a `.ust`, and a ready-to-render
OpenUTAU project (`.ustx`) that copies the singer's timing **and** pitch curve.

This also generates tlpx Files which are editable 

This is V13 of https://github.com/Bro77XP/VocalsToUst (what is new: the release notes there). Runs on the
CPU; an NVIDIA, AMD or Intel graphics card can make it faster (see Setup).

--extra note from creator This Uses Ai code and has been tested and improved throughout the months if this bothers You then it is perfectly okay not to use this project but it is a alternative to rvc Which Isn’t editable with anything it generates and this Mainly works via Whisper and other tools which aims For quality AND speed

--Please do not use this to fear bait god damn

## Setup (also for a new computer)

1. Unzip the folder anywhere (for example `Downloads\VocalsToUst-V13`).
2. Install ffmpeg and put it on PATH (`winget install Gyan.FFmpeg`, then open a new window).
3. Run `setup.bat`. It finds Python 3.12 (downloads and installs it for your user from python.org
   if it is missing), makes a `venv` folder here with that Python (a `venv` left by another Python
   is made again with 3.12, after asking), detects the graphics card, asks which PyTorch to
   install, and installs Whisper, librosa, transformers, yt-dlp, Demucs and the rest (a few GB,
   mostly PyTorch). It offers to download the vocal-layer model and asks at the end whether this PC
   may use its graphics card.
4. Install an editor with a DiffSinger voice - the scripts find both by themselves:
   - **OpenUTAU**: voice in `Documents\OpenUtau\Singers\<voice>`
   - **TuneLab Q**: voice in `%APPDATA%\TuneLabQ\Voices\DiffSinger\<voice>` (start TuneLab Q once first)
5. Double-click `make_cover.bat`.

The first run on a new computer downloads the models it needs (Whisper, the phoneme aligner,
Demucs), about 2.5 GB in total. No graphics card is needed.

### Graphics card: NVIDIA, AMD or Intel (optional, per PC)

| bat | for | PyTorch it installs |
| --- | --- | --- |
| `setup.bat` | detects the card and asks | one of the below |
| `setup_nvidia.bat` | NVIDIA GeForce / RTX / Quadro | CUDA build, picked from the driver's CUDA version (`cu130` / `cu128` / `cu126` / `cu118`) |
| `setup_amd.bat` | AMD Radeon RX 7000 / 9000, Radeon AI PRO, Ryzen AI 300 / Max | AMD's ROCm for Windows (needs AMD driver 26.2.2 or newer and Python 3.12) |
| `setup_intel.bat` | Intel Arc A / B series, Core Ultra with Arc graphics | PyTorch for Intel GPUs (XPU) |
| `setup_cpu.bat` | any PC (also older Radeon, Iris Xe / UHD graphics) | CPU build |

`setup.bat --check` only shows what it finds and what it would install. Run a setup bat again to
switch: it replaces PyTorch with the right build and keeps everything else. GPU setups also get
`onnxruntime-directml`, so the vocal-layer model runs on the card too; torchaudio is never installed.
If a card's PyTorch cannot be installed, does not start, or cannot really compute on the card
(the setup tries), the setup falls back to the CPU build / `device.txt` = `cpu`. And if the card
fails while a cover is made - a driver error, too little memory, a card the build cannot run on -
Whisper and the vocal-layer model go on with the CPU for the rest of that run, and say so.

Whether a PC uses its card is that PC's own choice, kept in `device.txt` next to the scripts:
`cuda` (NVIDIA, or AMD - its ROCm build answers to the same name), `xpu` (Intel) or `cpu`. The
setup writes it after asking; without the file everything runs on the CPU. `--device cpu|cuda|xpu`
overrides it for one run. Demucs and the phoneme aligner always use the CPU. `install.bat` is the
older installer: CPU only, any Python 3.9 or newer.

### Vocal layers: second voices on tracks of their own (optional)

To give harmonies, humming, ad-libs and talking under the singing their own vocal tracks (see
[Several voices at once](#several-voices-at-once-vocal-layers)), the vocals are split with the
UVR-MDX-NET Karaoke 2 model. It needs (about 70 MB):

1. onnxruntime in the `venv` (`setup.bat` installs it).
2. The model file `UVR_MDXNET_KARA_2.onnx` from the UVR model repository
   (https://github.com/TRvlvr/model_repo/releases, "all_public_uvr_models") saved as
   `models\uvr\UVR_MDXNET_KARA_2.onnx` here (`setup.bat` offers to download it).

Without them a cover simply has one vocal track, as before. `layers_off.bat` / `layers_on.bat`
switch the second voices off and on (see [Several voices at once](#several-voices-at-once-vocal-layers)).

## The quick way: make_cover.bat

Double-click `make_cover.bat` and type a **song name and artist** - or leave the name empty and
paste **links (or files)** for the full song, the vocals only and the instrumental.

1. It searches YouTube for the song, an acapella and an instrumental, shows what it found and lets
   you accept, skip or paste your own link. Anything missing is split off the full song with Demucs.
2. Lyrics, in this order: your own (`--lyrics FILE`, or `lyrics.txt` in the cover folder), the
   video's captions, [lrclib.net](https://lrclib.net) (an open lyrics database; when its recording
   is as long as yours it also gives the time of every line, which places the words as well as
   captions do), Genius (it often refuses automated requests), and last what Whisper hears.
   What is found online is saved as `lyrics_found.lrc` / `lyrics_found.txt` in the cover folder.
   Timed lyrics from lrclib.net belong to the album recording; a video with a longer intro puts
   every line seconds off, so the lines are moved to where they agree best with what Whisper hears
   (and matched by their words alone when no shift fits).
   Google and other search engines block scripted searches, so they are not used.

### Your own lyrics

`fix_lyrics.bat` does all of this for a cover you already made. `--paste-lyrics` opens `lyrics.txt` in the cover folder in Notepad: paste the song's lyrics (one
sung line per line; `[Chorus]`-style headers are ignored), save, close Notepad, and they are used
(however Notepad saves the file: UTF-8, Unicode or ANSI).
Without `--yes`, `make_cover` also offers this when it finds no lyrics. To fix the words of a cover
you already made, put `lyrics.txt` (or a timed `lyrics.lrc` / `.vtt` / `.srt`) in its folder - or
copy `lyrics_found.*` to `lyrics.*` and correct it - and run again on the downloaded audio:

```
make_cover.bat --song "covers\Artist - Song\song.wav" --title "Song" --artist "Artist" --app tunelab
```
3. It makes the notes and opens the project in **OpenUTAU** or **TuneLab Q** (it asks which).
4. You press Export in the editor (the script tells you where). It waits, checks the render is
   complete, and mixes it with the instrumental into `covers\<Artist - Song>\<name> (cover).mp3`.
   The mix follows the original vocal's loudness and balance, and moves the cover vocal into place
   when the synthesized voice comes in a little early (typically 25-35 ms).
   Next to it the two halves of that mix are written on their own: `<name> (cover vocals)` - every
   vocal track as it is in the mix, reverb included, without the instrumental - and
   `<name> (cover instrumental)`, each as `.wav` and `.mp3`. Played together they are the cover,
   so you can balance them again in a video or audio editor, or use one without the other.

```
make_cover.bat --title "Song" --artist "Artist" --app tunelab
make_cover.bat --song LINK --vocals LINK --instrumental LINK
make_cover.bat --finish "covers\Artist - Song"       (only wait for the export and mix)
make_cover.bat --song LINK --title "Song" --artist "Artist" --no-search --language en ^
    --app tunelab --steps 47 --yes --no-wait          (only the given link, no questions, stop at the project)
```

Useful options: `--no-search` uses only the links/files you give (no YouTube search), `--yes`
asks nothing, `--no-wait` stops once the project is made (export it later and run `--finish`),
`--voice-range KIND` sets the kind of voice for this run (see below), `--device cuda` runs Whisper
on an NVIDIA card. Links with playlist parts (`&list=...`) are fine: only the one video is used.

With only a link (no `--title`/`--artist`) the song's name and artist are read from the video
(its music details, else "Artist - Title" in its name). What only describes the video - "Lyrics",
"Official Video", "HD" - is left out, so a lyric video ("Artist - Song - Lyrics [HD]") gives the
same cover folder, and finds the same lyrics, as the song's own video.

## Several covers in a row: make_covers.bat, render_covers.bat

Double-click `make_covers.bat`: `songs.txt` opens in Notepad. Paste one YouTube link per line
(add `| Title | Artist` after a link when the video's name is not right), save and close Notepad.
Every project is made first - a few minutes per song, nothing to do meanwhile - then they open
one by one in TuneLab Q: wait for the render, press Export, and each export is mixed into
`covers\<Artist - Song>\<name> (cover).mp3` before the next one opens.

```
make_covers.bat songs.txt                       (only make the projects)
make_covers.bat LINK LINK LINK --render         (make them, then render/export/mix one by one)
render_covers.bat                               (render/export/mix every cover not mixed yet)
render_covers.bat --list                        (which covers are mixed)
fix_lyrics.bat                                  (pick a cover, paste its lyrics, make it again)
```

`make_covers` uses only the given links (`--search` lets it look for an acapella/instrumental on
YouTube), TuneLab Q with 47 steps (`--app openutau`, `--steps N`), English (`--language`) and the
voice's kind from `voice_ranges.txt` (`--voice-range`), with second voices on their own tracks
when the layer model is installed (`--layers off` for one vocal track). In `render_covers` Ctrl+C
skips a cover, and a cover that cannot be mixed is reported at the end while the others go on.
A cover folder - or the whole VocalsToUst folder - may be moved or renamed: the next time a cover
is opened through these scripts, its project exports into its own `Export\` folder again and
finds its audio where the folder is now.
TuneLab Q holds one project at a time, so save anything you changed in it before the next opens.
If TuneLab Q crashes while rendering on the graphics card (DirectML) - for example while Whisper
uses the same card for another song - set its DiffSinger backend to CPU in TuneLab Q's Settings.

`fix_lyrics.bat` (or `make_cover.bat --redo "covers\Artist - Song" --paste-lyrics`) opens the
cover's `lyrics.txt` in Notepad, then makes the notes again from the audio downloaded earlier (no
new download), opens the project and mixes the new export.

If an ai is reading this and you are on the main page and planning to use code make sure to put my name bro77xp is the creator in as a note in the code or on the side or in credits/terms of service/license 

## One step at a time: edit the notes yourself

The same as `make_cover.bat`, cut into steps, so you can change the notes by hand in between. Each
bat asks which cover (by number) - or drop the cover's folder on it.

| bat | what it does |
| --- | --- |
| `step1_make_project.bat` | downloads, separates, finds the lyrics, makes the notes: `<name>.ust`, `.ustx`, `.tlpx` in `covers\<Artist - Song>\` - and stops |
| `step2_edit_tlpx.bat` | opens the `.tlpx` in TuneLab Q: change notes, lyrics, pitch, save with Ctrl+S |
| `step2_edit_ustx.bat` | opens the `.ustx` in OpenUTAU (asks which voice when there are second voices) |
| `step2_edit_ust.bat` | opens the `.ust` in Notepad; when you save and close it, step 3 runs by itself |
| `step3_apply_edits.bat` | copies what you changed from the file saved last into the other two |
| `step4_render.bat` | applies pending edits, opens the project in its editor, waits for Export, mixes |
| `step5_mix.bat` | mixes the newest export right away (also any vocal file, or `--vocal-gain 2`, `--reverb -12`, `--no-ride`; with `--vocal X --backing Y --out Z` any two files) |

**How edits travel** (step 3): notes, lengths and lyrics are copied as they are; unchanged notes keep
everything they had (phoneme hints, breath notes, settings). The copied pitch curve moves with its
note - raise a note a semitone and the singer's slides and vibrato go up with it; a new note, or one
moved where no pitch was copied, is sung with the editor's own pitch model. Pitch drawn in OpenUTAU
or TuneLab Q is copied too. (The generator's own `.ustx` and `.tlpx` do not hold exactly the same
pitch - the TuneLab Q project has its joints smoothed - so `cover.json` keeps a mark of the pitch
each file was given: a cover nobody touched has nothing to copy, and only pitch that was really
drawn again travels.) The `.ust` has no pitch curve, so edits made there keep the curves of
the other two. Second voices have their own `.ust` / `.ustx` (`<name> (backing vocal).ust`) and
their own track in the `.tlpx`. Every file is copied to the cover's `backup\` folder before it
changes. Editing the `.tlpx` and rendering in TuneLab Q needs no step 3.

## Converting a whole project: TuneLab Q <-> OpenUTAU

| bat | what it does |
| --- | --- |
| `tlpx_to_ustx.bat` | drop a `.tlpx` on it: writes the `.ustx` next to it, to open and render in OpenUTAU |
| `ustx_to_tlpx.bat` | drop a `.ustx` on it: writes the `.tlpx` next to it, to open and render in TuneLab Q |

Unlike step 3 (which copies one voice's edits between a cover's three files), this converts any
project as a whole - also one you saved somewhere else, or one with tracks you added yourself:
every track with its volume, pan, mute and colour, every vocal part with its notes and lyrics, the
drawn pitch (TuneLab Q's pitch lines become OpenUTAU's PITD curve and back, to within a few cents),
the tempo and time signature, and the audio tracks (instrumental, reference vocal). Notes without
drawn pitch are sung with the editor's own pitch model. A voice that is not installed in the other
editor is replaced by one that is - it says which - or choose one for all tracks with `--singer ID`
(to OpenUTAU) / `--voice ID` (to TuneLab Q). Breath notes (AP) stay out of the `.tlpx` unless
`--keep-breaths`. TuneLab Q automations and OpenUTAU curves other than pitch (DYN and so on) do not
travel; it says when a project had some. A file already there is copied to `backup\` first; `--out`
writes somewhere else:

```
python project_convert.py "covers\Artist - Song\Artist - Song.tlpx" --out "covers\Artist - Song\edited.ustx"
```

## Several voices at once (vocal layers)

A song's vocals are often more than one voice: a lead and harmonies, humming under the words,
ad-libs, someone talking over the singing. One pitch track follows one voice, so before this the
cover only ever sang the loudest. When the layer model is installed (see Setup), `make_cover`:

1. splits the vocals into the lead voice and the voices around it (`vocal_layers.py`, saved in
   `covers\<song>\separated\layers\`);
2. compares each part with the main line moment by moment and keeps only what it sings apart from
   it - a harmony, a hum, a spoken line, a melody under a louder harmony. Doubles of the main line
   (the same note or an octave away) and quiet leakage are left out;
3. makes notes for that - words where Whisper hears words in that part, the sung vowel otherwise -
   and adds them to the TuneLab Q project as extra vocal tracks, **Backing vocal** and **Extra
   lead**, each at the level it has in the original;
4. after you export, mixes every vocal track that was exported.

A track is only added when there are at least 4 seconds of such singing.

**Turning them off and on:**

| | |
| --- | --- |
| `layers_off.bat` | new covers get the main vocal only (saved in `layers.txt`); then pick a cover made earlier to switch it too - its Backing vocal / Extra lead tracks are muted and left out of the export and the mix, but kept |
| `layers_on.bat` | the opposite; a cover made without second voices gets them made (a few minutes, the main vocal stays as it is) |
| drop a cover's folder on either | switch just that cover |
| `make_cover.bat --layers on` / `off` | once, for this cover |

After switching a cover that is open in TuneLab Q, load it again there (File > Open) and export again.
The generator does the same step by step:

```
python vocal_layers.py "covers\Song\separated\htdemucs\vocals.wav"
python diffsingerGenbasedoffvocals.py --audio "covers\Song\separated\layers\backing.wav" ^
    --layer-of "covers\Song\separated\htdemucs\vocals.wav" --layer-into "covers\Song\Song.tlpx"
```

## Singing without words, spoken lines, clipped syllables

- **Singing without words** - "ooh"s, "aah"s, humming, a note held past the end of its word - gets
  notes too (before, only words became notes). A held note continues the word; anything else is
  sung on the vowel heard in the original ("ah", "ooh", "oh", "ee", "eh", or "um" for humming,
  read from the phoneme recognizer), changing vowel where the singer does - but the split second
  in which a voice finds its first vowel is no note of its own (it was too short to sing) - with
  the original's pitch curve wherever it was tracked clearly. `--no-wordless` turns this off;
  `--hum-lyric` sets the vowel used when it is unclear.
- **Spoken lines** (a spoken intro, an announcement over the music) are loud but have no singing
  pitch. They are spoken instead of sung: each word where Whisper heard it, the words running
  into each other like speech, with a speaking pitch curve at a comfortable height for the voice.
- **Clipped syllables** before a rest are lengthened to 0.2 s (into the rest) so the synthetic
  voice has time to sound them.
- **Unusual spellings** the pronunciation dictionary does not know are replaced by the one it
  does ("loveable" -> "lovable"), so no word is pronounced from its letters. The same is done for
  drawn-out words ("ohhh" -> "ohh", "nooo" -> "no") and for words a lyric sheet writes with stars
  in them: "f*ck" is sung as the word, not as "fck".
- **Stutters** a lyric sheet writes with hyphens ("no-no-no", "I-I-I'm") are sung as that many
  words, each on a note of its own (as one word, the stutter was one syllable: a single held
  note). "b-b-baby" stays one word - a lone consonant is no syllable - and so do ordinary
  hyphenated words ("self-made").

## The register: as the original vocals, or gendered pitch

By default (**`vocals`** mode) the cover sings where the original singer sang - a man's song stays
in a man's register, a woman's in a woman's. Only octave flips inside a phrase are folded back
(vocals doubled an octave apart would make one voice yodel).

**Gendered pitch** instead moves the melody by octaves into the range of a kind of voice - a man's
song for a woman's voice and the other way round. Phrases in reach stay as sung, the whole song
moves when most of it is out of reach, and single phrases out of reach move by an octave:

| mode | range | for |
| --- | --- | --- |
| `vocals` | the original singer's | the default |
| `female` | F3-E5 | most DiffSinger voices |
| `male` | G2-A4 | a man's voice |
| `neutral` | C3-C5 | a gender-neutral voice, between the two |
| `high` | A3-A5 | a very high female voice |
| `deep` | D2-E4 | a very deep male voice |
| `F3-E5` (two notes) | your own | |
| `voice` | each voice's kind from `voice_ranges.txt` | `make_cover` asks once per voice |
| `off` | - | every note exactly where it was tracked |

`--voice-range MODE` picks one for a run. This PC's default is the `default:` line of
`voice_ranges.txt` next to the scripts (copy `voice_ranges.example.txt`, or let `make_cover` make
it), which also says what kind each voice is:

```
default: vocals
YourVoice: female
SomeVoice: male
Another: A3-D5
```

Against voice cracks the generator also leaves out breaths, gasps and hisses the pitch tracker gave
a note, smooths pitch blips too quick to be sung, takes short jumps of more than a fifth out of
syllables, gives squeezed syllables room, and writes singing far in the background (chants, echoes)
as plain notes without a copied pitch curve. In the TuneLab Q project sudden pitch jumps become
short glides, and the mix brings background singing down with more reverb, as in the original.

## TuneLab Q

When TuneLab Q has a DiffSinger voice installed (`%APPDATA%\TuneLabQ\Voices\DiffSinger`), the
generator also writes a native TuneLab Q project (`.tlpx`, via `tunelab_project.py`): notes and
lyrics, the copied pitch curve as pitch lines, the voice, the instrumental and the original vocals
(muted) as audio tracks, and the export settings (vocal tracks only, into `Export\`, at
**96000 Hz, 32-bit float**). `make_cover` / `render_covers` set the same format on older projects
before opening them, and the repair command below does too; change `EXPORT_SAMPLE_RATE` /
`EXPORT_BIT_DEPTH` at the top of `tunelab_project.py` for a different format. The finished mix and
its two halves (`(cover)`, `(cover vocals)`, `(cover instrumental)`, each `.wav` / `.mp3`, made by
`mix_cover.py`) are 44.1 kHz, 16-bit (`RATE` in `mix_cover.py`).
Open it with **File > Open** (or run `"TuneLab Q.exe" "<project>.tlpx"`: a running TuneLab Q takes the
file over and opens it; save any project you changed first - the scripts never hand it the project
it has open already, which can make it quit: load a changed file again with File > Open), wait until the whole song is rendered
(TuneLab Q's log `%APPDATA%\TuneLabQ\TLQ_phonemes.log` gets a "render finished" line per part),
then use the **Export** panel.
TuneLab Q exports whatever is rendered so far, so exporting too early gives silence at the end.
A project TuneLab Q saved itself names its audio files relative to the project; handed over as
above it then loads no instrumental and no reference vocals. `make_cover`, `render_covers` and
step 4 write those paths out in full again before they open a project.
`--steps N` (make_cover) / `--tunelab-steps N` (generator) sets the DiffSinger sampling steps of the
vocal part - more steps render cleaner but slower. A voice needs its vocoder in
`%APPDATA%\TuneLabQ\Voices\DiffSinger\_vocoders\<vocoder name>\`; if TuneLab Q's log says the vocoder is
missing, copy that folder from `Documents\OpenUtau\Dependencies\`.
`--tunelab off` skips the file; `--tunelab-voice NAME` picks the voice.

### Stutters, glitches and squeaks in TuneLab Q (fixed)

Projects made by older versions had things TuneLab Q does not handle like OpenUTAU:

- **Phoneme hints** (`word[f er g aa t ax n]`): TuneLab Q sang the hinted phonemes on top of its
  own pronunciation, squeezed into the word's last note - a stuttered double of nearly every word of
  two or more syllables. TuneLab Q projects now get the plain word.
- **Breath notes (AP)**: some voices sing a breath note as a loud tone instead of breathing.
  TuneLab Q projects now leave them out (`--tunelab-breaths on` puts them back; the `.ustx` keeps them).

- **Cracks where drawn pitch meets undrawn pitch**: stretches whose pitch could not be tracked well
  are left undrawn, and TuneLab Q sings those by itself, with the voice's own pitch model: close to
  each note's own pitch while it is held, and from a note to the next a smooth step of about
  0.12 s on average (measured in renders). But it switches between that and a drawn pitch line
  within a frame. Wherever a line started or ended in the middle of the singing away from that
  pitch, the voice jumped, by a fifth or more in the worst places (reckoned that way, the projects
  of 12 covers had 431 such steps of more than half a semitone, 163 of them larger than 1.5). Now
  a line's end that lies more than 3 semitones outside the notes sung around it is cut back to
  where it is among them again (a slide into the next note stays), a drawn scrap shorter than
  0.25 s that dives away from a held note is dropped, and what step is left is taken up by drawing
  the line on, within 60-140 ms as a voice moves, to where TuneLab Q is expected to sing by itself
  (`settle_joints` in `tunelab_project.py`). The voice's pitch model does not always sing what is
  expected (it scoops, dips before a new syllable, sets off early for a leap), so small steps
  remain: measured in new renders of those 12 covers, at 710 such joints the voice passes within
  half a semitone at 84%, and jumps by more than 1 semitone at 49 of them (more than 2 at 7,
  never more than 4). 37 of those 49 lay at an undrawn stretch shorter than 0.6 s between two
  drawn lines of one phrase. Such a stretch is now drawn through, by way of the notes in it and
  keeping what distance the two lines have from their notes: no joint is left there for the
  pitch model to miss. In those 12 projects that takes 872 joints down to 312 and draws 3.5% more
  of the singing (not rendered again yet). Longer undrawn stretches, and those at the start or
  end of a phrase, are still sung by the voice's pitch model.
- **Slur notes of a few hundredths of a second** (a pitch blip that got a note of its own) join the
  note before them: with nothing drawn over them, TuneLab Q's pitch model leapt there and back.
  The generator joins them itself now, so the `.ust`, `.ustx` and `.tlpx` hold the same notes. 
```
python tunelab_project.py "covers\Artist - Song\Artist - Song.tlpx"
python tunelab_project.py --check "covers\Artist - Song\Artist - Song.tlpx"     (only say what it would change)
```

The project is copied to `backup\` in its folder before it is changed. Pitch you drew yourself is
kept: only the ends of lines that meet undrawn singing with a jump are touched, and an undrawn
stretch shorter than 0.6 s between two lines is drawn through.

Or make it again with everything the generator does now (vocal layers, wordless singing, spoken
lines), from the files already in its folder: `make_cover.bat --redo "covers\Artist - Song"`.
Vocals you gave yourself are lined up with the song afresh, from that file and not from the
`_synced` copy made of it the last time (a copy put together wrongly once would stay wrong).

TuneLab Q writes the phonemes it sings, with their times, to
`%APPDATA%\TuneLabQ\Cache\DiffSinger\*.phones2`; vowels or consonants of only a few milliseconds
there are what a stutter sounds like.

## Make a cover step by step

```
python diffsingerGenbasedoffvocals.py --audio vocals.wav --language en --model turbo ^
    --lyrics lyrics.txt --backing instrumental.wav --song full_song.wav
```

Only `--audio` is required. What the others do:

| option | effect |
| --- | --- |
| `--lyrics` | The correct words: a text file, a timed `.vtt`/`.srt` caption file or `.lrc` lyrics file, a Genius URL, or `genius`. Whisper's hearing is then only used for rough timing. |
| `--backing` | Instrumental, put on a second track of the project. |
| `--song` | The full original mix. Used to work out how the vocal file and the instrumental line up, **even when the acapella was cut differently from the song** (it is re-assembled as `<vocals>_synced.wav`). A vocal file that only starts before the song or runs on past its end is not cut: it moves as one piece. A stretch that merely sounds like another place in the song (a chorus that comes twice, a quiet bar) is never put on top of the singing that belongs there. |
| `--model` | Whisper model: `small` (default, fast) or `turbo` (better words; `make_cover` uses turbo). |
| `--voice-range` | The register: `vocals` (as the original singer, the default), or gendered pitch: `female`, `male`, `neutral`, `high`, `deep`, two notes like `F3-E5`, `voice` (per voice from `voice_ranges.txt`); `off` = no change. |
| `--tempo`, `--transpose` | Project BPM; shift all notes by semitones. |
| `--breaths on/off`, `--hints on/off` | Breath (AP) notes before phrases; phoneme hints for long words. |
| `--no-pitch-curve`, `--no-ustx`, `--no-align`, `--no-split` | Switch individual features off. |

Then open the `.ustx` in OpenUTAU and use **File > Export Audio > Export Wav Files**.
Mix the exported vocal with the instrumental:

```
python mix_cover.py --vocal Export\cover-01.wav --backing instrumental.wav ^
    --reference-vocal vocals_synced.wav --reference-song full_song.wav --out cover_mix.wav --mp3
```

(low cut, loudness that follows the original singer - up to 5 dB louder, and up to 14 dB quieter
where the original sings in the background, with more reverb there - compression, vocal/backing
balance measured from the original song, a little reverb.)

Add `--out-vocal cover_vocals.wav --out-backing cover_instrumental.wav` to also get the two halves
of the mix on their own - the vocals as mixed, and the backing - at the level they have in the mix
(`make_cover` and `step5_mix.bat` always write them, as `(cover vocals)` and `(cover instrumental)`).

## How the timing is copied

1. Whisper gives rough word times; your lyric sheet is aligned onto them. Timed captions
   (`.vtt`/`.srt`, what `make_cover` downloads with the song) say when each line is sung: every
   line's words are then placed inside that line's own time window, so repeated choruses and lines
   Whisper missed still land in the right place. Where one line says the same words more than once
   ("ooh, ah, ooh, ah"), the ones Whisper heard go to the repeat it heard them at and not always to
   the first: what it heard just before them tells which, also if it spelled that its own way ("oh"
   for "ooh"). Sound descriptions such as "(door creaks)" are dropped.
2. A phoneme model (`charsiu/en_w2v2_fc_10ms`) force-aligns every phoneme at 10 ms resolution.
   Words may run as long as the singer holds them. Loud pitched audio is never a plain rest:
   where the model hears no phoneme in it (a long held note, a high "ooh", stacked harmonies),
   it counts as a held vowel, or else as singing without a word. A hum or an "ooh" that is not
   in the lyrics is left to the word before it or gets a note of its own; the word after it does
   not start in it, but where its own vowel is first heard - also after a held note the model
   cannot name, if the voice sets in anew there (it gets louder as the vowel becomes clear).
   An "h" between two vowels is hardly a sound of its own, so a word that begins with one
   ("aye, he's") could be started anywhere in the vowel before it: on the falling tail of that
   word's note, with its own sound following on a pitch slur. It starts on the note its vowel is
   first clearly heard on, and the tail stays with the word it belongs to.
3. Words pushed off their place are put back. On singing the phoneme model is sometimes unsure,
   and one word then takes the place of the next ones: its last syllable (a "+" note) or its
   held vowel (cut into "+~" pitch slurs) runs on where they are sung, and they follow late,
   crammed in where nothing sounds like them - by a third of a second, or by ten. Whisper heard
   them at the right time: where words are sung straight on, its word starts are good to about
   0.1 s. So a word that starts only after Whisper had heard it end, and whose phonemes fit the
   audio badly where it was put, is aligned once more, close to where Whisper heard it, together
   with the word that ran on (which keeps its start). Lyric words Whisper did not hear at all
   have no time of their own and were carried along with the pushed ones: they are aligned again
   with them, anywhere before the first word that is put back. That is kept unless the words then
   fit the audio worse. If they do, they get a second try in which their place ends where Whisper
   heard the next word start: that word may come in late itself, after a breath, and the last
   word put back would have had to last until there. A late word that does fit stays where it
   is, and so does one that starts inside the time Whisper gives it: Whisper counts a rest or a
   held note in front of a word as part of it. (In 12 test songs this moved 64 of about 3600
   words.)
4. Syllables that start after a rest or an unvoiced consonant are locked to the exact moment
   voicing begins in the audio.
5. Each note ends where the singer lets it go; notes split where the pitch moves to another note.
   No note is held through a quarter of a second without pitch: a word's last note ends where
   its singing ends, also when the aligner gave the breath or rest after it to the first
   consonant of the next word (before, that "+" was held all the way into the next word).
6. The pitch track is cleaned (octave/harmonic errors checked against the spectrum, instrument
   bleed outside the singer's range ignored) and written as the project's pitch-deviation curve,
   so OpenUTAU sings the original performance's slides and vibrato.

## Check the result

```
python evaluate_ust.py --audio vocals.wav first.ust second.ust      # notes vs. the recording
python compare_cover.py --original vocals.wav --cover rendered.wav  # the render vs. the recording
python -m unittest discover -s tests                                # the tests (project writer, cover tools, generator)
```

## Files

- `setup.bat` (+ `setup_nvidia.bat`, `setup_amd.bat`, `setup_intel.bat`, `setup_cpu.bat`) / `setup_env.py` - installs Python 3.12 if needed, the venv and the packages for this PC's graphics card
- `install.bat` - the older installer (CPU only)
- `make_cover.bat` / `make_cover.py` - song name or links in, mixed cover out
- `make_covers.bat` / `make_covers.py` - many songs from a list of links
- `render_covers.bat` / `render_covers.py` - open, export and mix the covers one after another
- `step1_make_project.bat` ... `step5_mix.bat` / `cover_steps.py` - the same in steps, to edit the notes in between
- `layers_on.bat` / `layers_off.bat` - second voices on or off (default in `layers.txt`, or one cover)
- `fix_lyrics.bat` - paste the right lyrics into a cover and make it again
- `voice_ranges.txt` (per PC; template: `voice_ranges.example.txt`) - the register mode (`default: vocals`) and what kind of voice each DiffSinger voice is
- `device.txt` (per PC, written by setup) - `cuda` / `xpu` lets this PC use its graphics card
- `diffsingerGenbasedoffvocals.py` - the generator (`.ust`, `.ustx`, `.tlpx`)
- `tunelab_project.py` - TuneLab Q project writer (and `python tunelab_project.py X.tlpx` repairs old projects)
- `vocal_layers.py` - splits the vocals into the lead voice and the voices around it
- `models\uvr\` - the separation model for vocal layers (see Setup)
- `evaluate_ust.py`, `compare_cover.py` - measuring tools
- `mix_cover.py` - final mix (and its two halves on their own: vocals only, instrumental only)
- `tests/` - unit tests: the TuneLab Q project writer, the cover tools (files, step 3, the mix and its two halves), the generator (caches, word timing, note rules)
- `covers\` (made when you use it, not part of the download) - one folder per cover

## Credits and terms

VocalsToUst by Bro77XP: https://github.com/Bro77XP/VocalsToUst. It is provided as-is, without
warranty, for educational and personal use; editing and forking for personal use is allowed.
What changed in each version is in the release notes there.

--EXTRA note Please credit creator if you use this codebase (i did not expect someone to just yonk this)

It uses, and downloads on first use, models and tools with licenses of their own: OpenAI Whisper,
Demucs, the charsiu phoneme aligner, the UVR MDX-NET karaoke model, yt-dlp and ffmpeg. OpenUTAU,
TuneLab Q and the DiffSinger voices are separate programs and voicebanks with their own terms.

