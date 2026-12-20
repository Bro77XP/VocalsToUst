"""Write TuneLab Q projects (.tlpx) from the notes made by diffsingerGenbasedoffvocals.py.

A .tlpx is one CBOR document: tempos, time signatures and tracks; a track holds
"midi" parts (notes, pitch lines, a voice) and "audio" parts (a file path).
Positions are ticks (480 per quarter note); pitch lines are flat
[tick, pitch, tick, pitch, ...] lists with the pitch in MIDI semitones.
"""
import os
import re
import shutil
import struct
import time
from pathlib import Path

import numpy as np

TICKS_PER_QUARTER = 480
BREATH_LYRICS = ("AP", "br", "breath")
EXPORT_SAMPLE_RATE = 96000    # what TuneLab Q exports the vocal tracks at
EXPORT_BIT_DEPTH = 32         # (32 = floating point: no clipping, the full render as it is)
TINY_GAP = 30                 # ticks: TuneLab Q 1.4 asks about gaps between notes shorter than this


def set_export_format(path, sample_rate=EXPORT_SAMPLE_RATE, bit_depth=EXPORT_BIT_DEPTH):
    """Set a project's export sample rate and bit depth. Returns True if it changed.

    The file keeps its modification time: the export format changes nothing that is sung, and
    render_covers decides by that time whether a cover's mix is older than its project.
    """
    project = read_tlpx(path)
    config = project.setdefault("exportConfig", {})
    if config.get("sampleRate") == sample_rate and config.get("bitDepth") == bit_depth:
        return False
    config["sampleRate"], config["bitDepth"] = sample_rate, bit_depth
    before = os.stat(path)
    write_project(path, project)
    os.utime(path, (before.st_atime, before.st_mtime))
    return True


def _same_path(a, b):
    return os.path.normcase(os.path.normpath(str(a))) == os.path.normcase(os.path.normpath(str(b)))


def _audio_file(text, project_path, old_folder=None):
    """Where the audio file a part names is now, as a full path - or None to leave the name alone."""
    if os.path.isabs(text) or re.match(r"[A-Za-z]:", text):
        if old_folder is None:
            return None
        try:
            inside = Path(text).relative_to(old_folder)
        except ValueError:
            return None                                # a file kept somewhere else
        found = project_path.parent / inside
        return str(found) if found.exists() else None
    # TuneLab Q saves the path relative, counted from the project FILE ("..\separated\x.wav").
    for base in (project_path, project_path.parent):
        found = Path(os.path.normpath(os.path.join(str(base), text.replace("\\", os.sep))))
        if found.is_file():
            return str(found)
    return None


def follow_folder(path):
    """Point a project at the folder it is in now. Returns True if it changed.

    A project names the folder its export goes to and the audio files on its reference tracks
    with their full paths. After the cover folder - or a folder above it - was moved or
    renamed, TuneLab Q would export to the old place, where make_cover does not look, and
    find no instrumental. The export goes to Export next to the project again, and audio
    files that lay inside the old folder are taken from this one where they are there. An
    export folder of another name is one the user chose: that one is left alone.

    TuneLab Q itself saves the audio files' paths relative to the project. Handed such a
    project when it starts or through its running window, it has nothing to count them from
    ("base directory is empty") and loads no instrumental and no reference: they are written
    out in full again here. The file keeps its modification time (see set_export_format).

    Full paths name this PC's folders - the user's name among them - so a project holds them
    only while TuneLab Q works on it: forget_folder takes them out again, and a project is
    written without them (write_tlpx). An export folder that is not set is set here.
    """
    path = Path(path).resolve()
    project = read_tlpx(path)
    changed, old_folder = False, None
    config = project.get("exportConfig")
    if isinstance(config, dict):
        old, wanted = str(config.get("exportPath") or "").strip(), path.parent / "Export"
        if not old:
            config["exportPath"], changed = str(wanted), True
        elif Path(old).name.lower() == "export" and not _same_path(old, wanted):
            config["exportPath"], old_folder, changed = str(wanted), Path(old).parent, True
    for track in project.get("tracks") or []:
        for part in track.get("parts") or []:
            if part.get("type") != "audio" or not part.get("path"):
                continue
            found = _audio_file(str(part["path"]), path, old_folder)
            if found and found != part["path"]:
                part["path"], changed = found, True
    if not changed:
        return False
    before = os.stat(path)
    write_project(path, project)
    os.utime(path, (before.st_atime, before.st_mtime))
    return True


def _is_full_path(text):
    return os.path.isabs(text) or re.match(r"[A-Za-z]:", text) is not None


def _inside(file, folder):
    file, folder = (os.path.normcase(os.path.abspath(str(p))) for p in (file, folder))
    return file.startswith(folder.rstrip("\\/") + os.sep)


def _project_relative(file, project_path):
    """An audio file's path as TuneLab Q itself saves it: relative, counted from the project FILE
    ("..\\separated\\x.wav"). None when no way leads there without a full path (another drive)."""
    try:
        return os.path.relpath(str(file), str(project_path))
    except ValueError:
        return None


def _forget(project, project_path, share=False):
    """Take this PC's folders out of a project's data. Returns what was taken out, as text."""
    project_path = Path(project_path).resolve()
    taken = []
    config = project.get("exportConfig")
    if isinstance(config, dict) and str(config.get("exportPath") or "").strip():
        config["exportPath"] = ""                  # also one the user chose in TuneLab Q: it names their folders
        taken.append("the export folder")
    audio = 0
    for track in project.get("tracks") or []:
        for part in track.get("parts") or []:
            if part.get("type") != "audio" or not part.get("path"):
                continue
            text = str(part["path"])
            full = text if _is_full_path(text) else os.path.normpath(
                os.path.join(str(project_path), text.replace("\\", os.sep)))
            if share and not _inside(full, project_path.parent):
                new = re.split(r"[\\/]", text)[-1]       # a file kept somewhere else: its name says enough
            elif _is_full_path(text):
                new = _project_relative(text, project_path)
            else:
                continue
            if new and new != text:
                part["path"] = new
                audio += 1
    if audio:
        taken.append(f"the folder of {audio} audio file{'s' if audio > 1 else ''}")
    return taken


def forget_folder(path):
    """Take this PC's folders out of a project again. Returns True if it changed.

    The opposite of follow_folder. To render, TuneLab Q needs the export folder and the audio
    files with their full paths, and those name the folders of this PC, the user's name among
    them. Left in the project they travel with it: to another PC, where the export panel
    shows them, and to whoever is given the .tlpx. So a project holds them only while it is
    worked on. The export folder is emptied - also one the user chose in TuneLab Q, which
    stores it in full with every save; follow_folder sets it to Export next to the project
    again - and audio files are named from the project, as TuneLab Q itself saves them. The
    file keeps its modification time (see set_export_format).
    """
    path = Path(path).resolve()
    project = read_tlpx(path)
    if not _forget(project, path):
        return False
    before = os.stat(path)
    write_project(path, project)
    os.utime(path, (before.st_atime, before.st_mtime))
    return True


def share_copy(path, out=None):
    """Write a copy of a project that names no folder of this PC. Returns (the copy, what was taken out).

    For a project to give away - also one TuneLab Q saved itself, which always holds its
    export folder in full. In the copy the export folder is empty (TuneLab Q then offers the
    desktop of whoever opens it), and an audio file kept outside the project's folder - the
    way there names the folders around it - is left with its name only. The project itself
    is not changed.
    """
    path = Path(path).resolve()
    project = read_tlpx(path)
    taken = _forget(project, path, share=True)
    out = Path(out) if out else path.with_name(f"{path.stem} (to share){path.suffix}")
    write_project(out, project)
    return out, taken


# ---------------------------------------------------------------------------
# CBOR (the small subset a project needs)
# ---------------------------------------------------------------------------

def _head(major, value):
    if value < 24:
        return bytes([major << 5 | value])
    for info, fmt, limit in ((24, ">B", 1 << 8), (25, ">H", 1 << 16), (26, ">I", 1 << 32), (27, ">Q", 1 << 64)):
        if value < limit:
            return bytes([major << 5 | info]) + struct.pack(fmt, value)
    raise ValueError("integer too large for CBOR")


def cbor(value):
    """Encode dicts, lists, strings, byte strings, bools, ints and floats (always 64-bit) as CBOR."""
    if value is None:
        return b"\xf6"
    if value is True:
        return b"\xf5"
    if value is False:
        return b"\xf4"
    if isinstance(value, (int, np.integer)):
        value = int(value)
        return _head(0, value) if value >= 0 else _head(1, -1 - value)
    if isinstance(value, (float, np.floating)):
        return b"\xfb" + struct.pack(">d", float(value))
    if isinstance(value, str):
        raw = value.encode("utf-8")
        return _head(3, len(raw)) + raw
    if isinstance(value, (bytes, bytearray)):
        return _head(2, len(value)) + bytes(value)
    if isinstance(value, (list, tuple)):
        return _head(4, len(value)) + b"".join(cbor(v) for v in value)
    if isinstance(value, dict):
        return _head(5, len(value)) + b"".join(cbor(str(k)) + cbor(v) for k, v in value.items())
    raise TypeError(f"cannot encode {type(value).__name__}")


def uncbor(data, pos=0):
    """Decode what cbor() writes (and TuneLab Q's own projects). Returns (value, next position)."""
    head = data[pos]
    major, info = head >> 5, head & 31
    pos += 1
    if major == 7:
        simple = {20: False, 21: True, 22: None, 23: None}
        if info in simple:
            return simple[info], pos
        size, fmt = {25: (2, ">e"), 26: (4, ">f"), 27: (8, ">d")}[info]
        return struct.unpack(fmt, data[pos:pos + size])[0], pos + size
    if major == 6:                                       # a tag: keep only the tagged value
        if info >= 24:
            pos += {24: 1, 25: 2, 26: 4, 27: 8}[info]
        return uncbor(data, pos)
    if info == 31:                                       # indefinite length (TuneLab Q's own saves)
        items = []
        while data[pos] != 0xFF:
            item, pos = uncbor(data, pos)
            items.append(item)
        pos += 1
        if major == 2:
            return b"".join(items), pos
        if major == 3:
            return "".join(items), pos
        if major == 4:
            return items, pos
        return dict(zip(items[::2], items[1::2])), pos
    if info >= 24:
        size = {24: 1, 25: 2, 26: 4, 27: 8}[info]
        value, pos = int.from_bytes(data[pos:pos + size], "big"), pos + size
    else:
        value = info
    if major == 0:
        return value, pos
    if major == 1:
        return -1 - value, pos
    if major in (2, 3):
        raw = data[pos:pos + value]
        return (raw.decode("utf-8") if major == 3 else bytes(raw)), pos + value
    if major == 4:
        items = []
        for _ in range(value):
            item, pos = uncbor(data, pos)
            items.append(item)
        return items, pos
    if major == 5:
        mapping = {}
        for _ in range(value):
            key, pos = uncbor(data, pos)
            mapping[key], pos = uncbor(data, pos)
        return mapping, pos
    raise ValueError(f"unsupported CBOR item {head:#x}")


def read_tlpx(path):
    """A .tlpx project as Python data. ValueError if the file is not a TuneLab Q project."""
    data = Path(path).read_bytes()
    try:
        project = uncbor(data)[0]
    except (IndexError, KeyError, struct.error, RecursionError, ValueError) as exc:
        raise ValueError(f"{Path(path).name} is not a TuneLab Q project ({type(exc).__name__})") from exc
    if not isinstance(project, dict):
        raise ValueError(f"{Path(path).name} is not a TuneLab Q project")
    return project


def write_project(path, project):
    """Write a project so that the file is never left half written.

    It is written next to the project first and then put in its place in one step: a full
    disk or a crash on the way leaves the old project as it was.
    """
    path = Path(path)
    data = cbor(project)
    temp = path.with_name(path.name + ".writing")
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    except OSError:
        try:
            temp.unlink()
        except OSError:
            pass
        path.write_bytes(data)          # a folder that allows no second file, a file another program holds


def project_tempo(project):
    """A project's (first) tempo in beats per minute."""
    tempos = project.get("tempos") or [{}]
    return float(tempos[0].get("bpm") or 120.0)


def backup_project(path):
    """Copy a project into backup/ next to it before it is changed. Returns the copy's path."""
    path = Path(path)
    folder = path.parent / "backup"
    folder.mkdir(exist_ok=True)
    copy = folder / f"{path.stem} {time.strftime('%Y-%m-%d %H%M%S')}{path.suffix}"
    shutil.copy2(path, copy)
    return copy


def repair_project(path, keep_breaths=False, dry_run=False):
    """Fix a project made by an older version. Returns what was changed, as a dict of counts.

    hints:   OpenUTAU phoneme hints ("word[ph ph]") taken out - TuneLab Q sang a hinted word twice;
    breaths: breath notes (AP) taken out - some voices render one as a loud sung tone;
    slurs:   slur notes too short to be sung joined to the note before them;
    gaps:    gaps between notes too short to be rests closed - TuneLab Q asks about them on opening;
    joints:  places where a drawn pitch line met undrawn singing with a jump (see settle_joints).

    The project is copied to backup/ next to it before it is written. dry_run only counts.
    """
    project = read_tlpx(path)
    ticks_per_second = TICKS_PER_QUARTER * project_tempo(project) / 60.0
    done = {"hints": 0, "breaths": 0, "slurs": 0, "gaps": 0, "joints": 0}
    for track in project.get("tracks", []):
        for part in track.get("parts", []):
            if part.get("type") != "midi":
                continue
            kept = []
            for note in part.get("notes", []):
                if not keep_breaths and note.get("lyric") in BREATH_LYRICS:
                    done["breaths"] += 1
                    continue
                bare = clean_lyric(note.get("lyric", ""))
                if bare != note.get("lyric", ""):
                    note["lyric"] = bare
                    done["hints"] += 1
                kept.append(note)
            done["gaps"] += close_tiny_gaps(kept)
            done["slurs"] += join_short_slurs(kept, ticks_per_second)
            part["notes"] = kept
            if part.get("pitch"):
                part["pitch"], joints = settle_joints(part["pitch"], kept, ticks_per_second)
                done["joints"] += joints
    if any(done.values()) and not dry_run:
        backup_project(path)
        write_project(path, project)
    return done


# ---------------------------------------------------------------------------
# TuneLab Q installation
# ---------------------------------------------------------------------------

def tunelab_data_dir():
    """TuneLab Q's data folder (voices, vocoders, settings), or None if it never ran here."""
    base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "TuneLabQ"
    pointer = base / "datapath.txt"
    if pointer.exists():
        try:
            moved = Path(pointer.read_text(encoding="utf-8").strip())
            if moved.is_dir():
                return moved
        except OSError:
            pass
    return base if base.is_dir() else None


def find_tunelab_voices():
    """Ids of the DiffSinger voices installed in TuneLab Q."""
    data = tunelab_data_dir()
    root = data / "Voices" / "DiffSinger" if data else None
    if not root or not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "dsconfig.yaml").exists())


def find_tunelab_exe():
    """Path of 'TuneLab Q.exe' if it can be found (TUNELAB_Q_EXE overrides)."""
    if os.environ.get("TUNELAB_Q_EXE") and Path(os.environ["TUNELAB_Q_EXE"]).exists():
        return Path(os.environ["TUNELAB_Q_EXE"])
    home = Path.home()
    roots = [home / "Downloads", home / "Desktop", home / "Documents", home / "OneDrive" / "Desktop",
             Path(os.environ.get("ProgramFiles", "C:/Program Files")), Path(os.environ.get("LOCALAPPDATA", home))]
    for root in roots:
        if not root.is_dir():
            continue
        for pattern in ("TuneLab Q.exe", "*/TuneLab Q.exe", "*/*/TuneLab Q.exe"):
            for hit in root.glob(pattern):
                return hit
    return None


# ---------------------------------------------------------------------------
# Pitch
# ---------------------------------------------------------------------------

def _simplify(xs, ys, tolerance):
    """Ramer-Douglas-Peucker: drop points that lie within `tolerance` of the line through their neighbours."""
    n = len(xs)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        x, y = xs[a + 1:b], ys[a + 1:b]
        line = ys[a] + (ys[b] - ys[a]) * (x - xs[a]) / (xs[b] - xs[a])
        distance = np.abs(y - line)
        k = int(np.argmax(distance))
        if distance[k] > tolerance:
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
            keep[a + 1 + k] = True
    return xs[keep], ys[keep]


def _glide(target, frame_seconds, seconds=0.08):
    """Turn sudden jumps of the pitch into glides of about 80 ms.

    A voice needs that long to get from one note to another. A jump that takes a frame
    or two - where two tracked voices meet, or where an octave error was repaired - is
    sung by the synthesizer exactly as drawn, and that is heard as a crack.
    """
    out = target.copy()
    least = max(3, int(round(seconds / frame_seconds)))
    fast = np.abs(np.diff(target)) >= 60.0 * frame_seconds          # faster than 60 semitones a second
    edges = np.flatnonzero(np.diff(np.concatenate([[0], fast.view(np.int8), [0]])))
    for s, e in zip(edges[::2], edges[1::2]):                       # the jump runs from frame s to frame e
        if abs(target[e] - target[s]) < 2.5 or e - s >= least:
            continue
        extra = least - (e - s)
        a = max(0, s - extra // 2)
        b = min(len(target) - 1, e + extra - extra // 2)
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, b - a + 1))
        out[a:b + 1] = target[a] + (target[b] - target[a]) * ramp
    return out


JOINT_FAR = 3.0        # semitones: a drawn end this far outside the notes sung around it, next to undrawn singing, is cut back
JOINT_STEP = 0.5       # semitones: a smaller step between drawn and undrawn pitch is not heard
JOINT_ISLAND = 0.25    # seconds: a drawn scrap shorter than this between undrawn singing, off its notes, is dropped
JOINT_BRIDGE = 0.06    # seconds: two lines this close are drawn as one
JOINT_NEAR = 0.15      # seconds: notes this close to a line's end are "sung around it" (it may be on its way there)
JOINT_GAP = 0.6        # seconds: an undrawn stretch shorter than this between two lines of one phrase is drawn through
CHANGE_LEAD = 0.065    # seconds before a note change at which TuneLab Q's own pitch starts to move ...
CHANGE_LAG = 0.055     # ... and after it at which it has arrived (a smooth step of about 0.12 s: its average in renders)
SHORT_SLUR = 0.06      # seconds: a slur note ("+~") shorter than this joins the note before it


class _Notes:
    """A part's notes as TuneLab Q sings them where no pitch is drawn."""

    def __init__(self, notes, ticks_per_second):
        order = sorted(notes, key=lambda n: n["pos"])
        self.starts = np.array([n["pos"] for n in order], dtype=float)
        self.ends = self.starts + np.array([n["dur"] for n in order], dtype=float)
        self.tones = np.array([n["pitch"] for n in order], dtype=float)
        self.reach = max(2.0, 0.012 * ticks_per_second)      # notes this close touch: the singing goes on
        touch = self.starts[1:] - self.ends[:-1] <= self.reach
        # Runs of notes that touch: note i is in run[i], which is notes first[run[i]] .. last[run[i]].
        self.run = np.concatenate([[0], np.cumsum(~touch)]).astype(int)
        self.first = np.flatnonzero(np.concatenate([[True], ~touch]))
        self.last = np.flatnonzero(np.concatenate([~touch, [True]]))
        # The changes of pitch within a run (note change[k] -> the next), and from which tick to
        # which the pitch is moving at each (never more than half of either note).
        self.change = c = np.flatnonzero(touch & (self.tones[1:] != self.tones[:-1]))
        self.zone_a = self.starts[c + 1] - np.minimum(CHANGE_LEAD * ticks_per_second, 0.5 * (self.ends[c] - self.starts[c]))
        self.zone_b = self.starts[c + 1] + np.minimum(CHANGE_LAG * ticks_per_second,
                                                      0.5 * (self.ends[c + 1] - self.starts[c + 1]))

    def index_at(self, x):
        """The note that sounds at tick x, or the last one before it."""
        return int(np.clip(np.searchsorted(self.starts, x, side="right") - 1, 0, len(self.starts) - 1))

    def tone_at(self, x):
        """The pitch of the note that sounds at tick(s) x; NaN where none does."""
        x = np.asarray(x, dtype=float)
        if not len(self.starts):
            return np.full(x.shape, np.nan)
        i = np.clip(np.searchsorted(self.starts, x, side="right") - 1, 0, len(self.starts) - 1)
        return np.where((x >= self.starts[i]) & (x < self.ends[i]), self.tones[i], np.nan)

    def own_pitch(self, x):
        """The pitch TuneLab Q sings at tick(s) x where nothing is drawn; NaN where no note sounds."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.array(self.tone_at(x), dtype=float)
        if len(self.change):
            k = np.clip(np.searchsorted(self.zone_a, x, side="right") - 1, 0, len(self.change) - 1)
            moving = (x >= self.zone_a[k]) & (x <= self.zone_b[k])
            k = k[moving]
            weight = (x[moving] - self.zone_a[k]) / np.maximum(self.zone_b[k] - self.zone_a[k], 1e-9)
            a, b = self.tones[self.change[k]], self.tones[self.change[k] + 1]
            y[moving] = a + (b - a) * (0.5 - 0.5 * np.cos(np.pi * weight))
        return y


def own_pitch(notes, ticks, ticks_per_second):
    """The pitch TuneLab Q is expected to sing at `ticks` where no pitch is drawn (NaN where no note sounds).

    notes: a part's notes ({'pos','dur','pitch'}). Each note's own pitch; from a note to the
    next one touching it a smooth step from CHANGE_LEAD before the change to CHANGE_LAG after.
    (What the voice's pitch model sings on average; see settle_joints for how close that is.)
    """
    return _Notes(notes, ticks_per_second).own_pitch(ticks)


def settle_joints(lines, notes, ticks_per_second):
    """Make drawn pitch lines meet the undrawn singing around them without a jump.

    lines: pitch lines ([tick, pitch, ...]); notes: the part's notes ({'pos','dur','pitch'},
    in the same ticks). Returns (lines, how many joints were changed).

    Where nothing is drawn TuneLab Q sings the notes with the voice's own pitch model. That
    is taken here as each note's own pitch, and from a note to the next one touching it a
    smooth step that starts about 65 ms before the change and has arrived about 55 ms after
    it. Measured in renders of twelve songs that is what it sings on average (a held note
    within a third of a semitone nine tenths of the time), but not always: it scoops, dips
    before a new syllable, sets off early for a leap. At 710 joints settled here the voice
    was within half a semitone of the expected pitch at 84 %, more than one semitone off at
    7 %; other timings of the step fit no better. It switches
    between that and a drawn line within a frame. So where a line starts or ends in the
    middle of the singing away from that pitch, the voice jumps - by a fifth or more in
    measured renders: a crack. Three things are done about it:

      * a line's end that lies more than JOINT_FAR semitones outside the notes sung around
        it is cut back to where it is among them again (a tracking error; a slide to the
        next note, or from the one before, lies among them and stays);
      * a drawn scrap shorter than JOINT_ISLAND with undrawn singing on both sides that
        leaves the notes around it is dropped (a dive and back within a held note);
      * what step is left is taken up by drawing the line on: from its last pitch over to
        TuneLab Q's own within 60-140 ms, as a voice moves - through a note change if one
        is under way - until the line is where TuneLab Q sings by itself. A line that
        stops a moment before the singing does keeps its pitch to there.

    And one thing so that fewer joints are left at all: two lines of one phrase with less
    than JOINT_GAP of undrawn singing between them are drawn as one, by way of the expected
    pitch or keeping their distance from it, whichever turns less. In so short a stretch
    the voice's pitch model was too often somewhere else at one of its two ends: of the 49
    jumps of more than a semitone measured at those 710 joints, 37 lay at such a stretch
    (which made up two thirds of the joints). Longer undrawn stretches, and those that
    reach to the phrase's start or end, are still left to the voice's pitch model.
    """
    lines = [list(line) for line in lines or [] if len(line) >= 4]
    if not lines or not notes:
        return lines, 0
    song = _Notes(notes, ticks_per_second)
    starts, ends, tones, reach = song.starts, song.ends, song.tones, song.reach
    run, first, last, change = song.run, song.first, song.last, song.change
    index_at, tone_at, own_pitch = song.index_at, song.tone_at, song.own_pitch
    step = 5.0
    near = JOINT_NEAR * ticks_per_second
    margin = 0.015 * ticks_per_second                # a note change is "under way" from this long before to after
    zone_lo, zone_hi = song.zone_a - margin, song.zone_b + margin

    def sung_beyond(x_edge, direction):
        """A tick just past a line's end (direction -1: before its start) where singing goes on, or None."""
        for k in (1, 2):
            x = x_edge + direction * k * reach
            if np.isfinite(float(tone_at(x))):
                return x
        return None

    def own_path(x):
        """own_pitch along rising ticks, a hair's gap between two touching notes filled in."""
        y = own_pitch(x)
        bad = ~np.isfinite(y)
        if bad.any() and not bad.all():
            y[bad] = np.interp(x[bad], x[~bad], y[~bad])
        return y

    def outside(x, y):
        """How far pitch y lies outside the pitches of the notes sung within JOINT_NEAR of tick x (NaN in silence)."""
        i = index_at(x)
        if not starts[i] <= x < ends[i]:
            return np.nan
        a = max(first[run[i]], int(np.searchsorted(ends, x - near, side="right")))
        b = min(last[run[i]], int(np.searchsorted(starts, x + near, side="right")) - 1)
        around = tones[a:b + 1]
        return float(max(around.min() - y, y - around.max(), 0.0))

    # 1. Cut back ends that have left the notes around them; drop scraps.
    pieces, changed = [], 0
    for line in sorted(lines, key=lambda l: l[0]):
        px, py = np.asarray(line[0::2], dtype=float), np.asarray(line[1::2], dtype=float)
        xs = np.arange(px[0], px[-1], step)
        xs = np.append(xs, px[-1]) if len(xs) == 0 or xs[-1] < px[-1] else xs
        ys = np.interp(xs, px, py)
        from_singing = sung_beyond(px[0], -1) is not None
        into_singing = sung_beyond(px[-1], +1) is not None
        a, b = 0, len(xs)
        while from_singing and a < b and outside(xs[a], ys[a]) > JOINT_FAR:      # (NaN: no note under the line)
            a += 1
        while into_singing and b > a and outside(xs[b - 1], ys[b - 1]) > JOINT_FAR:
            b -= 1
        cut = a > 0 or b < len(xs)
        length = xs[b - 1] - xs[a] if b - a >= 2 else 0.0
        scrap = False
        if from_singing and into_singing and b - a >= 2 and length < JOINT_ISLAND * ticks_per_second:
            off = [outside(x, y) for x, y in zip(xs[a:b], ys[a:b])]
            scrap = np.max(np.nan_to_num(off), initial=0.0) > 2 * JOINT_STEP
        if b - a < 2 or scrap or (cut and length < 40):
            changed += 1
            continue
        changed += int(a > 0) + int(b < len(xs))
        pieces.append({"xs": xs[a:b], "ys": ys[a:b], "line": None if cut else line})

    def glide_time(apart):
        """Ticks a voice takes to move by `apart` semitones (0 for a step too small to hear)."""
        return min(0.14, 0.05 + 0.02 * abs(apart)) * ticks_per_second if abs(apart) > JOINT_STEP else 0.0

    def trim(left, right, wanted):
        """Shorten two lines' facing ends so that `wanted` ticks lie between them (never by more than 40%)."""
        gap = right["xs"][0] - left["xs"][-1]
        for side in (left, right):
            xs = side["xs"]
            cut = min(max(0.0, wanted - gap) / 2, 0.4 * (xs[-1] - xs[0]))
            kept = xs <= xs[-1] - cut if side is left else xs >= xs[0] + cut
            if cut > 0 and kept.sum() >= 2:
                side["xs"], side["ys"] = xs[kept], side["ys"][kept]

    def met(x, y):
        """Whether pitch y at tick x is where TuneLab Q sings by itself."""
        own = float(own_pitch(x)[0])
        return bool(np.isfinite(own) and abs(y - own) <= JOINT_STEP)

    # 2. Lines that (now) nearly touch while the singing goes on are drawn as one: a straight
    #    glide from one to the other, which takes its time out of both where they lie far apart.
    #    (Over more than JOINT_BRIDGE only if an end is off TuneLab Q's own pitch: between two
    #    ends that meet it, it sings the way from one to the other by itself.)
    joined = []
    for piece in pieces:
        left = joined[-1] if joined else None
        gap = piece["xs"][0] - left["xs"][-1] if left else np.inf
        span = glide_time(piece["ys"][0] - left["ys"][-1]) if left else 0.0
        both_met = left and met(left["xs"][-1], left["ys"][-1]) and met(piece["xs"][0], piece["ys"][0])
        if left and 0 < gap <= max(JOINT_BRIDGE * ticks_per_second, 0.0 if both_met else span) and \
                np.all(np.isfinite(tone_at(np.arange(left["xs"][-1], piece["xs"][0], step)))):
            trim(left, piece, span)
            left["xs"] = np.concatenate([left["xs"], piece["xs"]])
            left["ys"] = np.concatenate([left["ys"], piece["ys"]])
            left["line"] = None
            changed += 1
        else:
            joined.append(piece)

    # 3. A line that still starts or ends in the middle of the singing is drawn on until it is
    #    where TuneLab Q sings by itself.
    def fade(distance, length):
        return 0.5 + 0.5 * np.cos(np.pi * np.clip(np.asarray(distance, dtype=float) / max(length, 1e-9), 0.0, 1.0))

    def calmest(x, ways):
        """Of several ways to draw the pitch along ticks x, the one that turns least; of those alike in that, the least steep."""
        moved = [float(np.abs(np.diff(y)).sum()) for y in ways]
        steep = [float(np.abs(np.diff(y) / np.maximum(np.diff(x), 1e-9)).max()) if len(x) > 1 else 0.0 for y in ways]
        return ways[min(range(len(ways)), key=lambda k: (moved[k] > min(moved) + JOINT_STEP / 2, steep[k]))]

    def past_changes(x, direction):
        """x, moved on (direction +1: later) out of a note change that is under way there."""
        while len(change):
            k = int(np.searchsorted(zone_lo, x, side="left")) - 1       # the last change that began before x
            if k < 0 or x >= zone_hi[k]:
                break
            x = zone_hi[k] if direction > 0 else zone_lo[k]
        return x

    def plan(piece, direction):
        """How a line's end (direction -1: its start) is to meet the singing beyond it; None: nothing is sung there."""
        xs, ys = piece["xs"], piece["ys"]
        x_edge, y_edge = (xs[0], ys[0]) if direction < 0 else (xs[-1], ys[-1])
        beyond = sung_beyond(x_edge, direction)
        if beyond is None:
            return None
        i = index_at(beyond)
        limit = starts[first[run[i]]] if direction < 0 else ends[last[run[i]]]      # where that singing begins / ends
        target = own_pitch([x_edge, beyond])
        offset = float(y_edge - (target[0] if np.isfinite(target[0]) else target[1]))
        glide = glide_time(offset)
        switch = past_changes(x_edge + direction * glide, direction) if glide else x_edge
        switch = max(switch, limit) if direction < 0 else min(switch, limit)
        return {"offset": offset, "glide": glide, "switch": switch, "limit": limit}

    def draw_on(piece, direction, p, bound):
        """Draw a line on from its end to where it meets TuneLab Q's own pitch (never past `bound`)."""
        if not p or not p["glide"]:
            return 0
        xs, ys = piece["xs"], piece["ys"]
        x_edge, y_edge = (xs[0], ys[0]) if direction < 0 else (xs[-1], ys[-1])
        to = max(p["switch"], bound) if direction < 0 else min(p["switch"], bound)
        count = int((x_edge - to if direction < 0 else to - x_edge) // step)
        if count < 1:
            return 0
        x = x_edge + step * (np.arange(-count, 0) if direction < 0 else np.arange(1, count + 1))
        y = own_path(x)
        if np.isfinite(y).all() and (abs(p["limit"] - x_edge) > p["glide"] + step or np.ptp(y) > 1e-6):
            # Over to TuneLab Q's own pitch: giving up its distance from it bit by bit, or its own
            # last pitch bit by bit. The first dives below a note the line slid to ahead of
            # TuneLab Q, the second waits beside a leap and then falls: the calmer one is drawn.
            hold = fade(np.abs(x - x_edge), p["glide"])
            ways = [y + p["offset"] * hold, y_edge * hold + y * (1.0 - hold)]
            if direction < 0:
                y = calmest(np.append(x, x_edge), [np.append(w, y_edge) for w in ways])[:-1]
            else:
                y = calmest(np.append(x_edge, x), [np.append(y_edge, w) for w in ways])[1:]
        else:                    # the singing ends before the glide would, within one note: the line's own pitch to there
            y = np.full(count, y_edge)
        if direction < 0:
            piece["xs"], piece["ys"] = np.concatenate([x, xs]), np.concatenate([y, ys])
        else:
            piece["xs"], piece["ys"] = np.concatenate([xs, x]), np.concatenate([ys, y])
        piece["line"] = None
        return 1

    def hold_out(piece, direction):
        """A line that stops a moment before the singing does (or starts a moment after it) keeps its pitch to there."""
        xs, ys = piece["xs"], piece["ys"]
        x_edge, y_edge = (xs[0], ys[0]) if direction < 0 else (xs[-1], ys[-1])
        i = index_at(x_edge)
        to = starts[i] if direction < 0 else ends[i]
        if not starts[i] <= x_edge < ends[i] or to == x_edge or met(x_edge, y_edge):
            return 0
        if direction < 0:
            piece["xs"], piece["ys"] = np.append(to, xs), np.append(y_edge, ys)
        else:
            piece["xs"], piece["ys"] = np.append(xs, to), np.append(ys, y_edge)
        piece["line"] = None
        return 1

    def bridge(left, right, ahead, back):
        """Draw two lines as one across the undrawn singing between them."""
        x0, x1 = left["xs"][-1], right["xs"][0]
        y0, y1 = left["ys"][-1], right["ys"][0]
        grid = np.concatenate([[x0], x0 + step * np.arange(1, int(np.ceil((x1 - x0) / step))), [x1]])
        base = own_path(grid)
        if not np.isfinite(base).all():
            base = np.interp(grid, [x0, x1], [y0, y1])
        # Each line goes over to the expected pitch within its glide time, giving up its distance
        # from it or its own last pitch bit by bit (as a lone end does). Where there is no room
        # for both glides, one distance may change over into the other across the whole gap.
        # And where both lines lie as far from their own notes (a held pitch the tracker lost
        # for a moment, a singer a little sharp throughout), that distance is kept across the
        # gap, and only what an end is early or late in a note change is given up within its
        # glide time. (Their distance from the notes, not from the expected pitch: an end
        # beside a note change is off that by half the step, and keeping that sang a note
        # between the two lines flat.) The calmest way is drawn: no dive to a held note and
        # back, no dip below a note a line slid to early, no hump on the way up - and no slide
        # right through a note between.
        off0, off1, gap = y0 - base[0], y1 - base[-1], x1 - x0
        len0 = min(max(ahead["glide"], 0.05 * ticks_per_second), gap)
        len1 = min(max(back["glide"], 0.05 * ticks_per_second), gap)
        a, b = fade(grid - x0, len0), fade(x1 - grid, len1)
        over = 1.0 - fade(grid - x0, gap)
        ways = [base + off0 * a + off1 * b,
                base * np.maximum(0.0, 1.0 - a - b) + (y0 * a + y1 * b) / np.maximum(1.0, a + b)]
        if gap <= len0 + len1:
            ways.append(base + off0 * (1.0 - over) + off1 * over)
        level0, level1 = y0 - tones[index_at(x0)], y1 - tones[index_at(x1)]
        if abs(level1 - level0) <= 2 * JOINT_STEP:
            ways.append(base + level0 * (1.0 - over) + level1 * over + (off0 - level0) * a + (off1 - level1) * b)
        y = calmest(grid, ways)
        left["xs"] = np.concatenate([left["xs"], grid[1:-1], right["xs"]])
        left["ys"] = np.concatenate([left["ys"], y[1:-1], right["ys"]])
        left["line"] = None

    settled, ahead = [], None                            # ahead: the plan for the end of the last line settled
    for piece in joined:
        back, onward = plan(piece, -1), plan(piece, +1)
        left = settled[-1] if settled else None
        # The singing goes on from the line before to this one, and less than JOINT_GAP of it would
        # be left undrawn: drawn as one, there is no joint for the voice's pitch model to miss.
        # (Two lines that touch or overlap have nothing between them to draw: they stay as they are.)
        if left is not None and ahead and back and piece["xs"][0] > left["xs"][-1] \
                and ahead["limit"] >= piece["xs"][0] - 2 * reach \
                and back["switch"] - ahead["switch"] < JOINT_GAP * ticks_per_second:
            bridge(left, piece, ahead, back)
            changed += 2
        else:
            if left is not None:
                changed += draw_on(left, +1, ahead, piece["xs"][0] - step)
            changed += draw_on(piece, -1, back, left["xs"][-1] + step if left is not None else -np.inf)
            if back is None:
                changed += hold_out(piece, -1)
            settled.append(piece)
        if onward is None:
            changed += hold_out(settled[-1], +1)
        ahead = onward
    if settled:
        changed += draw_on(settled[-1], +1, ahead, np.inf)

    out = []
    for piece in settled:
        if piece["line"] is not None:                # untouched: exactly as it was
            out.append(piece["line"])
            continue
        px, py = _simplify(piece["xs"], piece["ys"], 0.03)
        line = []
        for x, y in zip(px, py):
            line += [float(x), round(float(y), 3)]
        out.append(line)
    return out, changed


def close_tiny_gaps(notes):
    """Hold a note up to the next one where only a tiny gap lies between them. Returns how many.

    notes: a part's notes ({'pos','dur',...} in ticks, in order), changed in place. On opening
    a file that has gaps of less than 30 ticks (31 ms at tempo 120) between notes, TuneLab Q
    stops and asks whether to "normalize" them - and loads nothing until someone answers.
    A gap that short is no rest: the singer sang straight on, and so does the voice now.
    """
    count = 0
    for note, following in zip(notes, notes[1:]):
        gap = following["pos"] - (note["pos"] + note["dur"])
        if 0 < gap <= TINY_GAP:
            note["dur"] = float(following["pos"] - note["pos"])
            count += 1
    return count


def join_short_slurs(notes, ticks_per_second):
    """Join slur notes ("+~") too short to be sung to the note before them. Returns how many.

    notes: a part's notes ({'pos','dur','pitch','lyric'}), changed in place. A slur note of a
    few hundredths of a second is a pitch blip that got a note of its own; with no line drawn
    over it, TuneLab Q's own pitch model leaps there and back.
    """
    shortest, count, i = SHORT_SLUR * ticks_per_second, 0, 1
    while i < len(notes):
        note, previous = notes[i], notes[i - 1]
        if note.get("lyric") == "+~" and note["dur"] < shortest and \
                abs(previous["pos"] + previous["dur"] - note["pos"]) < 1.0:
            previous["dur"] = float(note["pos"] + note["dur"] - previous["pos"])
            del notes[i]
            count += 1
        else:
            i += 1
    return count


def pitch_lines(notes, midi, frame_seconds, ticks_per_second, transpose=0, pitch_offset=0.0, flat=None):
    """The singer's pitch as TuneLab pitch lines: [tick, pitch, ...] lists.

    A phrase is a run of notes that touch each other. Frames the tracker
    could not follow are bridged; frames far from their surroundings are
    tracking glitches and are left out; sudden jumps become short glides.
    Where the pitch is rough (`flat` frames: only a whole-note estimate, or
    singing far in the background) nothing is drawn: TuneLab Q then sings
    those spots with the voice's own pitch model, which sounds far more
    natural than a ruler-straight or a jittery line. (A spot shorter than
    JOINT_GAP between two drawn lines is drawn through afterwards all the
    same, by settle_joints: there the two joints did more harm.)
    """
    def tick(t):
        return int(round(max(0.0, t) * ticks_per_second))

    phrases, phrase = [], []
    for note in notes:
        if note.get("breath"):
            continue
        if phrase and tick(phrase[-1]["end"]) != tick(note["start"]):
            phrases.append(phrase)
            phrase = []
        phrase.append(note)
    if phrase:
        phrases.append(phrase)

    lines = []
    for phrase in phrases:
        start, end = tick(phrase[0]["start"]), tick(phrase[-1]["end"])
        a = max(0, int(phrase[0]["start"] / frame_seconds) - 2)
        b = min(len(midi), int(phrase[-1]["end"] / frame_seconds) + 3)
        seg = np.asarray(midi[a:b], dtype=float)
        valid = np.isfinite(seg)
        if valid.sum() >= 5:
            filled = np.interp(np.arange(len(seg)), np.flatnonzero(valid), seg[valid])
            padded = np.pad(filled, 7, mode="edge")
            local = np.array([np.median(padded[i:i + 15]) for i in range(len(seg))])
            valid &= np.abs(seg - local) < 5.0
        if valid.sum() < 2 or end - start < 10:
            continue
        idx = np.flatnonzero(valid)
        target = np.interp(np.arange(len(seg)), idx, seg[idx])
        target = np.convolve(np.pad(target, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        target = _glide(target, frame_seconds)
        xs = np.arange(start, end + 1, 5, dtype=float)
        position = xs / ticks_per_second / frame_seconds - a
        ys = np.interp(position, np.arange(len(seg)), target) + transpose + pitch_offset
        # Leave out stretches (90 ms and longer) that are only an estimate of the note.
        drawn = np.ones(len(xs), dtype=bool)
        if flat is not None:
            guessed = np.asarray(flat[a:b], dtype=bool).copy()
            edges = np.flatnonzero(np.diff(np.concatenate([[0], guessed.view(np.int8), [0]])))
            for s, e in zip(edges[::2], edges[1::2]):
                if e - s < 8:
                    guessed[s:e] = False
            index = np.clip(np.round(position).astype(int), 0, len(seg) - 1)
            drawn = ~guessed[index]
        edges = np.flatnonzero(np.diff(np.concatenate([[0], drawn.view(np.int8), [0]])))
        for s, e in zip(edges[::2], edges[1::2]):
            if xs[e - 1] - xs[s] < 40:                      # too short to be worth a line
                continue
            px, py = _simplify(xs[s:e], ys[s:e], 0.03)
            line = []
            for x, y in zip(px, py):
                line += [float(x), round(float(y), 3)]
            lines.append(line)
    return lines


# ---------------------------------------------------------------------------
# Project
# ---------------------------------------------------------------------------

def clean_lyric(lyric):
    """A note's lyric as TuneLab Q should get it: without an OpenUTAU phoneme hint in brackets."""
    bare = re.sub(r"\[[^\]]*\]", "", lyric or "").strip()
    return bare or (lyric or "")


def _audio_seconds(path):
    try:
        import soundfile as sf
        info = sf.info(str(path))
        return info.frames / info.samplerate
    except Exception:
        import librosa
        return float(librosa.get_duration(path=str(path)))


def _vocal_part(notes, tempo, voice_id=None, pitch=None, part_offset=0.0, steps=None, breaths=False, name="Vocal"):
    """A "midi" part holding the notes and pitch lines, or None without notes."""
    if not breaths:
        notes = [n for n in notes if not n.get("breath") and n.get("lyric") not in BREATH_LYRICS]
    if not notes:
        return None
    ticks_per_second = TICKS_PER_QUARTER * tempo / 60.0
    bar = TICKS_PER_QUARTER * 4

    def tick(t):
        return int(round(max(0.0, t) * ticks_per_second))

    note_list, previous_end = [], 0
    for note in notes:
        position = max(tick(note["start"]), previous_end)
        end = max(tick(note["end"]), position + 15)
        previous_end = end
        # The plain word only. TuneLab Q does not read OpenUTAU's phoneme hints ("word[ph ph]"):
        # it sings the hinted phonemes on top of its own pronunciation of the word, all squeezed
        # into the word's last note - a stuttered double of every multi-syllable word.
        lyric = clean_lyric(note["lyric"])
        note_list.append({"pos": float(position), "dur": float(end - position), "pitch": int(note["tone"]),
                          "lyric": lyric, "pronunciation": "", "properties": {}})
    duration = ((previous_end + bar) // bar + 1) * bar
    close_tiny_gaps(note_list)
    join_short_slurs(note_list, ticks_per_second)
    # Drawn pitch must meet the undrawn stretches (sung with the voice's own pitch) without a jump.
    pitch, _ = settle_joints(pitch, note_list, ticks_per_second)
    return {
        "type": "midi", "name": name, "pos": float(tick(part_offset)), "dur": float(duration), "gain": 0.0,
        "pitchManualMode": bool(pitch),
        "voice": {"type": "DiffSinger" if voice_id else "", "id": voice_id or ""},
        "properties": {"Steps": float(steps)} if steps else {},
        "notes": note_list, "pitch": list(pitch or []), "vibratos": [], "automations": {},
    }


def _track(name, color, parts, mute=False, export=True, gain=0.0):
    return {"name": name, "gain": float(gain), "pan": 0.0, "mute": mute, "solo": False, "color": color,
            "asRefer": True, "exportEnabled": export, "exportChannels": 1 if export else 2,
            "properties": {}, "parts": parts}


def add_vocal_track(project_path, notes, tempo, name, voice_id=None, pitch=None, steps=None, gain_db=0.0,
                    color="Purple"):
    """Add (or replace) a vocal track in an existing project: a second voice singing along.

    The new part starts where the project's first vocal part starts (both follow the same
    vocal recording), and the track is exported together with the main vocal. Returns
    True when a track was written.
    """
    project = read_tlpx(project_path)
    tracks = project.get("tracks", [])
    first = next((p for t in tracks for p in t.get("parts", []) if p.get("type") == "midi"), None)
    offset_seconds = (first["pos"] if first else 0.0) / (TICKS_PER_QUARTER * tempo / 60.0)
    part = _vocal_part(notes, tempo, voice_id, pitch, offset_seconds, steps, name=name)
    tracks = [t for t in tracks if t.get("name") != name]
    if part is None:
        project["tracks"] = tracks
        write_project(project_path, project)
        return False
    vocal_count = sum(1 for t in tracks if any(p.get("type") == "midi" for p in t.get("parts", [])))
    tracks.insert(vocal_count, _track(name, color, [part], gain=gain_db))
    project["tracks"] = tracks
    write_project(project_path, project)
    return True


def write_tlpx(notes, output_path, tempo, voice_id=None, pitch=None, audio_tracks=(), part_offset=0.0,
               export_name=None, steps=None, breaths=False):
    """Write a TuneLab Q project. Returns True on success.

    notes: [{'start','end','tone','lyric', optional 'hint'}] in seconds;
    pitch: pitch lines from pitch_lines() (ticks counted from the song start);
    audio_tracks: [(name, path, start_seconds, muted)];
    part_offset: seconds from the project start to the start of the vocal timeline;
    export_name: file name TuneLab Q proposes for the exported audio;
    steps: DiffSinger sampling steps for the vocal part (more = cleaner but slower to
           render); None leaves TuneLab Q's own setting;
    breaths: keep breath notes (AP). Off by default: some voices in TuneLab Q sing
           a breath note as a loud tone instead of breathing.
    """
    vocal_part = _vocal_part(notes, tempo, voice_id, pitch, part_offset, steps, breaths)
    if vocal_part is None:
        return False
    output_path = Path(output_path)
    ticks_per_second = TICKS_PER_QUARTER * tempo / 60.0

    def tick(t):
        return int(round(max(0.0, t) * ticks_per_second))

    # No folder of this PC goes into the file (see forget_folder): audio files are named from
    # the project, as TuneLab Q saves them, and the export folder is left to follow_folder,
    # which sets it when the project is opened through make_cover. Opened by hand, TuneLab Q
    # offers the desktop to export to.
    tracks = [_track("Cover vocal", "Blue", [vocal_part])]
    colors = ["Green", "Orange", "Purple", "Red"]
    for i, (name, path, start, muted) in enumerate(audio_tracks):
        path = Path(path).resolve()
        length = tick(_audio_seconds(path))
        tracks.append(_track(name, colors[i % len(colors)], [{
            "type": "audio", "name": path.name, "pos": float(tick(start)), "dur": float(length),
            "gain": 0.0, "path": _project_relative(path, output_path.resolve()) or str(path)}],
            mute=muted, export=False))

    project = {
        "version": 0,
        "tempos": [{"pos": 0.0, "bpm": float(tempo)}],
        "timeSignatures": [{"barIndex": 0, "numerator": 4, "denominator": 4}],
        "tracks": tracks,
        "exportConfig": {"exportPath": "",
                         "fileName": export_name or output_path.stem,
                         "sampleRate": EXPORT_SAMPLE_RATE, "bitDepth": EXPORT_BIT_DEPTH,
                         "masterExportEnabled": False, "masterExportChannels": 2},
    }
    write_project(output_path, project)
    return True


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    names = [a for a in argv if not a.startswith("-")]
    if not names or "-h" in argv or "--help" in argv:
        print("python tunelab_project.py PROJECT.tlpx ... [--keep-breaths] [--check]\n\n"
              "Repairs TuneLab Q projects made by older versions:\n"
              "  - takes OpenUTAU phoneme hints out of the lyrics (TuneLab Q sang a hinted word twice,\n"
              "    squeezed into its last note) and the breath notes (AP), which some voices sing\n"
              "    as a loud tone (--keep-breaths leaves those);\n"
              "  - joins slur notes too short to be sung to the note before them;\n"
              "  - closes gaps between notes too short to be rests (TuneLab Q stops on opening a project\n"
              "    that has them and asks whether to \"normalize\" the notes);\n"
              "  - takes the jumps out where a drawn pitch line meets undrawn singing (heard as cracks);\n"
              "  - sets the export to %d Hz, %d-bit float.\n\n"
              "--check only reports what it would change. A changed project is first copied to backup\\\n"
              "next to it. Load it again in TuneLab Q (File > Open) and render it again afterwards.\n\n"
              "python tunelab_project.py --share PROJECT.tlpx ...\n\n"
              "Writes \"PROJECT (to share).tlpx\" next to each project: a copy that names no folder of\n"
              "this PC (the export folder, the folders of the audio files), to give to someone else.\n"
              "A project TuneLab Q saved always holds its export folder in full - your user name with it."
              % (EXPORT_SAMPLE_RATE, EXPORT_BIT_DEPTH))
        return 0
    if "--share" in argv:
        failed = 0
        for name in names:
            try:
                copy, taken = share_copy(name)
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                print(f"{name}: no copy made ({type(exc).__name__}: {exc})")
                failed += 1
                continue
            print(f"{copy.name}: " + ("without " + " and ".join(taken) if taken else "the project named no folder of this PC")
                  + ". The audio files themselves are not in a .tlpx: send them along if they are wanted.")
        return 1 if failed else 0
    keep, check = "--keep-breaths" in argv, "--check" in argv
    failed = 0
    for name in names:
        try:
            done = repair_project(name, keep_breaths=keep, dry_run=check)
            fmt = False if check else set_export_format(name)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            print(f"{name}: not repaired ({type(exc).__name__}: {exc})")
            failed += 1
            continue
        what = [f"{done['hints']} phoneme hints taken out" if done["hints"] else "",
                f"{done['breaths']} breath notes taken out" if done["breaths"] else "",
                f"{done['slurs']} too-short slur notes joined" if done["slurs"] else "",
                f"{done['gaps']} tiny gaps between notes closed" if done["gaps"] else "",
                f"{done['joints']} pitch-line joints smoothed" if done["joints"] else "",
                f"export set to {EXPORT_SAMPLE_RATE} Hz, {EXPORT_BIT_DEPTH}-bit" if fmt else ""]
        what = "; ".join(w for w in what if w) or "nothing to repair"
        print(f"{name}: {'would be: ' if check and any(done.values()) else ''}{what}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
