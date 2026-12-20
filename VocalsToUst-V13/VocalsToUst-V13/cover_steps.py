"""The steps of a cover one at a time - so the notes can be changed by hand in between.

    step1_make_project.bat    make a song's .ust, .ustx and .tlpx (download, separate, notes) and stop
    step2_edit_tlpx.bat       open the .tlpx in TuneLab Q    -.
    step2_edit_ustx.bat       open the .ustx in OpenUTAU       > change notes, lyrics, pitch - and save
    step2_edit_ust.bat        open the .ust in Notepad       -'
    step3_apply_edits.bat     copy the changes from the file saved last into the other two
    step4_render.bat          open the project in its editor, wait for the export, mix
    step5_mix.bat             mix the exported vocals with the instrumental right away

    python cover_steps.py edit tlpx|ustx|ust [COVER] [--vocal main|backing|lead]
    python cover_steps.py apply [COVER | FILE] [--from tlpx|ustx|ust]
    python cover_steps.py render [COVER] [--app tunelab|openutau]
    python cover_steps.py mix [COVER] [VOCAL.wav ...] [--vocal-gain DB] [--reverb DB] [--no-ride] [--no-timing]
    python cover_steps.py mix --vocal VOCAL.wav --backing INSTRUMENTAL.wav --out MIX.wav [--mp3 ...]
    python cover_steps.py layers on|off [COVER]     (layers_on.bat / layers_off.bat)

COVER is a cover folder (covers\\Artist - Song) or a file in it; without one you pick it from a list.

How edits travel between the files: notes, their lengths and lyrics are copied as they are. The
sung pitch (the copied pitch curve) travels as a deviation from each note: change a note's pitch
and the singer's slides and vibrato move along with it; a note that is new, or moved to where no
pitch was copied, is sung with the editor's own pitch model. Pitch drawn in OpenUTAU or TuneLab Q
travels too. The .ust has no pitch curve, so edits made there keep the curves the .ustx and .tlpx
already have. Breath notes (AP) stay out of the .tlpx, as the generator writes it. Every file is
copied to backup\\ before it is changed.

The .ustx and the .tlpx of a new cover do not hold the same pitch everywhere (each editor gets
what sounds best in it), so cover.json notes the pitch each of them was given. As long as both
still hold that, their difference is no edit and nothing is copied.
"""
import argparse
import difflib
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_cover as mc            # noqa: E402
import tunelab_project as tlq      # noqa: E402

say, ask = mc.say, mc.ask
TPQ = 480                          # ticks per quarter note in all three formats
STEP = 5                           # ticks between pitch samples
MIN_TICKS = 15                     # shortest note the editors take
VOCALS = (("main", "", "Cover vocal"), ("backing", " (backing vocal)", "Backing vocal"),
          ("lead", " (extra lead)", "Extra lead"))
KINDS = ("ust", "ustx", "tlpx")
UST_NOTE = {"Length": 0, "Lyric": "", "NoteNum": 60, "PreUtterance": "", "VoiceOverlap": "", "Intensity": 100,
            "Modulation": 0, "Velocity": 100, "Flags": "", "PBS": "-40;0", "PBW": 80, "PBY": 0, "PBM": ""}
UST_REST = {"Length": 0, "Lyric": "R", "NoteNum": 60, "PreUtterance": "", "VoiceOverlap": "", "Intensity": 100,
            "Modulation": 0, "Velocity": 100, "Flags": ""}
UST_HEADER = ("[#VERSION]\nUST Version 1.2\n[#SETTING]\nTempo={tempo:.2f}\nTimeSignature=4/4\nTracks=1\n"
              "ProjectName=Generated from Vocals\nVoiceDir=%VOICE%\\Default\nOutFile=\nCacheDir=%CACHE%\n"
              "Tool1=wavtool.exe\nTool2=resampler.exe\nMode2=True")


def _number(text, default):
    try:
        return float(str(text).replace(",", "."))
    except (TypeError, ValueError):
        return default


def is_breath(note):
    return tlq.clean_lyric(note.get("lyric", "")).strip().lower() in ("ap", "br", "breath")


def word(note):
    return tlq.clean_lyric(note.get("lyric", "")).strip().lower()


class TempoMap:
    """Ticks <-> seconds for a list of (tick, bpm) tempo changes."""

    def __init__(self, tempos):
        pairs = sorted((_number(t, 0.0), _number(b, 0.0)) for t, b in tempos if _number(b, 0.0) > 0) or [(0.0, 120.0)]
        if pairs[0][0] > 0:
            pairs.insert(0, (0.0, pairs[0][1]))
        ticks, secs = [pairs[0][0]], [0.0]
        for (t0, b0), (t1, _) in zip(pairs, pairs[1:]):
            ticks.append(t1)
            secs.append(secs[-1] + (t1 - t0) * 60.0 / (TPQ * b0))
        ticks.append(ticks[-1] + 1e9)
        secs.append(secs[-1] + 1e9 * 60.0 / (TPQ * pairs[-1][1]))
        self.ticks, self.secs, self.bpm = np.array(ticks), np.array(secs), pairs[0][1]

    def sec(self, tick):
        return np.interp(tick, self.ticks, self.secs)

    def tick(self, sec):
        return np.interp(sec, self.secs, self.ticks)


# ---------------------------------------------------------------------------
# Reading. Every format gives notes as {'start','end' (seconds on the vocal's own timeline),
# 'tone','lyric'} plus its original note under its own key, so unchanged notes keep everything.
# ---------------------------------------------------------------------------

def read_ust(path):
    raw = Path(path).read_bytes()
    encoding = "latin-1"
    for candidate in ("utf-8-sig", "cp932"):
        try:
            raw.decode(candidate)
            encoding = candidate
            break
        except UnicodeDecodeError:
            continue
    sections, current = [], None
    for line in raw.decode(encoding).splitlines():
        line = line.strip()
        if line.startswith("[#") and line.endswith("]"):
            current = {"#": line[2:-1], "fields": {}, "lines": []}
            sections.append(current)
        elif current is not None and line:
            current["lines"].append(line)
            if "=" in line:
                key, value = line.split("=", 1)
                current["fields"][key.strip()] = value.strip()
    setting = next((s["fields"] for s in sections if s["#"] == "SETTING"), {})
    tempo = _number(setting.get("Tempo"), 120.0) or 120.0
    # Whole ticks are added up per stretch of one tempo, so the times do not drift.
    notes, now_tempo, base_seconds, ticks = [], tempo, 0.0, 0

    def seconds_at(t):
        return base_seconds + t * 60.0 / (TPQ * now_tempo)
    for section in sections:
        if not section["#"].isdigit():
            continue
        fields = section["fields"]
        if "Tempo" in fields and (_number(fields["Tempo"], now_tempo) or now_tempo) != now_tempo:
            base_seconds, ticks = seconds_at(ticks), 0
            now_tempo = _number(fields["Tempo"], now_tempo) or now_tempo
        length = int(round(_number(fields.get("Length"), 0.0)))
        lyric = fields.get("Lyric", "")
        if lyric.strip() not in ("", "R", "r"):
            notes.append({"start": seconds_at(ticks), "end": seconds_at(ticks + length),
                          "tone": int(_number(fields.get("NoteNum"), 60)), "lyric": lyric, "ust": dict(fields)})
        ticks += length
    seconds = seconds_at(ticks)
    header = [s for s in sections if not s["#"].isdigit() and s["#"] not in ("TRACKEND", "PREV", "NEXT")]
    return notes, {"tempo": tempo, "length": seconds, "header": header, "encoding": encoding}


def read_ustx(path, track_name):
    import yaml
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig")) or {}
    tempos = TempoMap([(t.get("position", 0), t.get("bpm", 120)) for t in data.get("tempos") or []]
                      or [(0, data.get("bpm", 120))])
    tracks = data.get("tracks") or []
    parts = data.get("voice_parts") or []
    index = next((i for i, t in enumerate(tracks) if t.get("track_name") == track_name), None)
    if index is None:
        index = parts[0].get("track_no", 0) if parts else 0
    mine = [p for p in parts if p.get("track_no", 0) == index]
    reference = next((w for w in data.get("wave_parts") or [] if w.get("track_no", -1) < len(tracks)
                      and "original vocals" in str(tracks[w.get("track_no", 0)].get("track_name", "")).lower()), None)
    origin = reference.get("position", 0) if reference else (mine[0].get("position", 0) if mine else 0)
    origin_sec = float(tempos.sec(origin))
    notes, curve = [], []
    for part in mine:
        base = part.get("position", 0)
        for note in part.get("notes") or []:
            at = base + note.get("position", 0)
            notes.append({"start": float(tempos.sec(at)) - origin_sec,
                          "end": float(tempos.sec(at + note.get("duration", 0))) - origin_sec,
                          "tone": int(note.get("tone", 60)), "lyric": str(note.get("lyric", "")), "ustx": note})
        for c in part.get("curves") or []:
            if c.get("abbr") == "pitd":
                curve += [(float(tempos.sec(base + x)) - origin_sec, y / 100.0)
                          for x, y in zip(c.get("xs") or [], c.get("ys") or [])]
    notes.sort(key=lambda n: n["start"])
    curve.sort()
    return notes, {"data": data, "tempos": tempos, "index": index, "origin": origin, "curve": curve}


def _midi_parts(track):
    return [p for p in (track or {}).get("parts") or [] if p.get("type") == "midi"]


def read_tlpx(path, track_name, main=False):
    project = tlq.read_tlpx(path)
    tempos = TempoMap([(t.get("pos", 0), t.get("bpm", 120)) for t in project.get("tempos") or []])
    tracks = project.get("tracks") or []
    first = next((t for t in tracks if _midi_parts(t)), None)
    origin = _midi_parts(first)[0].get("pos", 0.0) if first else 0.0
    origin_sec = float(tempos.sec(origin))
    track = next((t for t in tracks if t.get("name") == track_name), None)
    if track is None and main:
        track = first
    notes, lines = [], []
    for part in _midi_parts(track):
        base = part.get("pos", 0.0)
        for note in part.get("notes") or []:
            at = base + note.get("pos", 0.0)
            notes.append({"start": float(tempos.sec(at)) - origin_sec,
                          "end": float(tempos.sec(at + note.get("dur", 0.0))) - origin_sec,
                          "tone": int(note.get("pitch", 60)), "lyric": str(note.get("lyric", "")), "tlpx": note})
        for line in part.get("pitch") or []:
            points = [(float(tempos.sec(base + line[i])) - origin_sec, float(line[i + 1]))
                      for i in range(0, len(line) - 1, 2)]
            if len(points) >= 2:
                lines.append(points)
    notes.sort(key=lambda n: n["start"])
    return notes, {"project": project, "tempos": tempos, "origin": origin, "track": track, "lines": lines}


# ---------------------------------------------------------------------------
# Pitch: deviation from the note (semitones) as a function of time; NaN where not known.
# ---------------------------------------------------------------------------

def deviation_from_lines(lines, notes):
    """From absolute pitch lines (TuneLab Q): the line minus the pitch of the note under it."""
    sung = [n for n in notes if not is_breath(n)]
    starts = np.array([n["start"] for n in sung])
    ends = np.array([n["end"] for n in sung])
    tones = np.array([n["tone"] for n in sung], dtype=float)
    shapes = [(np.array([p[0] for p in line]), np.array([p[1] for p in line])) for line in lines]

    def deviation(secs):
        secs = np.asarray(secs, dtype=float)
        value = np.full(secs.shape, np.nan)
        for xs, ys in shapes:
            inside = (secs >= xs[0]) & (secs <= xs[-1])
            if inside.any():
                value[inside] = np.interp(secs[inside], xs, ys)
        if not len(tones):
            return value
        k = np.clip(np.searchsorted(starts, secs, side="right") - 1, 0, len(tones) - 1)
        under = (secs >= starts[k]) & (secs < ends[k])
        return np.where(under, value - tones[k], np.nan)
    return deviation


def deviation_from_curve(curve, notes):
    """From an OpenUTAU PITD curve (already relative to the notes); NaN on notes it leaves flat."""
    xs = np.array([p[0] for p in curve])
    ys = np.array([p[1] for p in curve])
    sung = [n for n in notes if not is_breath(n)]

    def deviation(secs):
        secs = np.asarray(secs, dtype=float)
        value = np.interp(secs, xs, ys, left=0.0, right=0.0) if len(xs) else np.zeros(secs.shape)
        for note in sung:
            inside = (secs >= note["start"]) & (secs < note["end"])
            if inside.any() and np.all(np.abs(value[inside]) < 0.005):
                value[inside] = np.nan          # flat: the editor's own pitch model sings it
        return value
    return deviation


def _spans(notes, to_tick):
    """[(start tick, end tick, tone)] of the sung notes, as the editors place them."""
    spans, previous_end = [], -10 ** 9
    for note in notes:
        if is_breath(note):
            continue
        start = max(to_tick(note["start"]), previous_end)
        end = max(to_tick(note["end"]), start + MIN_TICKS)
        previous_end = end
        spans.append((start, end, int(note["tone"])))
    return spans


def _phrases(spans):
    i = 0
    while i < len(spans):
        j = i
        while j + 1 < len(spans) and spans[j + 1][0] == spans[j][1]:
            j += 1
        yield spans[i:j + 1]
        i = j + 1


def tlpx_lines(notes, deviation, tempos, origin, base):
    """TuneLab Q pitch lines (part ticks): each note's pitch plus the deviation, where it is known."""
    origin_sec = float(tempos.sec(origin))

    def to_tick(sec):
        return int(round(float(tempos.tick(sec + origin_sec)) - base))
    frame = STEP * 60.0 / (TPQ * tempos.bpm)
    lines = []
    for phrase in _phrases(_spans(notes, to_tick)):
        xs = np.arange(phrase[0][0], phrase[-1][1] + 1, STEP, dtype=float)
        starts = np.array([s[0] for s in phrase])
        tones = np.array([s[2] for s in phrase], dtype=float)
        k = np.clip(np.searchsorted(starts, xs, side="right") - 1, 0, len(phrase) - 1)
        ys = tones[k] + deviation(tempos.sec(xs + base) - origin_sec)
        good = np.isfinite(ys)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], good.view(np.int8), [0]])))
        for s, e in zip(edges[::2], edges[1::2]):
            if xs[e - 1] - xs[s] < 40:
                continue
            px, py = tlq._simplify(xs[s:e], tlq._glide(ys[s:e], frame), 0.03)
            line = []
            for x, y in zip(px, py):
                line += [float(x), round(float(y), 3)]
            lines.append(line)
    return lines


def _simplify_keep(xs, ys, keep, tolerance):
    """Ramer-Douglas-Peucker on integer points; indices in `keep` always stay."""
    n = len(xs)
    if n < 3:
        return list(xs), list(ys)
    x, y = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    kept = np.zeros(n, dtype=bool)
    kept[[0, n - 1] + [i for i in keep if 0 <= i < n]] = True
    anchors = np.flatnonzero(kept)
    stack = list(zip(anchors[:-1], anchors[1:]))
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        line = y[a] + (y[b] - y[a]) * (x[a + 1:b] - x[a]) / (x[b] - x[a])
        distance = np.abs(y[a + 1:b] - line)
        k = int(np.argmax(distance))
        if distance[k] > tolerance:
            kept[a + 1 + k] = True
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return [int(xs[i]) for i in np.flatnonzero(kept)], [int(ys[i]) for i in np.flatnonzero(kept)]


def pitd_curve(notes, deviation, tempos, origin, base):
    """OpenUTAU PITD points (part ticks, cents): the deviation on every note where it is known, else 0."""
    origin_sec = float(tempos.sec(origin))

    def to_tick(sec):
        return int(round(float(tempos.tick(sec + origin_sec)) - base))
    xs, ys, keep, last_x = [], [], set(), -10 ** 9
    for phrase in _phrases(_spans(notes, to_tick)):
        start, end = phrase[0][0], phrase[-1][1]
        sample = set(range(start, end, STEP)) | {end - 1}
        for s in phrase[1:]:
            sample |= {s[0] - 1, s[0]}
        sample = np.array(sorted(x for x in sample if start <= x < end), dtype=float)
        starts = np.array([s[0] for s in phrase])
        cents = deviation(tempos.sec(sample + base) - origin_sec) * 100.0
        cents = np.where(np.isfinite(cents), np.clip(cents, -1200, 1200), 0.0)
        if start - 5 > last_x:
            xs.append(start - 5)
            ys.append(0)
            keep.add(len(xs) - 1)
        for x, c in zip(sample, cents):
            xs.append(int(x))
            ys.append(int(round(float(c))))
            if int(x) + 1 in starts or int(x) in starts[1:] or int(x) == end - 1:
                keep.add(len(xs) - 1)
        xs.append(end)
        ys.append(0)
        keep.add(len(xs) - 1)
        last_x = end
    return _simplify_keep(xs, ys, keep, 3.0) if xs else ([], [])


# ---------------------------------------------------------------------------
# Comparing and merging
# ---------------------------------------------------------------------------

def keys(notes, tempo, breaths):
    """Notes as comparable (start, end, pitch, word) on a common tick grid, and their indices.

    A gap between two notes too short to be a rest counts as closed, as it is in the .tlpx
    (tlq.close_tiny_gaps): the files do not differ by it.
    """
    tps = TPQ * tempo / 60.0
    out, index, previous_end = [], [], -10 ** 9
    for i, note in enumerate(notes):
        if not breaths and is_breath(note):
            continue
        start = max(int(round(note["start"] * tps)), previous_end)
        if out and 0 < start - previous_end <= tlq.TINY_GAP:
            out[-1] = (out[-1][0], start) + out[-1][2:]
        end = max(int(round(note["end"] * tps)), start + MIN_TICKS)
        previous_end = end
        out.append((start, end, int(note["tone"]), word(note)))
        index.append(i)
    return out, index


def merge(target, source, tempo, breaths, kind):
    """The target's notes with the source's changes: unchanged notes stay as they were in the target.

    Returns (notes, {'changed','added','removed'}). With breaths=False the target's breath notes are
    kept where no note of the source is (the .tlpx has none, so they are not taken as removed)."""
    tk, ti = keys(target, tempo, breaths)
    sk, si = keys(source, tempo, breaths)
    result, counts = [], {"changed": 0, "added": 0, "removed": 0}
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, tk, sk, autojunk=False).get_opcodes():
        if op == "equal":
            result += [target[ti[k]] for k in range(a0, a1)]
            continue
        old = [target[ti[k]] for k in range(a0, a1)]
        for k in range(b0, b1):
            note = {key: value for key, value in source[si[k]].items() if key not in KINDS}
            twin = next((o for o in old if word(o) == word(note) and overlap(o, note)), None)
            if twin is not None and kind in twin:
                note[kind] = twin[kind]
                note["lyric"] = twin["lyric"] if kind == "ustx" else note["lyric"]   # keeps a phoneme hint
            result.append(note)
        common = min(a1 - a0, b1 - b0)
        counts["changed"] += common
        counts["added"] += (b1 - b0) - common
        counts["removed"] += (a1 - a0) - common
    if not breaths:
        result += [n for n in target if is_breath(n) and not any(overlap(m, n) for m in result if not is_breath(m))]
    result.sort(key=lambda n: n["start"])
    return result, counts


def overlap(a, b, slack=0.001):
    """Two notes share more than a millisecond (notes that only touch do not overlap)."""
    return a["start"] < b["end"] - slack and b["start"] < a["end"] - slack


def pitch_differs(dev_a, dev_b, notes):
    """True if two pitch deviations disagree by more than 0.3 semitones for 150 ms or more on a note.

    The generator's own .tlpx and .ustx differ for up to ~90 ms where a jump became a glide;
    pitch drawn by hand changes longer stretches than that."""
    for note in notes:
        if is_breath(note) or note["end"] - note["start"] < 0.15:
            continue
        secs = np.arange(note["start"], note["end"], 0.005)
        a, b = dev_a(secs), dev_b(secs)
        both = np.isfinite(a) & np.isfinite(b)
        off = both & (np.abs(a - b) > 0.3)
        if off.any():
            edges = np.flatnonzero(np.diff(np.concatenate([[0], off.view(np.int8), [0]])))
            if np.max(edges[1::2] - edges[::2]) >= 30:
                return True
    return False


def pitch_mark(kind, info):
    """A fingerprint of the pitch in a vocal's .ustx or .tlpx as read (None: that kind of file has none).

    TuneLab Q saves the pitch lines of a project it did not change number for number, so the
    mark of an untouched file stays what it was when the file was made."""
    if kind == "tlpx":
        shape = [[round(float(v), 3) for v in line]
                 for part in _midi_parts(info.get("track")) for line in part.get("pitch") or []]
    elif kind == "ustx":
        mine = [p for p in info["data"].get("voice_parts") or [] if p.get("track_no", 0) == info["index"]]
        shape = [[p.get("position", 0), [int(round(float(v))) for v in c.get(axis) or []]]
                 for p in mine for c in p.get("curves") or [] if c.get("abbr") == "pitd" for axis in ("xs", "ys")]
    else:
        return None
    return hashlib.sha1(json.dumps(shape).encode("ascii")).hexdigest()[:16]


def pitch_marks(folder, name=None, only=None):
    """{vocal: {'ustx': mark, 'tlpx': mark}} of the pitch a cover's files hold now."""
    marks = {}
    for key, track, files in vocal_files(folder, name or cover_name(folder)):
        if only is not None and key not in only:
            continue
        for kind in ("ustx", "tlpx"):
            if not files[kind].exists():
                continue
            try:
                info = (read_ustx(files[kind], track) if kind == "ustx"
                        else read_tlpx(files[kind], track, main=key == "main"))[1]
            except Exception:                    # a file that cannot be read gets no mark: it is compared as before
                continue
            if kind == "ustx" or info["track"] is not None:
                marks.setdefault(key, {})[kind] = pitch_mark(kind, info)
    return marks


def remember_pitch(folder, only=None):
    """Note in cover.json the pitch the cover's files hold now: written by these tools, not drawn by hand."""
    state = mc.read_state(folder)
    if not state:
        return
    made = dict(state.get("pitch") or {})
    made.update(pitch_marks(folder, only=only))
    if made != state.get("pitch"):
        state["pitch"] = made
        mc.write_state(folder, state)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def backup(path):
    folder = path.parent / "backup"
    folder.mkdir(exist_ok=True)
    copy = folder / f"{path.stem} {time.strftime('%Y-%m-%d %H%M%S')}{path.suffix}"
    shutil.copy2(path, copy)
    return copy


def write_ust(path, notes, info):
    tempo = info["tempo"]
    tps = TPQ * tempo / 60.0
    blocks = []

    def block(fields):
        blocks.append("\n".join([f"[#{len(blocks):04d}]"] + [f"{k}={v}" for k, v in fields.items()]))

    def rest(length):
        while length > 0:
            chunk = min(length, TPQ * 4)
            block(dict(UST_REST, Length=chunk))
            length -= chunk
    previous = 0
    for note in notes:
        start = max(int(round(note["start"] * tps)), previous)
        end = max(int(round(note["end"] * tps)), start + 1)
        rest(start - previous)
        fields = dict(note.get("ust") or UST_NOTE)
        fields.pop("Tempo", None)
        fields.update(Length=end - start, Lyric=tlq.clean_lyric(note["lyric"]), NoteNum=int(note["tone"]))
        block(fields)
        previous = end
    rest(int(round(info.get("length", 0.0) * tps)) - previous)
    header = "\n".join("\n".join(["[#" + s["#"] + "]"] + s["lines"]) for s in info["header"])
    if "[#SETTING]" not in header:
        header = UST_HEADER.format(tempo=tempo)
    encoding = "utf-8" if info["encoding"] == "utf-8-sig" else info["encoding"]
    Path(path).write_text(header + "\n" + "\n".join(blocks) + "\n[#TRACKEND]\n", encoding=encoding, errors="replace")


def _ustx_note(curve):
    points = ([{"x": 0, "y": 0, "shape": "io"}, {"x": 30, "y": 0, "shape": "io"}] if curve else
              [{"x": -40, "y": 0, "shape": "io"}, {"x": 40, "y": 0, "shape": "io"}])
    return {"position": 0, "duration": 0, "tone": 60, "lyric": "", "pitch": {"data": points, "snap_first": not curve},
            "vibrato": {"length": 0, "period": 175, "depth": 25, "in": 20, "out": 20, "shift": 0, "drift": 0,
                        "vol_link": 0},
            "phoneme_expressions": [], "phoneme_overrides": []}


def write_ustx(path, notes, info, pitd=None):
    """Put the notes into the vocal's part (several parts become one); pitd: new (xs, ys) or None to keep."""
    import yaml
    data, tempos, index = info["data"], info["tempos"], info["index"]
    parts = data.setdefault("voice_parts", [])
    mine = [p for p in parts if p.get("track_no", 0) == index]
    if not mine:
        mine = [{"duration": 0, "name": "Vocal", "comment": "", "track_no": index, "position": int(info["origin"]),
                 "notes": [], "curves": []}]
        parts.append(mine[0])
    part, base = mine[0], mine[0].get("position", 0)
    for extra in mine[1:]:                      # curves of the other parts move into the first one
        shift = extra.get("position", 0) - base
        for c in extra.get("curves") or []:
            same = next((d for d in part.setdefault("curves", []) if d.get("abbr") == c.get("abbr")), None)
            if same is None:
                same = {"xs": [], "ys": [], "abbr": c.get("abbr")}
                part["curves"].append(same)
            points = sorted(list(zip(same.get("xs") or [], same.get("ys") or []))
                            + [(x + shift, y) for x, y in zip(c.get("xs") or [], c.get("ys") or [])])
            same["xs"], same["ys"] = [int(x) for x, _ in points], [int(y) for _, y in points]
        parts.remove(extra)
    has_curve = any(c.get("abbr") == "pitd" and c.get("xs") for c in part.get("curves") or []) or bool(pitd and pitd[0])
    origin_sec = float(tempos.sec(info["origin"]))
    out, previous_end = [], -10 ** 9
    for note in notes:
        start = max(int(round(float(tempos.tick(note["start"] + origin_sec)))) - base, previous_end)
        end = max(int(round(float(tempos.tick(note["end"] + origin_sec)))) - base, start + MIN_TICKS)
        previous_end = end
        entry = dict(note.get("ustx") or _ustx_note(has_curve))
        entry.update(position=int(start), duration=int(end - start), tone=int(note["tone"]), lyric=note["lyric"])
        out.append(entry)
    part["notes"] = out
    bar = TPQ * 4
    part["duration"] = int(max(part.get("duration", 0), ((max(previous_end, 0) + bar) // bar + 1) * bar))
    if pitd is not None:
        others = [c for c in part.get("curves") or [] if c.get("abbr") != "pitd"]
        part["curves"] = others + ([{"xs": pitd[0], "ys": pitd[1], "abbr": "pitd"}] if pitd[0] else [])
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=None, width=100000)
    Path(path).write_text(text, encoding="utf-8")


def write_tlpx(path, info, track_name, notes, lines, main=False):
    project, tempos = info["project"], info["tempos"]
    tracks = project.setdefault("tracks", [])
    track = info["track"] if info["track"] is not None else next(
        (t for t in tracks if t.get("name") == track_name), None)
    if track is None:                            # a vocal layer the project does not have yet
        first = next((t for t in tracks if _midi_parts(t)), None)
        model = _midi_parts(first)[0] if first else {}
        part = {"type": "midi", "name": track_name, "pos": float(info["origin"]), "dur": 0.0, "gain": 0.0,
                "pitchManualMode": False, "voice": dict(model.get("voice") or {"type": "", "id": ""}),
                "properties": dict(model.get("properties") or {}), "notes": [], "pitch": [], "vibratos": [],
                "automations": {}}
        track = tlq._track(track_name, "Purple", [part])
        vocal_count = sum(1 for t in tracks if _midi_parts(t))
        tracks.insert(vocal_count, track)
    parts = _midi_parts(track)
    part, base = parts[0], parts[0].get("pos", 0.0)
    for extra in parts[1:]:
        track["parts"].remove(extra)
    origin_sec = float(tempos.sec(info["origin"]))
    out, previous_end = [], -10 ** 9
    for note in notes:
        if is_breath(note):
            continue
        start = max(int(round(float(tempos.tick(note["start"] + origin_sec)) - base)), previous_end)
        end = max(int(round(float(tempos.tick(note["end"] + origin_sec)) - base)), start + MIN_TICKS)
        previous_end = end
        entry = dict(note.get("tlpx") or {"pos": 0.0, "dur": 0.0, "pitch": 60, "lyric": "", "pronunciation": "",
                                          "properties": {}})
        lyric = tlq.clean_lyric(note["lyric"])
        if entry.get("lyric") != lyric:
            entry["pronunciation"] = ""
        entry.update(pos=float(start), dur=float(end - start), pitch=int(note["tone"]), lyric=lyric)
        out.append(entry)
    tlq.close_tiny_gaps(out)                     # or TuneLab Q asks about them when it opens the file
    part["notes"] = out
    # Drawn pitch must meet the undrawn stretches without a jump (TuneLab Q switches within a frame).
    part["pitch"], _ = tlq.settle_joints(lines, out, TPQ * tempos.bpm / 60.0)
    part["pitchManualMode"] = bool(lines) or bool(part.get("pitchManualMode"))
    bar = TPQ * 4
    part["dur"] = float(max(part.get("dur", 0.0), ((max(previous_end, 0) + bar) // bar + 1) * bar))
    tlq.write_project(path, project)


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------

def cover_name(folder):
    state = mc.read_state(folder)
    if state.get("name"):
        return state["name"]
    projects = sorted(folder.glob("*.tlpx")) or sorted(folder.glob("*.ustx"))
    return projects[0].stem if projects else folder.name


def vocal_files(folder, name):
    """[(key, track name, {'ust','ustx','tlpx': path})] for the vocals this cover has files for."""
    out = []
    for key, suffix, track in VOCALS:
        files = {"ust": folder / f"{name}{suffix}.ust", "ustx": folder / f"{name}{suffix}.ustx",
                 "tlpx": folder / f"{name}.tlpx"}
        if key == "main" or files["ust"].exists() or files["ustx"].exists():
            out.append((key, track, files))
    return out


def apply(folder, explicit=None, prefer=None, quiet=False):
    """Copy the edits from the newest of a vocal's .ust / .ustx / .tlpx into the other two. Returns files written."""
    name = cover_name(folder)
    vocals = vocal_files(folder, name)
    written = []
    # Decide every vocal's source before anything is written (writing changes the files' times).
    plan = []
    for key, track, files in vocals:
        present = {kind: path for kind, path in files.items() if path.exists()}
        if explicit is not None:
            match = [kind for kind, path in present.items() if path.resolve() == explicit.resolve()]
            if not match:
                continue
            source = match[0]
        elif prefer:
            source = prefer if prefer in present else None
        else:
            source = max(present, key=lambda kind: present[kind].stat().st_mtime) if present else None
        if source:
            plan.append((key, track, present, source))
    if explicit is not None and not plan:
        say(f"{explicit.name} is not one of this cover's .ust / .ustx / .tlpx files.")
        return []
    tempo = 120.0
    tlpx_path = folder / f"{name}.tlpx"
    if tlpx_path.exists():
        tempo = TempoMap([(t.get("pos", 0), t.get("bpm", 120)) for t in
                          tlq.read_tlpx(tlpx_path).get("tempos") or []]).bpm
    made, compared = mc.read_state(folder).get("pitch") or {}, []
    for key, track, present, source in plan:
        main = key == "main"
        read = {}
        for kind, path in present.items():
            if kind == "ust":
                read[kind] = read_ust(path)
            elif kind == "ustx":
                read[kind] = read_ustx(path, track)
            else:
                read[kind] = read_tlpx(path, track, main=main)
        if source == "tlpx" and read["tlpx"][1]["track"] is None:
            continue                              # the project has no such track: nothing to copy from it
        compared.append(key)

        def as_made(kind, marks=made.get(key) or {}, read=read):
            """Whether a file still holds the pitch these tools wrote into it (so: none drawn by hand)."""
            return kind in marks and marks[kind] == pitch_mark(kind, read[kind][1])
        # Two files that both hold what they were given differ only the way the generator makes them.
        src_notes, src_info = read[source]
        if source == "ustx":
            src_dev = deviation_from_curve(src_info["curve"], src_notes)
        elif source == "tlpx":
            src_dev = deviation_from_lines(src_info["lines"], src_notes)
        else:
            src_dev = None                         # a .ust has no pitch curve
        report = []
        for kind in [k for k in KINDS if k in read and k != source]:
            notes, info = read[kind]
            breaths = kind != "tlpx" and source != "tlpx"
            if kind == "tlpx" and info["track"] is None and not src_notes:
                continue
            merged, counts = merge(notes, src_notes, tempo, breaths, kind)
            if kind == "tlpx":
                old_dev = deviation_from_lines(info["lines"], notes)
                dev = src_dev or old_dev
                pitch = src_dev is not None and not (as_made(source) and as_made(kind)) \
                    and pitch_differs(src_dev, old_dev, src_notes)
            elif kind == "ustx":
                old_dev = deviation_from_curve(info["curve"], notes)
                pitch = src_dev is not None and not (as_made(source) and as_made(kind)) \
                    and pitch_differs(src_dev, old_dev, src_notes)
            else:
                pitch = False
            if not any(counts.values()) and not pitch and not (kind == "tlpx" and info["track"] is None):
                continue
            path = present[kind]
            backup(path)
            if kind == "ust":
                write_ust(path, merged, info)
            elif kind == "ustx":
                curve = None
                if src_dev is not None:
                    curve = pitd_curve(merged, src_dev, info["tempos"], info["origin"],
                                       _ustx_base(info))
                write_ustx(path, merged, info, curve)
            else:
                parts = _midi_parts(info["track"])
                base = parts[0].get("pos", 0.0) if parts else float(info["origin"])
                lines = tlpx_lines(merged, dev, info["tempos"], info["origin"], base)
                write_tlpx(path, info, track if info["track"] is None else info["track"].get("name", track),
                           merged, lines, main=main)
            what = ", ".join(f"{v} {k}" for k, v in counts.items() if v) or "pitch only"
            report.append(f"{path.name} ({what})")
            written.append(path)
        label = {"main": "Main vocal", "backing": "Backing vocal", "lead": "Extra lead"}[key]
        if report:
            say(f"{label}: copied the changes from {present[source].name} into " + "; ".join(report) + ".")
        elif not quiet:
            say(f"{label}: no changes - {present[source].name} (saved last) matches the other files.")
    if written:
        say("The old versions are in backup\\. If the project is open in TuneLab Q or OpenUTAU, load it again "
            "there with File > Open - the editors do not notice the file changed.")
    if compared:
        remember_pitch(folder, only=compared)     # what the files hold now is what was last copied between them
    return written


def _ustx_base(info):
    parts = [p for p in info["data"].get("voice_parts") or [] if p.get("track_no", 0) == info["index"]]
    return parts[0].get("position", 0) if parts else info["origin"]


def edit(kind, folder, vocal=None):
    name = cover_name(folder)
    vocals = vocal_files(folder, name)
    if kind != "tlpx" and len(vocals) > 1 and not vocal:
        say("Which voice?")
        for number, (key, track, files) in enumerate(vocals, 1):
            say(f"  {number}  {track}  ({files[kind].name})")
        answer = ask("Number [1]: ", "1")
        vocal = vocals[int(answer) - 1][0] if answer.isdigit() and 1 <= int(answer) <= len(vocals) else "main"
    files = next((f for k, _, f in vocals if k == (vocal or "main")), vocals[0][2])
    path = files[kind]
    if not path.exists():
        say(f"There is no {path.name} in {folder} - make the project first (step1_make_project.bat).")
        return 1
    if kind == "tlpx":
        exe = tlq.find_tunelab_exe()
        if path.name.lower() in mc.tunelab_title().lower():
            say(f"It is open in TuneLab Q already - switch to TuneLab Q:\n    {path}\n"
                "Change notes, lyrics or pitch, save with Ctrl+S, then export there and run step5_mix.bat.")
            return 0
        say(f"Opening in TuneLab Q:\n    {path}\n"
            "TuneLab Q holds one project at a time - save the one open there first if you changed it.\n"
            "Change notes, lyrics or pitch, then save with Ctrl+S. Then either export there and run step5_mix.bat,\n"
            "or run step4_render.bat first (it waits for the export and mixes).")
        if exe:
            subprocess.Popen([str(exe), str(path)], cwd=str(Path(exe).parent))
        else:
            say("TuneLab Q was not found - open the file with File > Open.")
        return 0
    if kind == "ustx":
        exe = mc.find_openutau()
        say(f"Opening in OpenUTAU:\n    {path}\n"
            "Change notes, lyrics or pitch, then save with Ctrl+S. Then:\n"
            "  - to render in TuneLab Q: run step3_apply_edits.bat, then step4_render.bat\n"
            "  - to render in OpenUTAU: File > Export Audio > Export Wav Files, then step5_mix.bat")
        if exe:
            subprocess.Popen([str(exe), str(path)], cwd=str(Path(exe).parent))
        else:
            say("OpenUTAU was not found - open the file with File > Open.")
        return 0
    say(f"Opening in Notepad:\n    {path}\n"
        "Each note is a block like [#0012] with Length (480 = one beat), Lyric (R = rest) and NoteNum\n"
        "(60 = middle C, +1 = a semitone up). Change what you like, save and close Notepad -\n"
        "the changes are then copied into the .ustx and the TuneLab Q project.")
    before = path.stat().st_mtime
    subprocess.run(["notepad.exe", str(path)])
    if path.stat().st_mtime == before:
        say("The file was not changed.")
        return 0
    apply(folder, explicit=path)
    say("Next: step4_render.bat (render in the editor and mix).")
    return 0


def render(folder, app=None):
    state = mc.read_state(folder)
    if not state:
        say(f"No cover.json in {folder} - make the project with step1_make_project.bat first.")
        return 1
    name = cover_name(folder)
    if app:
        state["app"] = app
        state["project"] = str(folder / f"{name}{'.tlpx' if app == 'tunelab' else '.ustx'}")
    if not Path(state["project"]).exists():
        say(f"The project {state['project']} is missing.")
        return 1
    apply(folder, quiet=True)                    # edits made in another file since: render them too
    state["pitch"] = mc.read_state(folder).get("pitch") or {}      # (it notes there what the files hold now)
    since = time.time()
    for line in mc.open_project(state["app"], state["project"]):
        say(line)
    state["opened_at"] = since
    mc.write_state(folder, state)
    try:
        vocals = mc.wait_for_export(folder, since, state)
    except KeyboardInterrupt:
        say("\nStopped waiting. Export in the editor and run step5_mix.bat to mix.")
        return 0
    result = mc.mix(state, vocals)
    say(f"\nDone! Your cover:\n    {result}")
    return 0


LAYER_NAMES = [track for _, _, track in VOCALS[1:]]


def make_layers(folder, state, name):
    """Make the second voices of a cover that has none yet (no new download, the main vocal stays)."""
    import types
    import diffsingerGenbasedoffvocals as gen
    args = types.SimpleNamespace(layers="on", model="turbo", language=state.get("language"), device=None,
                                 steps=state.get("steps"), voice_range=state.get("voice_range"))
    return mc.add_layers(gen, args, folder, name, {"analysed_vocal": state["analysed_vocal"]})


def switch_layers(folder, on):
    """Turn a cover's second voices (Backing vocal, Extra lead) on or off - kept in the project either way."""
    state = mc.read_state(folder)
    name = cover_name(folder)
    tlpx = folder / f"{name}.tlpx"
    if not state or not tlpx.exists():
        say(f"{folder.name}: no cover.json / TuneLab Q project here - nothing to switch.")
        return 1
    def layer_tracks(project):
        return [t for t in project.get("tracks", []) if t.get("name") in LAYER_NAMES and _midi_parts(t)]
    project = tlq.read_tlpx(tlpx)
    tracks = layer_tracks(project)
    if on and not tracks:
        say(f"{folder.name} has no second voices yet.")
        if not ask("  Make them now from its vocals (a few minutes; the main vocal stays as it is)? [Y/n]: ",
                   "y").lower().startswith("y"):
            return 0
        if not make_layers(folder, state, name):
            say("  No second voice was found in this song - it stays one vocal track.")
            state["layers"] = []
            mc.write_state(folder, state)
            return 0
        state["pitch"] = dict(state.get("pitch") or {}, **pitch_marks(folder, name, only=("backing", "lead")))
        project = tlq.read_tlpx(tlpx)
        tracks = layer_tracks(project)
    if not tracks:
        say(f"{folder.name}: it has only the main vocal - nothing to turn off.")
        return 0
    backup(tlpx)
    for track in tracks:
        track["mute"] = not on
        track["exportEnabled"] = on
        track["exportChannels"] = 1 if on else 2
    tlq.write_project(tlpx, project)
    state["layers"] = [t["name"] for t in tracks] if on else []
    mc.write_state(folder, state)
    names = ", ".join(t["name"] for t in tracks)
    say(f"{folder.name}: second voices {'ON' if on else 'OFF'} ({names}"
        + (" - muted and left out of the export and the mix; layers_on.bat brings them back)." if not on else
           " - rendered, exported and mixed with the main vocal).")
        + "\n  If the project is open in TuneLab Q, load it again there with File > Open; then export again.")
    return 0


def layers(on, folder_arg):
    """Without a cover: set the default for new covers (layers.txt), then offer to switch one made earlier."""
    if folder_arg:
        folder = mc.choose_cover(folder_arg)
        return switch_layers(folder, on) if folder else 1
    (HERE / "layers.txt").write_text(("on" if on else "off") + "\n", encoding="utf-8")
    say(f"New covers: second voices (harmonies, humming, talking on tracks of their own) are now "
        f"{'ON' if on else 'OFF'}.  (layers.txt; make_cover.bat --layers on/off overrides it once)")
    folder = mc.choose_cover(None, prompt=f"\nTurn them {'on' if on else 'off'} in a cover made earlier too? "
                                           "Its number, or Enter for none:")
    return switch_layers(folder, on) if folder else 0


def mix(folder, vocals, extra):
    state = mc.read_state(folder)
    if not state:
        say(f"No cover.json in {folder}. To mix any two files use:\n"
            "    step5_mix.bat --vocal VOCAL.wav --backing INSTRUMENTAL.wav --out MIX.wav --mp3")
        return 1
    vocals = [Path(v).resolve() for v in vocals] or mc.latest_export(folder, state)
    if not vocals:
        say(f"Nothing exported yet in {folder / 'Export'}. Export the vocal in the editor first "
            "(or run step4_render.bat).")
        return 1
    say("Mixing " + ", ".join(v.name for v in vocals) + " with the instrumental.")
    share = mc.unrendered_share(vocals[0], state["analysed_vocal"], state["reference_offset"] - state["offset"])
    if share > 0.15:
        say(f"  {share:.0%} of the singing is silent in {vocals[0].name} - the editor had not rendered "
            "everything when it was exported.")
        if not ask("  Mix it anyway?  y/N: ", "n").lower().startswith("y"):
            return 1
    result = mc.mix(state, vocals, extra)
    say(f"\nDone! Your cover:\n    {result}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        say(__doc__)
        return 0
    step, rest = argv[0], argv[1:]
    if step == "mix" and "--vocal" in rest and "--backing" in rest:
        return subprocess.run([sys.executable, str(HERE / "mix_cover.py")] + rest).returncode
    if step == "layers":
        if not rest or rest[0] not in ("on", "off"):
            say("cover_steps.py layers on|off [COVER]")
            return 1
        return layers(rest[0] == "on", next((r for r in rest[1:] if r.strip()), None))
    parser = argparse.ArgumentParser(prog=f"cover_steps.py {step}")
    if step == "edit":
        parser.add_argument("kind", choices=("tlpx", "ustx", "ust"))
    parser.add_argument("targets", nargs="*", help="cover folder or a file in it (and for mix: vocal files)")
    parser.add_argument("--vocal", choices=("main", "backing", "lead"))
    parser.add_argument("--from", dest="source", choices=KINDS)
    parser.add_argument("--app", choices=("tunelab", "openutau"))
    parser.add_argument("--vocal-gain")
    parser.add_argument("--reverb")
    parser.add_argument("--no-ride", action="store_true")
    parser.add_argument("--no-timing", action="store_true")
    args = parser.parse_args(rest)
    if step not in ("edit", "apply", "render", "mix"):
        say(f"Unknown step '{step}'.\n" + __doc__)
        return 1
    targets = [t for t in args.targets if t.strip()]
    wavs = [t for t in targets if t.lower().endswith(".wav")]
    places = [t for t in targets if t not in wavs]
    folder = mc.choose_cover(places[0] if places else (str(Path(wavs[0]).parent) if wavs and step != "mix" else None))
    if folder is None:
        return 1
    if step == "edit":
        return edit(args.kind, folder, args.vocal)
    if step == "apply":
        explicit = None
        if places and Path(places[0].strip('"')).suffix.lower() in (".ust", ".ustx", ".tlpx"):
            explicit = Path(places[0].strip('"')).resolve()
        apply(folder, explicit=explicit, prefer=args.source)
        return 0
    if step == "render":
        return render(folder, args.app)
    extra = []
    if args.vocal_gain:
        extra += ["--vocal-gain", args.vocal_gain]
    if args.reverb:
        extra += ["--reverb", args.reverb]
    extra += ["--no-ride"] * args.no_ride + ["--no-timing"] * args.no_timing
    return mix(folder, wavs, extra)


if __name__ == "__main__":
    sys.exit(main())
