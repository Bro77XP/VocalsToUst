"""Convert a whole project between TuneLab Q (.tlpx) and OpenUTAU (.ustx), either way.

    tlpx_to_ustx.bat  SONG.tlpx       ->  SONG.ustx next to it
    ustx_to_tlpx.bat  SONG.ustx       ->  SONG.tlpx next to it

    python project_convert.py FILE.tlpx|FILE.ustx ... [--out PATH] [--singer ID] [--voice ID] [--keep-breaths]

Unlike step3_apply_edits.bat (which copies the edits of one voice between the three files of a
cover), this turns any project into the other editor's format as a whole: every track, with
its volume, pan, mute and colour; every vocal part with its notes and lyrics; the drawn pitch;
the tempo and time signature; and the audio tracks (instrumental, reference vocal).

Pitch: TuneLab Q draws absolute pitch lines, OpenUTAU a PITD curve on top of the notes. A drawn
line becomes the matching PITD and back again. Notes nobody drew pitch for keep being sung with
the editor's own pitch model (in OpenUTAU: a short slide into the note, and vibrato on long notes).

Voices: the TuneLab Q voice id becomes the OpenUTAU singer of the same name. A voice that is not
installed in the other editor is replaced by one that is (it says which); --singer (to OpenUTAU)
and --voice (to TuneLab Q) choose one for every track.

Breath notes (AP) are left out of a .tlpx, as the generator does (some voices in TuneLab Q sing
them as a loud tone); --keep-breaths keeps them. Note expressions other than pitch (OpenUTAU
curves such as DYN, TuneLab Q automations) do not travel; it says when a project had some.

An existing file of the same name is first copied to backup\\ next to it.
"""
import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cover_steps as cs           # noqa: E402
import tunelab_project as tlq      # noqa: E402

TPQ = cs.TPQ
PHONEMIZER = "OpenUtau.Core.DiffSinger.DiffSingerEnglishPhonemizer"
VIBRATO_MIN_SECONDS = 0.6          # undrawn notes at least this long get OpenUTAU's vibrato
EXPORT_SAMPLE_RATE, EXPORT_BIT_DEPTH = tlq.EXPORT_SAMPLE_RATE, tlq.EXPORT_BIT_DEPTH


def say(text=""):
    print(text, flush=True)


def _key(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def pick_voice(wanted, installed, chosen=None, fallback=None):
    """(voice id to use, note or None). chosen: forced by the user; fallback: when nothing matches."""
    if chosen:
        return chosen, None
    if not wanted:
        return (fallback or (installed[0] if installed else "")), None
    if not installed or wanted in installed:
        return wanted, None
    same = [v for v in installed if _key(v) == _key(wanted)]
    if same:
        return same[0], None
    use = fallback if fallback in installed else installed[0]
    return use, f"voice '{wanted}' is not installed there - sung by '{use}' instead"


OPENUTAU_COLORS = {"Pink": (0xF0, 0x62, 0x92), "Red": (0xEF, 0x53, 0x50), "Orange": (0xFF, 0x98, 0x00),
                   "Yellow": (0xFB, 0xC0, 0x2D), "Light Green": (0x8B, 0xC3, 0x4A), "Green": (0x4C, 0xAF, 0x50),
                   "Light Blue": (0x29, 0xB6, 0xF6), "Blue": (0x42, 0x82, 0xF4), "Purple": (0x9C, 0x27, 0xB0)}


def openutau_color(color):
    """OpenUTAU knows its track colours by name: a TuneLab Q colour such as '#E5DB73' becomes the nearest."""
    text = str(color or "Blue")
    match = re.fullmatch(r"#?([0-9a-fA-F]{6})", text)
    if not match:
        return next((name for name in OPENUTAU_COLORS if _key(name) == _key(text)), "Blue")
    rgb = [int(match.group(1)[i:i + 2], 16) for i in (0, 2, 4)]
    return min(OPENUTAU_COLORS, key=lambda name: sum((a - b) ** 2 for a, b in zip(rgb, OPENUTAU_COLORS[name])))


def openutau_singers():
    """{id: colours} of the DiffSinger singers installed in OpenUTAU."""
    try:
        import diffsingerGenbasedoffvocals as gen
        return {s["id"]: s.get("colors") or [] for s in gen.find_diffsinger_singers()}
    except Exception:              # the generator's own imports are missing: no singer list
        return {}


def _backup(path):
    path = Path(path)
    if path.exists():
        return tlq.backup_project(path)
    return None


def _relative(path, folder):
    try:
        return os.path.relpath(Path(path).resolve(), Path(folder).resolve())
    except ValueError:             # another drive
        return str(Path(path).resolve())


def _audio_ms(path):
    try:
        return round(tlq._audio_seconds(path) * 1000.0, 3)
    except Exception:
        return None


def _lines_to_seconds(part, tempos):
    base, out = part.get("pos", 0.0), []
    for line in part.get("pitch") or []:
        points = [(float(tempos.sec(base + line[i])), float(line[i + 1])) for i in range(0, len(line) - 1, 2)]
        if len(points) >= 2:
            out.append(points)
    return out


# ---------------------------------------------------------------------------
# TuneLab Q -> OpenUTAU
# ---------------------------------------------------------------------------

def _ustx_note(position, duration, tone, lyric, drawn, long_enough):
    if drawn:          # the movement is all in PITD
        pitch = {"data": [{"x": 0, "y": 0, "shape": "io"}, {"x": 30, "y": 0, "shape": "io"}], "snap_first": False}
    else:              # OpenUTAU's own: a short slide in from the note before
        pitch = {"data": [{"x": -40, "y": 0, "shape": "io"}, {"x": 40, "y": 0, "shape": "io"}], "snap_first": True}
    return {"position": int(position), "duration": int(duration), "tone": int(tone), "lyric": lyric,
            "pitch": pitch,
            "vibrato": {"length": 0 if drawn or not long_enough else 65, "period": 175, "depth": 25, "in": 20,
                        "out": 20, "shift": 0, "drift": 0, "vol_link": 0},
            "phoneme_expressions": [], "phoneme_overrides": []}


def tlpx_to_ustx(source, target=None, singer=None):
    """Write the TuneLab Q project `source` as an OpenUTAU project. Returns (target path, notes)."""
    import yaml
    source = Path(source)
    target = Path(target) if target else source.with_suffix(".ustx")
    project = tlq.read_tlpx(source)
    tempo_list = [(t.get("pos", 0.0), t.get("bpm", 120.0)) for t in project.get("tempos") or []] or [(0, 120.0)]
    tempos = cs.TempoMap(tempo_list)
    singers = openutau_singers()
    installed = sorted(singers)
    voices = [p.get("voice", {}).get("id") for t in project.get("tracks") or [] for p in cs._midi_parts(t)]
    usual = next((v for v in voices if v in installed), None)
    notes_out, tracks, voice_parts, wave_parts = [], [], [], []
    skipped = {"automations": 0, "vibratos": 0, "missing audio": 0}
    for number, track in enumerate(project.get("tracks") or []):
        midi = cs._midi_parts(track)
        audio = [p for p in track.get("parts") or [] if p.get("type") == "audio"]
        entry = {}
        if midi:
            wanted = (midi[0].get("voice") or {}).get("id")
            use, note = pick_voice(wanted, installed, singer, usual)
            if note:
                notes_out.append(f"{track.get('name')}: {note}")
            entry = {"singer": use, "phonemizer": PHONEMIZER, "renderer_settings": {"renderer": "DIFFSINGER"}}
        else:
            entry = {"phonemizer": "OpenUtau.Core.DefaultPhonemizer"}
        entry.update({"track_name": str(track.get("name") or f"Track {number + 1}"),
                      "track_color": openutau_color(track.get("color")),
                      "mute": bool(track.get("mute")), "solo": bool(track.get("solo")),
                      "volume": round(float(np.clip(track.get("gain", 0.0), -24.0, 12.0)), 3),
                      "pan": round(float(np.clip(track.get("pan", 0.0), -1.0, 1.0)) * 100.0, 1)})
        if midi and singers.get(entry.get("singer")):
            entry["voice_color_names"] = list(singers[entry["singer"]])
        tracks.append(entry)
        for part in midi:
            base = float(part.get("pos", 0.0))
            skipped["automations"] += bool(part.get("automations"))
            skipped["vibratos"] += len(part.get("vibratos") or [])
            raw = sorted(part.get("notes") or [], key=lambda n: n.get("pos", 0.0))
            sung = [{"start": float(tempos.sec(base + n.get("pos", 0.0))),
                     "end": float(tempos.sec(base + n.get("pos", 0.0) + n.get("dur", 0.0))),
                     "tone": int(n.get("pitch", 60)), "lyric": str(n.get("lyric", ""))} for n in raw]
            lines = _lines_to_seconds(part, tempos)
            dev = cs.deviation_from_lines(lines, sung) if lines else (lambda s: np.full(np.shape(s), np.nan))
            notes, previous_end = [], -10 ** 9
            for n, s in zip(raw, sung):
                position = max(int(round(n.get("pos", 0.0))), previous_end)
                end = max(int(round(n.get("pos", 0.0) + n.get("dur", 0.0))), position + cs.MIN_TICKS)
                previous_end = end
                inside = np.linspace(s["start"], s["end"], 9)[1:-1]
                drawn = bool(np.mean(np.isfinite(dev(inside))) >= 0.5) if lines else False
                notes.append(_ustx_note(position, end - position, s["tone"], s["lyric"], drawn,
                                        s["end"] - s["start"] >= VIBRATO_MIN_SECONDS))
            curves = []
            if lines:
                xs, ys = cs.pitd_curve(sung, dev, tempos, 0, base)
                if xs:
                    curves.append({"xs": xs, "ys": ys, "abbr": "pitd"})
            bar = TPQ * 4
            duration = int(round(part.get("dur", 0.0)))
            if previous_end > duration:      # notes past the part's end: it grows to hold them
                duration = ((previous_end + bar) // bar + 1) * bar
            voice_parts.append({"duration": int(duration), "name": str(part.get("name") or "Vocal"), "comment": "",
                                "track_no": number, "position": int(round(base)), "notes": notes, "curves": curves})
        for part in audio:
            found = tlq._audio_file(str(part.get("path", "")), source) or str(part.get("path", ""))
            if not Path(found).is_file():
                skipped["missing audio"] += 1
            wave = {"name": str(part.get("name") or Path(found).name), "comment": "", "track_no": number,
                    "position": int(round(part.get("pos", 0.0))), "relative_path": _relative(found, target.parent)}
            ms = _audio_ms(found) if Path(found).is_file() else None
            if ms:
                wave["file_duration_ms"] = ms
            wave_parts.append(wave)
    signatures = [{"bar_position": int(s.get("barIndex", 0)), "beat_per_bar": int(s.get("numerator", 4)),
                   "beat_unit": int(s.get("denominator", 4))} for s in project.get("timeSignatures") or []] \
        or [{"bar_position": 0, "beat_per_bar": 4, "beat_unit": 4}]
    data = {"name": target.stem, "comment": f"Converted from {source.name} by project_convert.py",
            "output_dir": "Vocal", "cache_dir": "UCache", "ustx_version": "0.6",
            "bpm": float(tempo_list[0][1]), "beat_per_bar": signatures[0]["beat_per_bar"],
            "beat_unit": signatures[0]["beat_unit"], "expressions": {}, "key": 0,
            "time_signatures": signatures,
            "tempos": [{"position": int(round(p)), "bpm": float(b)} for p, b in tempo_list],
            "tracks": tracks, "voice_parts": voice_parts, "wave_parts": wave_parts}
    if skipped["automations"]:
        notes_out.append(f"{skipped['automations']} part(s) had TuneLab Q automations - those stay behind")
    if skipped["vibratos"]:
        notes_out.append(f"{skipped['vibratos']} TuneLab Q vibrato(s) stay behind (OpenUTAU's own is used)")
    if skipped["missing audio"]:
        notes_out.append(f"{skipped['missing audio']} audio file(s) were not found - OpenUTAU will ask for them")
    _backup(target)
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=None, width=100000)
    target.write_text(text, encoding="utf-8")
    return target, notes_out


# ---------------------------------------------------------------------------
# OpenUTAU -> TuneLab Q
# ---------------------------------------------------------------------------

def ustx_to_tlpx(source, target=None, voice=None, keep_breaths=False):
    """Write the OpenUTAU project `source` as a TuneLab Q project. Returns (target path, notes)."""
    import yaml
    source = Path(source)
    target = Path(target) if target else source.with_suffix(".tlpx")
    data = yaml.safe_load(source.read_text(encoding="utf-8-sig")) or {}
    tempo_list = [(t.get("position", 0), t.get("bpm", 120)) for t in data.get("tempos") or []] \
        or [(0, data.get("bpm", 120))]
    tempos = cs.TempoMap(tempo_list)
    installed = tlq.find_tunelab_voices()
    singers = [t.get("singer") for t in data.get("tracks") or [] if t.get("singer")]
    usual = next((s for s in singers if s in installed), None)
    notes_out, tracks = [], []
    skipped = {"curves": set(), "breaths": 0}
    parts_by_track = {}
    for part in data.get("voice_parts") or []:
        parts_by_track.setdefault(part.get("track_no", 0), []).append(("midi", part))
    for part in data.get("wave_parts") or []:
        parts_by_track.setdefault(part.get("track_no", 0), []).append(("audio", part))
    for number, track in enumerate(data.get("tracks") or []):
        parts = []
        use = None
        if any(kind == "midi" for kind, _ in parts_by_track.get(number, [])):
            use, note = pick_voice(track.get("singer"), installed, voice, usual)
            if note:
                notes_out.append(f"{track.get('track_name')}: {note}")
        for kind, part in parts_by_track.get(number, []):
            base = float(part.get("position", 0))
            if kind == "audio":
                path = part.get("relative_path") or part.get("file_path") or part.get("name") or ""
                found = Path(path) if os.path.isabs(path) else (source.parent / path)
                found = Path(os.path.normpath(str(found)))
                length = (_audio_ms(found) or part.get("file_duration_ms") or 0.0) / 1000.0
                dur = float(tempos.tick(tempos.sec(base) + length) - base) if length else 0.0
                parts.append({"type": "audio", "name": str(part.get("name") or found.name), "pos": base,
                              "dur": float(round(dur)), "gain": 0.0,
                              # named from the project, as TuneLab Q saves it: no folder of this PC (tlq.forget_folder)
                              "path": tlq._project_relative(found, target.resolve()) or str(found)})
                continue
            raw = sorted(part.get("notes") or [], key=lambda n: n.get("position", 0))
            sung = [{"start": float(tempos.sec(base + n.get("position", 0))),
                     "end": float(tempos.sec(base + n.get("position", 0) + n.get("duration", 0))),
                     "tone": int(n.get("tone", 60)), "lyric": str(n.get("lyric", ""))} for n in raw]
            curve = []
            for c in part.get("curves") or []:
                if c.get("abbr") == "pitd":
                    curve += [(float(tempos.sec(base + x)), y / 100.0) for x, y in zip(c.get("xs") or [],
                                                                                     c.get("ys") or [])]
                elif c.get("xs"):
                    skipped["curves"].add(str(c.get("abbr")).upper())
            curve.sort()
            if not keep_breaths:
                skipped["breaths"] += sum(cs.is_breath(n) for n in sung)
                sung = [n for n in sung if not cs.is_breath(n)]
            notes, previous_end = [], -10 ** 9
            for s in sung:
                position = max(int(round(float(tempos.tick(s["start"])) - base)), previous_end)
                end = max(int(round(float(tempos.tick(s["end"])) - base)), position + cs.MIN_TICKS)
                previous_end = end
                notes.append({"pos": float(position), "dur": float(end - position), "pitch": s["tone"],
                              "lyric": tlq.clean_lyric(s["lyric"]), "pronunciation": "", "properties": {}})
            tlq.close_tiny_gaps(notes)
            lines = []
            if curve:
                dev = cs.deviation_from_curve(curve, sung)
                lines = cs.tlpx_lines(sung, dev, tempos, 0, base)
            lines, _ = tlq.settle_joints(lines, notes, TPQ * tempos.bpm / 60.0)
            bar = TPQ * 4
            dur = float(part.get("duration", 0))
            if previous_end > dur:
                dur = float(((previous_end + bar) // bar + 1) * bar)
            parts.append({"type": "midi", "name": str(part.get("name") or "Vocal"), "pos": base, "dur": dur,
                          "gain": 0.0, "pitchManualMode": bool(lines),
                          "voice": {"type": "DiffSinger" if use else "", "id": use or ""}, "properties": {},
                          "notes": notes, "pitch": lines, "vibratos": [], "automations": {}})
        vocal = any(p["type"] == "midi" for p in parts)
        entry = tlq._track(str(track.get("track_name") or f"Track {number + 1}"),
                           str(track.get("track_color") or "Blue"), parts, mute=bool(track.get("mute")),
                           export=vocal, gain=float(track.get("volume", 0.0)))
        entry["pan"] = float(np.clip(float(track.get("pan", 0.0)) / 100.0, -1.0, 1.0))
        entry["solo"] = bool(track.get("solo"))
        tracks.append(entry)
    project = {
        "version": 0,
        "tempos": [{"pos": float(p), "bpm": float(b)} for p, b in tempo_list],
        "timeSignatures": [{"barIndex": int(s.get("bar_position", 0)), "numerator": int(s.get("beat_per_bar", 4)),
                            "denominator": int(s.get("beat_unit", 4))} for s in data.get("time_signatures") or []]
        or [{"barIndex": 0, "numerator": int(data.get("beat_per_bar", 4)),
             "denominator": int(data.get("beat_unit", 4))}],
        "tracks": tracks,
        "exportConfig": {"exportPath": "", "fileName": target.stem + "_vocal",      # set when it is opened (tlq.follow_folder)
                         "sampleRate": EXPORT_SAMPLE_RATE, "bitDepth": EXPORT_BIT_DEPTH,
                         "masterExportEnabled": False, "masterExportChannels": 2},
    }
    if skipped["breaths"]:
        notes_out.append(f"{skipped['breaths']} breath note(s) (AP) left out (--keep-breaths keeps them)")
    if skipped["curves"]:
        notes_out.append("OpenUTAU curves that stay behind: " + ", ".join(sorted(skipped["curves"])))
    _backup(target)
    tlq.write_project(target, project)
    return target, notes_out


def convert(path, out=None, singer=None, voice=None, keep_breaths=False):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".tlpx":
        return tlpx_to_ustx(path, out, singer)
    if suffix == ".ustx":
        return ustx_to_tlpx(path, out, voice, keep_breaths)
    raise ValueError(f"{path.name}: give a .tlpx or a .ustx file")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="project_convert.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help=".tlpx or .ustx files")
    parser.add_argument("--out", help="where to write (one input file only); default: next to it")
    parser.add_argument("--to", choices=("ustx", "tlpx"), help="only take files that convert to this format")
    parser.add_argument("--singer", help="OpenUTAU singer for every vocal track (to .ustx)")
    parser.add_argument("--voice", help="TuneLab Q voice for every vocal track (to .tlpx)")
    parser.add_argument("--keep-breaths", action="store_true", help="keep breath notes (AP) in a .tlpx")
    args = parser.parse_args(argv)
    files = [f.strip().strip('"') for f in args.files if f.strip()]
    wanted = {"ustx": ".tlpx", "tlpx": ".ustx"}.get(args.to)
    if not files:
        kind = wanted or ".tlpx / .ustx"
        files = [input(f"Drag the {kind} file here and press Enter: ").strip().strip('"')]
        files = [f for f in files if f]
    if not files:
        return 1
    if args.out and len(files) > 1:
        say("--out takes one input file.")
        return 1
    failed = 0
    for name in files:
        path = Path(name)
        if wanted and path.suffix.lower() != wanted:
            say(f"{path.name}: not a {wanted} file - skipped.")
            failed += 1
            continue
        if not path.is_file():
            say(f"{name}: no such file.")
            failed += 1
            continue
        try:
            target, notes = convert(path, args.out, args.singer, args.voice, args.keep_breaths)
        except (ValueError, OSError) as exc:
            say(f"{path.name}: {exc}")
            failed += 1
            continue
        say(f"{path.name}  ->  {target}")
        for note in notes:
            say(f"  - {note}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
