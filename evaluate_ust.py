#!/usr/bin/env python3
"""Score how well a UST follows the vocal it was made from.

    python evaluate_ust.py --audio vocals.mp3 first.ust second.ust

Uses the pitch track of the audio as the reference and reports, per UST:
  coverage    - share of sung audio that has a note under it
  pitch match - share of that covered audio within 0.75 semitone of the note
  in silence  - share of note time where nobody is singing
  onset error - median distance from a phrase's first note to the voicing onset
  micro-rests - rests shorter than 120 ms between notes (cause choppy renders)
"""

import argparse
import sys
from pathlib import Path

import numpy as np

import diffsingerGenbasedoffvocals as gen


def read_ust(path):
    tempo, notes, cur = 120.0, [], {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("[#"):
            if "Length" in cur:
                notes.append(cur)
            cur = {}
        elif "=" in line:
            k, v = line.split("=", 1)
            if k == "Tempo" and not notes and "Length" not in cur:
                tempo = float(v)
            cur[k] = v
    if "Length" in cur:
        notes.append(cur)
    out, tick = [], 0
    for n in notes:
        length = int(float(n["Length"]))
        start, end = tick * 60 / (480 * tempo), (tick + length) * 60 / (480 * tempo)
        tick += length
        if n.get("Lyric", "R") not in ("R", "r", "", "AP", "SP"):
            out.append((start, end, int(n.get("NoteNum", 60))))
    return out


def score(notes, midi, sung):
    n = len(sung)
    tone = np.full(n, np.nan)
    for s, e, t in notes:
        tone[int(round(s / gen.FRAME_SEC)):int(round(e / gen.FRAME_SEC))] = t
    covered = np.isfinite(tone)
    both = covered & sung
    starts = np.array([s for s, _, _ in notes])
    region_starts = np.array([s * gen.FRAME_SEC for s, _ in gen.runs_of(sung)])
    phrase_first = [s for i, (s, _, _) in enumerate(notes) if i == 0 or s - notes[i - 1][1] > 0.12]
    onset_err = [np.min(np.abs(region_starts - s)) for s in phrase_first] if len(region_starts) else [0]
    gaps = starts[1:] - np.array([e for _, e, _ in notes])[:-1]
    return {
        "notes": len(notes),
        "coverage %": 100 * both.sum() / max(1, sung.sum()),
        "pitch match %": 100 * (np.abs(midi[both] - tone[both]) <= 0.75).mean() if both.any() else 0,
        "in silence %": 100 * (covered & ~sung).sum() / max(1, covered.sum()),
        "onset error ms": 1000 * float(np.median(onset_err)),
        "micro-rests": int(((gaps > 0.002) & (gaps < 0.12)).sum()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio", required=True)
    p.add_argument("ust", nargs="+")
    args = p.parse_args()
    y, sr, decode_path = gen.load_audio(Path(args.audio))
    midi, sung, _, _ = gen.extract_pitch(y, sr, decode_path)
    rows = [(Path(u).name, score(read_ust(u), midi, sung)) for u in args.ust]
    keys = list(rows[0][1])
    print(f"{'':28}" + "".join(f"{name[:22]:>24}" for name, _ in rows))
    for k in keys:
        print(f"{k:28}" + "".join(f"{r[k]:>24.1f}" for _, r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
