#!/usr/bin/env python3
"""Measure how closely a rendered cover follows the original vocal.

    python compare_cover.py --original vocals.wav --cover cover_vocal.wav

Both files must share a timeline (the cover exported from the project that was
generated from that vocal file does). It reports:

  timing   - at every spot where the original voice starts (after a rest, a
             breath or an unvoiced consonant), how far away the cover's voice
             starts: early/late bias, typical distance, share within 30/60 ms
  voicing  - share of the original's sung time during which the cover also sings
  pitch    - where both sing: typical distance in cents, share within 50 cents

Several covers can be given to compare them side by side.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

import diffsingerGenbasedoffvocals as gen

MATCH_WINDOW = 0.15          # an onset counts as "the same onset" within this distance


def analyse(path):
    y, sr, decode_path = gen.load_audio(Path(path))
    midi, sung, _, _ = gen.extract_pitch(y, sr, decode_path)
    onsets = gen.voiced_onsets(y, sr, sung)
    return {"y": y, "sr": sr, "midi": midi, "sung": sung, "onsets": np.sort(onsets[np.isfinite(onsets)])}


def compare(original, cover, shift=0.0):
    """shift: seconds to add to cover times to put them on the original's timeline."""
    n = min(len(original["sung"]), len(cover["sung"]))
    frames = int(round(shift / gen.FRAME_SEC))

    def on_original_timeline(values, fill):
        out = np.full(n, fill, dtype=values.dtype)
        src = np.arange(n) - frames
        ok = (src >= 0) & (src < len(values))
        out[ok] = values[src[ok]]
        return out

    c_sung = on_original_timeline(cover["sung"], False)
    c_midi = on_original_timeline(cover["midi"], np.nan)
    o_sung, o_midi = original["sung"][:n], original["midi"][:n]

    diffs = []
    c_onsets = cover["onsets"] + shift
    for t in original["onsets"]:
        if len(c_onsets) == 0:
            break
        k = int(np.argmin(np.abs(c_onsets - t)))
        if abs(c_onsets[k] - t) <= MATCH_WINDOW:
            diffs.append(c_onsets[k] - t)
    diffs = np.array(diffs) * 1000.0

    both = o_sung & c_sung & np.isfinite(o_midi) & np.isfinite(c_midi)
    cents = (c_midi[both] - o_midi[both]) * 100.0
    octaves = 1200.0 * round(float(np.median(cents)) / 1200.0) if len(cents) else 0.0
    cents = cents - octaves                       # a cover transposed by octaves still "matches"
    result = {
        "onsets in original": len(original["onsets"]),
        "onsets matched %": 100.0 * len(diffs) / max(1, len(original["onsets"])),
        "timing bias ms (+ = late)": float(np.median(diffs)) if len(diffs) else float("nan"),
        "typical distance ms": float(np.median(np.abs(diffs))) if len(diffs) else float("nan"),
        "within 30 ms %": 100.0 * float(np.mean(np.abs(diffs) <= 30)) if len(diffs) else 0.0,
        "within 60 ms %": 100.0 * float(np.mean(np.abs(diffs) <= 60)) if len(diffs) else 0.0,
        "sung time covered %": 100.0 * np.count_nonzero(o_sung & c_sung) / max(1, np.count_nonzero(o_sung)),
        "cover sings in rests %": 100.0 * np.count_nonzero(c_sung & ~o_sung) / max(1, np.count_nonzero(c_sung)),
        "pitch distance cents": float(np.median(np.abs(cents))) if len(cents) else float("nan"),
        "pitch within 50 cents %": 100.0 * float(np.mean(np.abs(cents) <= 50)) if len(cents) else 0.0,
        "octave shift": octaves / 1200.0,
    }
    return result, diffs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--original", required=True, help="the vocal the cover was made from")
    parser.add_argument("--cover", required=True, nargs="+", help="rendered cover vocal(s), vocals only")
    parser.add_argument("--offset", type=float, default=None,
                        help="seconds the cover file starts after the original file (default: 0, "
                             "or detected automatically when the files clearly start at different times)")
    args = parser.parse_args()

    original = analyse(args.original)
    rows = []
    for path in args.cover:
        cover = analyse(path)
        shift = args.offset
        if shift is None:
            sr = gen.SYNC_SR
            a = gen.librosa.resample(original["y"], orig_sr=original["sr"], target_sr=sr)
            b = gen.librosa.resample(cover["y"], orig_sr=cover["sr"], target_sr=sr)
            found, confidence = gen.find_offset(a, b)
            shift = found if (abs(found) > 0.25 and confidence >= gen.SYNC_CLEAR) else 0.0
            if shift:
                print(f"{Path(path).name}: starts {shift:+.3f}s after the original file (match {confidence:.0f}); "
                      "compensated.")
        result, _ = compare(original, cover, shift)
        rows.append((Path(path).name, result))

    keys = list(rows[0][1])
    print(f"{'':28}" + "".join(f"{name[:24]:>26}" for name, _ in rows))
    for key in keys:
        print(f"{key:28}" + "".join(f"{r[key]:>26.1f}" for _, r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
