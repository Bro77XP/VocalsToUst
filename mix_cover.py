#!/usr/bin/env python3
"""Mix a rendered cover vocal with a backing track.

    python mix_cover.py --vocal cover_vocal.wav --backing instrumental.wav --out cover_mix.wav

The dry vocal that OpenUTAU exports gets what a vocal normally gets in a mix:
a low cut, gentle compression and a little plate reverb. If you also pass the
original vocal (on the same timeline as the cover) and the full original song,
the cover is balanced against the backing the way the original vocal was, its
loudness follows the original performance phrase by phrase (a chant sung in
the background comes down and gets more reverb, as in the original), and a
cover voice that comes in a few hundredths of a second early or late is moved
into place:

    python mix_cover.py --vocal cover_vocal.wav --backing instrumental.wav \
        --reference-vocal vocals_synced.wav --reference-song song.wav --out cover_mix.wav

--mp3 also writes an MP3 next to the WAV (needs ffmpeg).

--out-vocal FILE and --out-backing FILE also write the two halves of the mix on their own: the
cover's vocals as they are in the mix (every vocal track, with the reverb) without the backing,
and the backing without the vocals. Both keep the level they have in the mix, so the two played
together are the mix again.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.signal
import soundfile as sf
import librosa

import diffsingerGenbasedoffvocals as gen

RATE = 44100
CEILING = 10 ** (-1.0 / 20.0)  # the loudest moment of the mix: -1 dBFS
RIDE_UP = 5.0                 # the cover may get this many dB louder where the original is louder ...
RIDE_DOWN = 14.0              # ... and this many dB quieter where the original is far quieter (background singing)


def load(path, mono=False):
    """Audio as float32 (channels, samples) at RATE."""
    try:
        data, sr = sf.read(str(path), always_2d=True, dtype="float32")
        data = data.T
    except Exception:
        y, sr, _ = gen.load_audio(Path(path))
        data = y[None]
    if sr != RATE:
        data = librosa.resample(data, orig_sr=sr, target_sr=RATE, axis=-1)
    if mono:
        return data.mean(axis=0)
    return data if data.shape[0] == 2 else np.repeat(data[:1], 2, axis=0)


def envelope_db(y, window=0.4):
    """Loudness (dB) of a mono signal, one value per 10 ms."""
    hop = RATE // 100
    size = int(window * RATE)
    energy = scipy.signal.fftconvolve(y.astype(np.float64) ** 2, np.ones(size) / size, mode="same")[::hop]
    return 10 * np.log10(np.maximum(energy, 1e-12))


def active_rms(y):
    """RMS over the moments the signal is actually sounding."""
    env = envelope_db(y, 0.05)
    hop = RATE // 100
    mask = np.repeat(env > np.percentile(env, 95) - 30.0, hop)[:len(y)]
    return float(np.sqrt(np.mean(y[:len(mask)][mask] ** 2))) if mask.any() else 1e-6


def compress(y, threshold_db=-20.0, ratio=3.0, attack=0.005, release=0.12):
    """Feed-forward compressor on a mono signal (levels relative to its own peak).

    The level is followed in 1 ms blocks (fast attack, slow release), which is
    plenty for a vocal and keeps this quick without compiled code.
    """
    block = RATE // 1000
    peak = np.max(np.abs(y)) + 1e-9
    usable = (len(y) // block) * block
    level = np.abs(y[:usable]).reshape(-1, block).max(axis=1) / peak
    rate = RATE / block
    a_att, a_rel = float(np.exp(-1.0 / (attack * rate))), float(np.exp(-1.0 / (release * rate)))
    env = np.empty(len(level))
    state = 0.0
    for i, x in enumerate(level.tolist()):
        coeff = a_att if x > state else a_rel
        state = coeff * state + (1.0 - coeff) * x
        env[i] = state
    env_db = 20 * np.log10(np.maximum(env, 1e-6))
    gain_db = -np.maximum(0.0, env_db - threshold_db) * (1.0 - 1.0 / ratio)
    centers = (np.arange(len(env)) + 0.5) * block
    gain = np.interp(np.arange(len(y)), centers, gain_db)
    return y * 10 ** (gain / 20.0)


def plate_reverb(y, seconds=1.5, predelay=0.025, seed=1):
    """Stereo reverb tail: filtered noise with an exponential decay as impulse response."""
    out = []
    sos = scipy.signal.butter(2, [300, 7000], btype="band", fs=RATE, output="sos")
    for channel in (0, 1):
        rng = np.random.default_rng(seed + channel)
        n = int(seconds * 1.4 * RATE)
        t = np.arange(n) / RATE
        ir = rng.standard_normal(n) * 10 ** (-3.0 * t / seconds)       # -60 dB after `seconds`
        ir[:int(0.004 * RATE)] *= np.linspace(0.0, 1.0, int(0.004 * RATE))
        ir = scipy.signal.sosfilt(sos, ir)
        ir = np.concatenate([np.zeros(int(predelay * RATE)), ir])
        ir /= np.sqrt(np.sum(ir ** 2))
        out.append(scipy.signal.fftconvolve(y, ir)[:len(y) + n])
    return np.stack(out).astype(np.float32)


def original_balance(song, vocal, backing):
    """Least-squares gains (a, b) with |song| ~ a|vocal| + b|backing| in 16 frequency bands."""
    def bands(y):
        spec = np.abs(librosa.stft(y, n_fft=2048, hop_length=1024))
        edges = np.unique(np.geomspace(4, spec.shape[0] - 1, 17).astype(int))
        return np.stack([spec[a:b].mean(axis=0) for a, b in zip(edges, edges[1:])])
    n = min(len(song), len(vocal), len(backing))
    s, v, i = bands(song[:n]).ravel(), bands(vocal[:n]).ravel(), bands(backing[:n]).ravel()
    matrix = np.array([[v @ v, v @ i], [v @ i, i @ i]])
    a, b = np.linalg.solve(matrix + 1e-9 * np.eye(2), np.array([v @ s, i @ s]))
    return float(max(a, 0.0)), float(max(b, 1e-3))


def voice_lead(cover_path, reference_path, shift=0.0):
    """Seconds the cover's voice runs ahead of the original's (negative = behind), or None.

    A synthesized voice tends to start its notes a little before the singer did. This lines
    up the two voiced/unvoiced patterns; `shift` is where the reference file starts on the
    cover file's timeline. None when the two do not line up clearly.
    """
    def voiced(path):
        y, sr, decode_path = gen.load_audio(Path(path))
        return np.asarray(gen.extract_pitch(y, sr, decode_path)[1], dtype=float)

    cover, reference = voiced(cover_path), voiced(reference_path)
    frames = int(round(shift / gen.FRAME_SEC))
    reference = np.concatenate([np.zeros(max(0, frames)), reference[max(0, -frames):]])
    n = min(len(cover), len(reference))
    reach = int(round(0.15 / gen.FRAME_SEC))
    if n < 20 * reach:
        return None
    a, b = reference[:n] - reference[:n].mean(), cover[:n] - cover[:n].mean()
    scores = np.array([float(a[max(0, -lag):n - max(0, lag)] @ b[max(0, lag):n - max(0, -lag)])
                       for lag in range(-reach, reach + 1)]) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    k = int(np.argmax(scores))
    if scores[k] < 0.5 or k in (0, len(scores) - 1):
        return None
    left, top, right = scores[k - 1:k + 2]
    k += 0.5 * (left - right) / (left - 2 * top + right - 1e-12)          # peak between two frames
    return -(k - reach) * gen.FRAME_SEC


def place(y, offset_seconds, length):
    """Put (channels, samples) audio at offset_seconds on a timeline of `length` samples."""
    out = np.zeros((y.shape[0], length), dtype=np.float32)
    at = int(round(offset_seconds * RATE))
    src = y[:, max(0, -at):]
    at = max(0, at)
    src = src[:, :max(0, length - at)]
    out[:, at:at + src.shape[1]] = src
    return out


def alone_gain(scale, *parts):
    """The gain to write parts of the mix with on their own: `scale`, the gain they have in the mix.

    Less only if one of them would clip with it: where the parts cancel each other, one alone
    is louder than all of them together. Then all come down by the same amount.
    """
    peak = scale * max(float(np.max(np.abs(part))) for part in parts)
    return scale if peak <= 1.0 else scale * CEILING / peak


def write(path, audio, ffmpeg=None):
    """Write (channels, samples) audio as a 16-bit WAV - and, given ffmpeg, as an MP3 next to it."""
    path = Path(path)
    sf.write(str(path), audio.T, RATE, subtype="PCM_16")
    print(f"Wrote {path} ({audio.shape[1] / RATE:.1f}s).")
    if ffmpeg:
        mp3 = path.with_suffix(".mp3")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(path), "-b:a", "320k", str(mp3)], check=True)
        print(f"Wrote {mp3}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vocal", required=True, action="append",
                        help="rendered cover vocal (vocals only); give it again for each further vocal track "
                             "(second voices) - the first one is the main vocal")
    parser.add_argument("--backing", required=True, help="instrumental / backing track")
    parser.add_argument("--out", required=True, help="output WAV")
    parser.add_argument("--out-vocal", metavar="FILE",
                        help="also write the vocals alone as they are in the mix (WAV; with the backing "
                             "of --out-backing they are the mix)")
    parser.add_argument("--out-backing", metavar="FILE", help="also write the backing alone as it is in the mix (WAV)")
    parser.add_argument("--offset", type=float, default=0.0,
                        help="seconds from the start of the backing file to the start of the vocal file")
    parser.add_argument("--reference-vocal", help="original vocal on the same timeline as the cover vocal")
    parser.add_argument("--reference-offset", type=float, default=None,
                        help="seconds from the start of the backing file to the start of the reference vocal "
                             "(default: the same as --offset)")
    parser.add_argument("--reference-song", help="full original song (to copy its vocal/backing balance)")
    parser.add_argument("--vocal-gain", type=float, default=0.0, help="extra vocal level in dB")
    parser.add_argument("--reverb", type=float, default=-15.0, help="reverb level in dB relative to the vocal")
    parser.add_argument("--no-ride", action="store_true",
                        help="do not make the cover's loudness follow the original vocal's")
    parser.add_argument("--no-timing", action="store_true",
                        help="do not move the cover vocal when it runs slightly ahead of / behind the original")
    parser.add_argument("--mp3", action="store_true", help="also write an MP3")
    args = parser.parse_args(argv)

    layers = [load(path, mono=True) for path in args.vocal]
    vocal = np.zeros(max(len(v) for v in layers), dtype=np.float32)
    for layer in layers:                                   # every vocal track on the same timeline
        vocal[:len(layer)] += layer
    if len(layers) > 1:
        print(f"{len(layers)} vocal tracks: the main vocal and {len(layers) - 1} second voice(s).")
    if args.reference_vocal and not args.no_timing:
        shift = 0.0 if args.reference_offset is None else args.reference_offset - args.offset
        try:
            lead = voice_lead(args.vocal[0], args.reference_vocal, shift)
        except Exception as exc:
            print(f"Timing check skipped ({type(exc).__name__}: {exc}).")
            lead = None
        if lead is not None and 0.008 <= abs(lead) <= 0.08:
            move = int(round(abs(lead) * RATE))
            vocal = np.concatenate([np.zeros(move, dtype=vocal.dtype), vocal]) if lead > 0 else vocal[move:]
            print(f"Timing: the cover's voice came in {abs(lead) * 1000:.0f} ms "
                  f"{'before' if lead > 0 else 'after'} the original's - moved to match.")
    backing = load(args.backing)
    length = max(backing.shape[1], int(round(args.offset * RATE)) + len(vocal))
    print(f"Vocal {len(vocal) / RATE:.1f}s, backing {backing.shape[1] / RATE:.1f}s.")

    # Vocal chain: low cut -> loudness ride -> compression.
    sos = scipy.signal.butter(2, 90, btype="high", fs=RATE, output="sos")
    vocal = scipy.signal.sosfiltfilt(sos, vocal).astype(np.float32)
    reference = load(args.reference_vocal, mono=True) if args.reference_vocal else None
    if reference is not None and args.reference_offset is not None and args.reference_offset != args.offset:
        # Move the reference onto the cover vocal's timeline.
        shift = args.reference_offset - args.offset
        reference = place(reference[None], shift, max(len(vocal), len(reference) + int(round(shift * RATE))))[0]
    gain = np.zeros(len(vocal), dtype=np.float32)       # the loudness ride in dB, per sample
    if reference is not None and not args.no_ride:
        n = min(len(vocal), len(reference))
        cover_env, ref_env = envelope_db(vocal[:n]), envelope_db(reference[:n])
        singing = cover_env > np.percentile(cover_env, 95) - 30
        both = singing & (ref_env > np.percentile(ref_env, 95) - 30)
        if both.sum() > 100:
            # The synthesized voice sings everything at one level. Where the original is
            # louder it may gain up to RIDE_UP dB; where the original is far quieter - a
            # chant in the background, a whispered line - it comes down by up to RIDE_DOWN.
            difference = ref_env - cover_env
            difference -= np.median(difference[both])
            ride = np.clip(difference, -RIDE_DOWN, RIDE_UP)
            # Only the moments the cover sings count; rests take the level of the nearest
            # singing, so a quiet passage does not pull the start of the next one down.
            index, moments = np.flatnonzero(singing), np.arange(len(ride))
            nearest = index[np.clip(np.searchsorted(index, moments), 0, len(index) - 1)]
            before = index[np.clip(np.searchsorted(index, moments) - 1, 0, len(index) - 1)]
            nearest = np.where(np.abs(before - moments) < np.abs(nearest - moments), before, nearest)
            ride = ride[nearest]
            ride = scipy.signal.fftconvolve(np.pad(ride, 50, mode="edge"), np.ones(100) / 100, mode="same")[50:-50]
            gain = np.interp(np.arange(len(vocal)), np.arange(len(ride)) * (RATE // 100), ride).astype(np.float32)
            vocal = vocal * 10 ** (gain / 20.0)
            print(f"Loudness ride: follows the original from -{RIDE_DOWN:.0f} to +{RIDE_UP:.0f} dB "
                  f"(used range {ride[singing].min():+.1f}..{ride[singing].max():+.1f} dB; "
                  f"{np.count_nonzero(ride[singing] < -8.0) / 100:.0f}s of background singing brought down).")
    vocal = compress(vocal).astype(np.float32)

    # Balance.
    backing_gain, target = 1.0, None
    if reference is not None and args.reference_song:
        song = load(args.reference_song, mono=True)
        backing_mono = backing.mean(axis=0)
        small = lambda y: librosa.resample(y, orig_sr=RATE, target_sr=gen.SYNC_SR)
        backing_in_song, c1 = gen.find_offset(small(song), small(backing_mono))
        if c1 >= gen.SYNC_CLEAR:
            start = int(round(backing_in_song * RATE))
            song_part = song[max(0, start):]
            ref_on_backing = place(reference[None], args.offset, backing.shape[1])[0]
            a, b = original_balance(song_part, ref_on_backing[max(0, -start):], backing_mono[max(0, -start):])
            if a > 0:
                target = (a / b) * active_rms(reference)
                print(f"Original mix: vocal x{a:.2f}, backing x{b:.2f} -> cover vocal matched to the same balance.")
    if target is None:
        target = active_rms(backing.mean(axis=0)) * 1.1
        print("No reference mix: vocal set slightly above the backing's level.")
    vocal *= (target / active_rms(vocal)) * 10 ** (args.vocal_gain / 20.0)

    # Singing that was brought far down is background singing: it stands further back in
    # the room, so more of it goes to the reverb (up to 8 dB more from -6 dB down).
    send = vocal * 10 ** (np.clip(-gain[:len(vocal)] - 6.0, 0.0, 8.0) / 20.0)
    wet = plate_reverb(send) * 10 ** (args.reverb / 20.0)
    dry = np.repeat(vocal[None], 2, axis=0)
    length = max(length, int(round(args.offset * RATE)) + wet.shape[1])
    backing, dry, wet = place(backing * backing_gain, 0.0, length), place(dry, args.offset, length), place(wet, args.offset, length)
    mix = backing + dry + wet

    scale = CEILING / max(float(np.max(np.abs(mix))), 1e-9)
    ffmpeg = shutil.which("ffmpeg") if args.mp3 else None
    if args.mp3 and ffmpeg is None:
        print("ffmpeg not found; skipped the MP3.")
    write(args.out, mix * scale, ffmpeg)

    # The two halves of the mix on their own, at the level they have in it: played together they are the mix.
    parts = [(path, part) for path, part in ((args.out_vocal, dry + wet), (args.out_backing, backing)) if path]
    if parts:
        gain = alone_gain(scale, *(part for _, part in parts))
        if gain < scale:
            print(f"On its own, a part is louder than the mix at its loudest: the separate files are "
                  f"{20 * np.log10(scale / gain):.1f} dB lower than in the mix.")
        for path, part in parts:
            write(path, part * gain, ffmpeg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
