"""Split a vocal recording into the lead voice and the voices around it.

    python vocal_layers.py vocals.wav [out_folder]

A song's vocals are often several voices at once: the lead, and harmonies, humming,
ad-libs or someone talking underneath. One pitch track cannot follow two voices, so the
cover would only ever sing one of them. A "karaoke" separation model (UVR-MDX-NET
Karaoke 2, run with onnxruntime) splits the vocals into

    lead.wav     the lead voice
    backing.wav  everything sung or spoken around it

and each becomes its own vocal track in the cover. The model belongs in
models/uvr/UVR_MDXNET_KARA_2.onnx (from the UVR model repository,
https://github.com/TRvlvr/model_repo/releases - all_public_uvr_models).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "uvr" / "UVR_MDXNET_KARA_2.onnx"
RATE = 44100
N_FFT = 5120          # the model's STFT (UVR settings for this model: 5120 / hop 1024 / 2048 bins / 256 frames)
HOP = 1024
COMPENSATE = 1.035    # UVR's level correction for this model's output
LAYER_VERSION = 1     # bump when the split changes, so cached layers are made again


def available():
    """True when the separation model and onnxruntime are installed."""
    if not MODEL.exists():
        return False
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def gpu_wanted():
    """True when this PC chose its graphics card (device.txt or VOCALSTOUST_DEVICE says cuda / xpu / gpu)."""
    import os
    choice = os.environ.get("VOCALSTOUST_DEVICE")
    if not choice:
        try:
            choice = (HERE / "device.txt").read_text(encoding="utf-8-sig").split()[0]
        except (OSError, IndexError, ValueError):
            choice = "cpu"
    return choice.strip().lower() in ("cuda", "xpu", "gpu")


GPU_FAILED = False             # the graphics card failed once: the CPU runs the model from then on


def _gpu_failed(exc):
    global GPU_FAILED
    GPU_FAILED = True
    first = (str(exc).strip().splitlines() or [type(exc).__name__])[0][:200]
    print(f"  The graphics card failed in the vocal-layer model ({first}) - going on with the CPU.")


def _session(cpu_only=False):
    """The model on the graphics card where this PC chose it and onnxruntime can (DirectML or CUDA), else the CPU."""
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.log_severity_level = 3
    providers = ["CPUExecutionProvider"]
    if gpu_wanted() and not GPU_FAILED and not cpu_only:
        available = ort.get_available_providers()
        gpu = next((p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in available), None)
        if gpu:
            providers.insert(0, gpu)
            if gpu == "DmlExecutionProvider":         # what DirectML needs
                options.enable_mem_pattern = False
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    try:
        return ort.InferenceSession(str(MODEL), options, providers=providers)
    except Exception as exc:
        if len(providers) == 1:                 # the CPU cannot load it either: the file itself is bad
            first = (str(exc).strip().splitlines() or [type(exc).__name__])[0][:200]
            raise RuntimeError(f"the model {MODEL.name} could not be loaded ({first}). If its download was cut "
                               f"off, delete {MODEL} and run setup.bat again") from exc
        _gpu_failed(exc)
        options = ort.SessionOptions()
        options.log_severity_level = 3
        return ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])


def model_output(y, n_fft=N_FFT, session=None, progress=None):
    """Run the model over a (2, samples) float32 signal at 44.1 kHz; returns its output (2, samples).

    The song is cut into chunks of 255 hops; each chunk is padded by half an FFT on both
    sides and only its middle is kept, as the original MDX-Net code does.
    """
    import torch
    session = session or _session()
    name = session.get_inputs()[0].name
    _, _, dim_f, dim_t = session.get_inputs()[0].shape
    n_bins = n_fft // 2 + 1
    chunk = HOP * (dim_t - 1)
    trim = n_fft // 2
    step = chunk - 2 * trim
    n = y.shape[1]
    pad = (-n) % step
    padded = np.concatenate([np.zeros((2, trim), np.float32), y.astype(np.float32),
                             np.zeros((2, pad + trim), np.float32)], axis=1)
    window = torch.hann_window(n_fft, periodic=True)
    pieces = []
    starts = range(0, n + pad, step)
    for k, i in enumerate(starts):
        part = torch.from_numpy(padded[:, i:i + chunk].copy())
        spec = torch.stft(part, n_fft=n_fft, hop_length=HOP, window=window, center=True, return_complex=True)
        x = torch.view_as_real(spec).permute(0, 3, 1, 2).reshape(4, n_bins, dim_t)[:, :dim_f]
        try:
            out = session.run(None, {name: x.numpy()[None]})[0][0]
        except Exception as exc:                 # the graphics card failed: the CPU goes on from this chunk
            if session.get_providers()[0] == "CPUExecutionProvider":
                raise
            _gpu_failed(exc)
            session = _session(cpu_only=True)
            out = session.run(None, {name: x.numpy()[None]})[0][0]
        full = np.zeros((4, n_bins, dim_t), np.float32)
        full[:, :dim_f] = out
        z = torch.view_as_complex(torch.from_numpy(full).reshape(2, 2, n_bins, dim_t).permute(0, 2, 3, 1).contiguous())
        wave = torch.istft(z, n_fft=n_fft, hop_length=HOP, window=window, center=True, length=chunk).numpy()
        pieces.append(wave[:, trim:chunk - trim])
        if progress:
            progress(k + 1, len(starts))
    return np.concatenate(pieces, axis=1)[:, :n] * COMPENSATE


def load_stereo(path):
    """(2, samples) float32 at 44.1 kHz."""
    import librosa
    import soundfile as sf
    try:
        data, sr = sf.read(str(path), always_2d=True, dtype="float32")
        data = data.T
    except Exception:
        data, sr = librosa.load(str(path), sr=None, mono=False)
        data = np.atleast_2d(data).astype(np.float32)
    if sr != RATE:
        data = librosa.resample(data, orig_sr=sr, target_sr=RATE, axis=-1)
    if data.shape[0] == 1:
        data = np.repeat(data, 2, axis=0)
    return data[:2].astype(np.float32)


def split(vocals_path, out_dir, use_cache=True):
    """Write <out_dir>/lead.wav and <out_dir>/backing.wav. Returns (lead path, backing path)."""
    import soundfile as sf
    out_dir = Path(out_dir)
    lead, backing = out_dir / "lead.wav", out_dir / "backing.wav"
    stamp = out_dir / "made_from.txt"
    source = Path(vocals_path).resolve()
    note = f"{source}|{source.stat().st_mtime:.0f}|{LAYER_VERSION}"
    if use_cache and lead.exists() and backing.exists() and stamp.exists() \
            and stamp.read_text(encoding="utf-8").strip() == note:
        return lead, backing
    out_dir.mkdir(parents=True, exist_ok=True)
    y = load_stereo(source)
    print(f"Splitting the vocals into lead and backing voices ({y.shape[1] / RATE:.0f}s of audio) ...", flush=True)
    other = model_output(y)                   # the model's own output: what is not the lead voice
    sf.write(str(backing), other.T, RATE, subtype="FLOAT")
    sf.write(str(lead), (y - other).T, RATE, subtype="FLOAT")
    stamp.write_text(note, encoding="utf-8")
    return lead, backing


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0)
    if not available():
        print(f"Needs onnxruntime (pip install onnxruntime) and the model file {MODEL}.")
        sys.exit(1)
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(sys.argv[1]).resolve().parent / "layers"
    print("Wrote", *split(sys.argv[1], target, use_cache=False))
