"""Set up the Python environment for this PC's graphics card (run by setup.bat with Python 3.12).

    python setup_env.py                 detect the graphics card and ask
    python setup_env.py nvidia|amd|intel|cpu
    python setup_env.py --check         only show what was found and what would be installed
    python setup_env.py --yes           take the suggested answers without asking

What is installed where:
    nvidia  PyTorch with CUDA (the build is picked from the driver's CUDA version)
    amd     PyTorch with ROCm for Windows (Radeon RX 7000 / 9000, Radeon AI PRO, Ryzen AI 300 / Max;
            needs AMD's graphics driver 26.2.2 or newer)
    intel   PyTorch for Intel GPUs (XPU: Arc A / B series, Core Ultra with Arc graphics)
    cpu     PyTorch for the CPU only
GPU setups also get onnxruntime-directml (the vocal-layer model on the graphics card); the CPU setup
gets plain onnxruntime. Everything else (Whisper, Demucs, librosa, ...) is the same everywhere.
torchaudio is never installed: Demucs 4.1 does not need it and no build of it matches every torch.

Using the graphics card stays a choice of each PC: at the end you are asked, and the answer is
written to device.txt (cuda / xpu / cpu). Without that file everything runs on the CPU.

The environment (venv) always runs on Python 3.12 - the Python setup.bat finds or installs; an
existing venv with another Python is made again with 3.12 (after asking).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REQUIRED_PYTHON = (3, 12)      # the venv is always made with this Python (AMD's PyTorch exists for it only)
TORCH_INDEX = "https://download.pytorch.org/whl/"
# AMD's ROCm for Windows wheels (https://rocm.docs.amd.com/projects/radeon-ryzen/ -> Install PyTorch via PIP).
# Newer releases move to a new folder: update these lines when AMD publishes one.
AMD_RELEASE = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/"
AMD_SDK = ["rocm_sdk_core-7.2.1-py3-none-win_amd64.whl", "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
           "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl", "rocm-7.2.1.tar.gz"]
AMD_TORCH = ["torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl"]
AMD_DRIVER = "26.2.2"
PACKAGES = ["openai-whisper", "librosa", "numpy", "scipy", "soundfile", "requests", "beautifulsoup4",
            "transformers", "cmudict", "yt-dlp", "demucs", "pyyaml"]
ONNX_FLAVOURS = ("onnxruntime", "onnxruntime-gpu", "onnxruntime-directml")
LAYER_MODEL = HERE / "models" / "uvr" / "UVR_MDXNET_KARA_2.onnx"
LAYER_MODEL_URL = ("https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/"
                   "UVR_MDXNET_KARA_2.onnx")
NAMES = {"nvidia": "NVIDIA (CUDA)", "amd": "AMD Radeon (ROCm)", "intel": "Intel Arc (XPU)", "cpu": "CPU only"}


def say(text=""):
    print(text, flush=True)


def ask(prompt, default, assume):
    if assume or not sys.stdin or not sys.stdin.isatty():
        say(f"{prompt}{default}")
        return default
    try:
        return input(prompt).strip() or default
    except EOFError:
        return default


# ---------------------------------------------------------------------------
# What is in this PC
# ---------------------------------------------------------------------------

def graphics_cards():
    """[(name, maker)] of the display adapters Windows knows."""
    script = ("Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + '|' + $_.AdapterCompatibility }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True,
                             timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    cards = []
    for line in out.splitlines():
        if "|" in line:
            name, maker = line.split("|", 1)
            if name.strip() and "basic display" not in name.lower() and "remote" not in name.lower():
                cards.append((name.strip(), maker.strip()))
    return cards


def nvidia_cuda_version():
    """The newest CUDA version the NVIDIA driver supports, as (major, minor), or None."""
    exe = shutil.which("nvidia-smi") or r"C:\Windows\System32\nvidia-smi.exe"
    try:
        out = subprocess.run([exe], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def kind_of(name):
    """'nvidia' / 'amd' / 'intel' plus whether its PyTorch build is likely to support this card."""
    low = name.lower()
    if "nvidia" in low or "geforce" in low or "quadro" in low or "rtx" in low:
        return "nvidia", True
    if "amd" in low or "radeon" in low:
        supported = bool(re.search(r"rx\s*[79]\d{3}|radeon\s+pro\s+w7|ai\s+pro|radeon\s*\(tm\)?\s*80[4-6]0s|"
                                   r"radeon\s+80[4-6]0s|radeon\s*\(tm\)?\s*8[6-9]0m|radeon\s+8[6-9]0m", low))
        return "amd", supported
    if "intel" in low:
        return "intel", "arc" in low
    return None, False


def suggest(cards, cuda):
    """The setup that fits best, and a sentence why."""
    found = [(kind_of(name), name) for name, _ in cards]
    for want in ("nvidia", "amd", "intel"):
        for (kind, supported), name in found:
            if kind != want:
                continue
            if kind == "nvidia" and (cuda is None or cuda < (11, 8)):
                return "cpu", f"{name}: its driver is too old for PyTorch's CUDA builds (update it, then run setup again)."
            if supported:
                return kind, f"{name} found."
    names = ", ".join(name for name, _ in cards) or "no graphics card"
    return "cpu", f"{names}: no graphics card PyTorch supports on Windows - the CPU does the work."


# ---------------------------------------------------------------------------
# The environment
# ---------------------------------------------------------------------------

def env_dir():
    """The environment the .bat files use: the shared one if this PC has it, else venv next to the scripts."""
    shared = Path(os.environ.get("USERPROFILE", str(Path.home()))) / ".venvs" / "vocalstoust"
    return shared if (shared / "Scripts" / "python.exe").exists() else HERE / "venv"


def env_python(folder):
    return folder / "Scripts" / "python.exe"


def run(command, check=True, quiet=False):
    say("  > " + " ".join(f'"{c}"' if " " in str(c) else str(c) for c in command))
    result = subprocess.run([str(c) for c in command], capture_output=quiet, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(f"command failed ({result.returncode})")
    return result


def python_version(python):
    try:
        out = subprocess.run([str(python), "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
                             capture_output=True, text=True, timeout=60).stdout.strip()
        return tuple(int(x) for x in out.split("."))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def installed_torch(python):
    """The installed torch version string (such as 2.14.1+cu126), or None."""
    out = subprocess.run([str(python), "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def torch_matches(version, kind):
    if not version:
        return False
    tag = version.split("+", 1)[1] if "+" in version else "cpu"
    return {"nvidia": tag.startswith("cu"), "amd": tag.startswith("rocm"), "intel": tag.startswith("xpu"),
            "cpu": tag == "cpu"}[kind]


def cuda_indexes(cuda):
    """PyTorch CUDA builds to try for a driver that supports CUDA `cuda`, best first."""
    if cuda is None:
        return []
    if cuda >= (13, 0):
        return ["cu130", "cu128", "cu126"]
    if cuda >= (12, 8):
        return ["cu128", "cu126"]
    if cuda >= (12, 0):
        return ["cu126", "cu124"]
    if cuda >= (11, 8):
        return ["cu118"]
    return []


def torch_plan(kind, cuda):
    """[(label, pip arguments)] to try in turn for PyTorch."""
    if kind == "nvidia":
        return [(f"CUDA build {tag}", ["torch", "--index-url", TORCH_INDEX + tag]) for tag in cuda_indexes(cuda)]
    if kind == "intel":
        return [("Intel GPU build (XPU)", ["torch", "--index-url", TORCH_INDEX + "xpu"])]
    if kind == "amd":
        return [("AMD ROCm build", ["--no-cache-dir"] + [AMD_RELEASE + w for w in AMD_SDK],
                 ["--no-cache-dir"] + [AMD_RELEASE + w for w in AMD_TORCH])]
    return [("CPU build", ["torch", "--index-url", TORCH_INDEX + "cpu"])]


def install_torch(python, kind, cuda):
    """Install the right PyTorch build. Returns the kind that ended up installed."""
    current = installed_torch(python)
    if torch_matches(current, kind):
        say(f"  PyTorch {current} is already the right build.")
        return kind
    if current:
        say(f"  Replacing PyTorch {current} with the {NAMES[kind]} build.")
        run([python, "-m", "pip", "uninstall", "-y", "torch", "torchvision", "torchaudio"], check=False)
    for label, *steps in torch_plan(kind, cuda):
        say(f"  Trying the {label} ...")
        try:
            for step in steps:
                run([python, "-m", "pip", "install"] + step)
            if installed_torch(python):
                return kind
        except RuntimeError:
            say(f"  The {label} did not install.")
    if kind != "cpu":
        say("  No PyTorch build for this graphics card could be installed - installing the CPU build instead.")
        return install_torch(python, "cpu", cuda)
    raise RuntimeError("PyTorch could not be installed")


def install_onnxruntime(python, kind):
    flavour = "onnxruntime" if kind == "cpu" else "onnxruntime-directml"
    run([python, "-m", "pip", "uninstall", "-y"] + [f for f in ONNX_FLAVOURS if f != flavour], check=False, quiet=True)
    if run([python, "-m", "pip", "install", flavour], check=False).returncode != 0 and flavour != "onnxruntime":
        say("  onnxruntime-directml did not install - using plain onnxruntime (the CPU).")
        run([python, "-m", "pip", "install", "onnxruntime"], check=False)


def check_gpu(python, kind):
    """(True if PyTorch really computes on the graphics card / False / None if PyTorch does not load, a line)."""
    code = ("import torch\n"
            "cuda = torch.cuda.is_available()\n"
            "xpu = hasattr(torch, 'xpu') and torch.xpu.is_available()\n"
            "dev, name = ('cuda' if cuda else 'xpu' if xpu else ''), ''\n"
            "if dev:\n"
            "    try:\n"
            "        torch.ones(256, 256, device=dev).matmul(torch.ones(256, 256, device=dev)).sum().item()\n"
            "        name = torch.cuda.get_device_name(0) if cuda else torch.xpu.get_device_name(0)\n"
            "    except Exception as exc:\n"
            "        dev, name = '', 'failed: ' + (str(exc).strip().splitlines() or ['?'])[0][:150]\n"
            "print(torch.__version__, dev, name, sep='|')\n")
    out = subprocess.run([str(python), "-c", code], capture_output=True, text=True)
    if out.returncode != 0:
        return None, "PyTorch did not load: " + (out.stderr.strip().splitlines() or ["?"])[-1]
    version, dev, name = (out.stdout.strip().split("|") + ["", "", ""])[:3]
    usable = dev == "cuda" if kind in ("nvidia", "amd") else dev == "xpu" if kind == "intel" else False
    if usable:
        return True, f"PyTorch {version} uses {name}"
    if name.startswith("failed: "):
        return False, f"PyTorch {version} cannot use the graphics card ({name[8:]}) - the CPU does the work"
    return False, f"PyTorch {version} runs on the CPU"


def download_layer_model(assume):
    if LAYER_MODEL.exists():
        return
    say("\nVocal layers (harmonies, humming, talking on tracks of their own) need the UVR-MDX-NET Karaoke 2\n"
        "model, about 50 MB, from the UVR model repository on GitHub.")
    if not ask("  Download it now? [y/N]: ", "n", assume).lower().startswith("y"):
        return
    LAYER_MODEL.parent.mkdir(parents=True, exist_ok=True)
    # Under another name until it is complete: a download that was cut off must not pass for the model.
    part = LAYER_MODEL.with_name(LAYER_MODEL.name + ".part")
    try:
        urllib.request.urlretrieve(LAYER_MODEL_URL, part)
        os.replace(part, LAYER_MODEL)
        say(f"  Saved {LAYER_MODEL}")
    except OSError as exc:
        say(f"  The download failed ({exc}); covers get one vocal track until the model is in models\\uvr\\.")
    finally:
        try:
            part.unlink()
        except OSError:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", nargs="?", choices=("auto", "nvidia", "amd", "intel", "cpu"), default="auto")
    parser.add_argument("--check", action="store_true", help="only show what was found and what would be installed")
    parser.add_argument("--yes", action="store_true", help="take the suggested answers without asking")
    args = parser.parse_args(argv)

    say(f"Python for the setup: {sys.version.split()[0]} ({sys.executable})")
    cards = graphics_cards()
    cuda = nvidia_cuda_version()
    say("Graphics cards: " + (", ".join(name for name, _ in cards) or "none found"))
    if cuda:
        say(f"NVIDIA driver supports CUDA up to {cuda[0]}.{cuda[1]}")
    best, why = suggest(cards, cuda)
    kind = args.kind
    if kind == "auto":
        say(f"\nSuggested: {NAMES[best]}  -  {why}")
        options = ["nvidia", "amd", "intel", "cpu"]
        menu = "  ".join(f"{i} = {NAMES[k]}" for i, k in enumerate(options, 1))
        answer = ask(f"Set up for  {menu}  [{options.index(best) + 1}]: ", str(options.index(best) + 1),
                     args.yes or args.check)
        kind = options[int(answer) - 1] if answer.isdigit() and 1 <= int(answer) <= 4 else best
    wanted = ".".join(map(str, REQUIRED_PYTHON))
    if sys.version_info[:2] != REQUIRED_PYTHON and not args.check:
        say(f"The setup needs Python {wanted} (this is {sys.version.split()[0]}) - run setup.bat, which finds or "
            "installs it.")
        return 1

    folder = env_dir()
    python = env_python(folder)
    have = python_version(python) if python.exists() else None
    say(f"\nSetting up for: {NAMES[kind]}\nEnvironment: {folder}")
    if args.check:
        if not python.exists():
            say(f"The environment does not exist yet - it would be made with Python {wanted}.")
        elif have != REQUIRED_PYTHON:
            say(f"The environment uses Python {'.'.join(map(str, have)) if have else '(broken)'} - it would be made "
                f"again with Python {wanted}.")
        else:
            say(f"The environment exists already (Python {wanted}, PyTorch {installed_torch(python) or 'not installed'}).")
        say("Would install PyTorch: " + " / then ".join(label for label, *_ in torch_plan(kind, cuda))
            + ("" if torch_plan(kind, cuda) else "(no CUDA build for this driver: the CPU build)"))
        for label, *steps in torch_plan(kind, cuda):
            for step in steps:
                say("    pip install " + " ".join(step))
        say("Then: pip install " + " ".join(PACKAGES))
        say("And:  pip install " + ("onnxruntime" if kind == "cpu" else "onnxruntime-directml"))
        return 0

    # The environment must run on the Python this setup is for: a venv made by an older installer with
    # another Python (or one whose Python was uninstalled) is made again.
    if python.exists() and have != REQUIRED_PYTHON:
        found = ".".join(map(str, have)) if have else "a Python that no longer runs"
        say(f"The environment uses {('Python ' + found) if have else found}; the setup needs Python {wanted}.")
        if not ask(f"  Make it again with Python {wanted} (its packages are installed afresh)? [Y/n]: ", "y",
                   args.yes).lower().startswith("y"):
            return 1
        try:
            shutil.rmtree(folder)
        except OSError as exc:
            say(f"  It could not be removed ({exc}). Close every window that runs the scripts (make_cover, "
                "render_covers, ...) and run setup again.")
            return 1
    if not python.exists():
        say(f"Creating the environment with Python {wanted} ...")
        run([sys.executable, "-m", "venv", str(folder)])
        if python_version(python) != REQUIRED_PYTHON:
            raise RuntimeError(f"the new environment does not run Python {wanted}")

    say("\n[1/4] pip itself")
    run([python, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    say("\n[2/4] PyTorch (the first time it downloads a few GB)")
    kind_done = install_torch(python, kind, cuda)
    version = installed_torch(python)
    say(f"\n[3/4] Whisper, Demucs and the rest (PyTorch stays {version})")
    pin = folder / "torch-pin.txt"
    pin.write_text(f"torch=={version}\n", encoding="utf-8")
    run([python, "-m", "pip", "install", "-c", pin] + PACKAGES)
    say("\n[4/4] onnxruntime (runs the vocal-layer model)")
    install_onnxruntime(python, kind_done)
    download_layer_model(args.yes)

    if not shutil.which("ffmpeg"):
        say("\nWARNING: ffmpeg was not found on PATH. MP3/M4A input and Whisper need it: install it from\n"
            "https://ffmpeg.org/download.html and add the folder with ffmpeg.exe to your PATH.")

    usable, line = check_gpu(python, kind_done)
    if usable is None and kind_done != "cpu":       # the card's PyTorch does not even start: use the CPU build
        say(f"\n{line}\nInstalling the CPU build of PyTorch instead ...")
        kind_done = install_torch(python, "cpu", cuda)
        install_onnxruntime(python, "cpu")
        usable, line = check_gpu(python, "cpu")
    if usable is None:
        raise RuntimeError(line)
    say("\n" + line + ".")
    device_file = HERE / "device.txt"
    if kind_done != "cpu" and usable:
        device = "xpu" if kind_done == "intel" else "cuda"
        answer = ask(f"Use the graphics card on this PC for Whisper and the vocal layers? [Y/n]: ", "y", args.yes)
        choice = device if answer.lower().startswith("y") else "cpu"
    else:
        if kind_done != "cpu":
            say(f"The graphics card did not work with PyTorch, so this PC uses the CPU. Check its driver"
                + (f" (AMD needs {AMD_DRIVER} or newer)" if kind_done == "amd" else "") + ", then run setup again.")
        choice = "cpu"
    device_file.write_text(choice + "\n", encoding="utf-8")
    say(f"device.txt: {choice}  (this PC's choice; delete the file or write cpu in it to use the CPU)")
    say("\nSetup complete.\n  Make a cover:  make_cover.bat\n  Step by step:  step1_make_project.bat")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as exc:
        say(f"\nSetup failed: {exc}. Read the messages above.")
        sys.exit(1)
