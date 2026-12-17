"""Bootstrap an isolated, reproducible Windows venv with the selected backend."""

from pathlib import Path
import os, sys, subprocess, venv

root = Path(__file__).resolve().parent
os.chdir(root)
if sys.version_info[:2] not in [(3, 11), (3, 12), (3, 13)] or sys.maxsize < 2**32:
    raise SystemExit("Use 64-bit Python 3.11, 3.12 or 3.13.")
target = root / ".venv-v2"
py = target / "Scripts" / "python.exe"
if not py.is_file():
    venv.create(target, with_pip=True)
ready = target / "ready-2.0"


def run(*args):
    subprocess.run([str(py), *args], check=True)


def pip(*args):
    run(
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--only-binary=:all:",
        *args,
    )


def check():
    run(
        "-c",
        'import torch,torchvision,tkinter,av,cv2,ultralytics,lap,PIL; print("Environment ready",torch.__version__)',
    )


if "--cuda" in sys.argv:
    print(
        "Installing the optional NVIDIA cu128 build. Download may be several GB.",
        flush=True,
    )
    pip(
        "--index-url",
        "https://download.pytorch.org/whl/cu128",
        "--no-deps",
        "torch==2.8.0+cu128",
        "torchvision==0.23.0+cu128",
    )
    ready.unlink(missing_ok=True)
if not ready.exists():
    print(
        "Installing SkiTracker V2 dependencies. Internet is required for setup.",
        flush=True,
    )
    pip("-r", "requirements.txt")
    check()
    ready.touch()
if "--cuda" in sys.argv:
    run("-c", 'import torch; print("CUDA available:",torch.cuda.is_available())')
