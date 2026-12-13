"""Build one TTS report per model. This is the only command you need.

    python generate_reports.py                          all models, 3 lines each
    python generate_reports.py voicetut-tts             one model
    python generate_reports.py voicetut-tts --limit 50  all 50 lines
    python generate_reports.py --download-only          set up and download, no audio

Everything is created inside this folder: an environment per model in .envs/,
weights in models/, reports in reports/ and logs in logs/. Run the same command
again after an interruption to continue.
"""
import argparse
import os
import shutil
import subprocess
import sys

from tts_eval.config import ROOT, load_models

ENVS = ROOT / ".envs"

# PyPI's PyTorch for Windows is CPU-only, so with an NVIDIA GPU the models marked
# "cuda_torch" get the CUDA build. 2.6.0 is the version chatterbox-tts requires.
CUDA_TORCH = ["torch==2.6.0+cu124", "torchaudio==2.6.0+cu124",
              "--index-url", "https://download.pytorch.org/whl/cu124"]


def child_env():
    """Environment of the model processes: keep every download inside the repo."""
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               HF_HOME=str(ROOT / "models" / "huggingface"),
               PKUSEG_HOME=str(ROOT / "models" / "pkuseg"),
               TORCH_HOME=str(ROOT / "models" / "torch"),
               HF_HUB_DISABLE_SYMLINKS_WARNING="1",
               HF_HUB_DISABLE_XET="1",  # plain HTTPS resumes reliably behind a proxy
               # on a GPU, transformers would fetch kernels that need Triton (not on Windows)
               USE_HUB_KERNELS="NO",
               # these models are public: do not send a saved (possibly expired) token
               HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    env.pop("HF_TOKEN", None)
    env.pop("HUGGING_FACE_HUB_TOKEN", None)
    return env


def tee(cmd, log):
    """Run cmd, showing its output (progress bars included) and saving it."""
    proc = subprocess.Popen(cmd, cwd=ROOT, env=child_env(),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        while chunk := proc.stdout.read1(4096):
            sys.stdout.buffer.write(chunk)
            sys.stdout.flush()
            log.write(chunk)
            log.flush()
    except KeyboardInterrupt:
        proc.kill()
        raise
    return proc.wait()


def has_nvidia_gpu():
    smi = shutil.which("nvidia-smi")
    return bool(smi) and not subprocess.run([smi, "-L"], capture_output=True).returncode


def prepare_env(name, spec, log):
    """Create the model's environment if needed and return its Python."""
    folder = ENVS / name
    python = str(folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    if not os.path.exists(python):
        print(f"Creating environment {folder}")
        if tee([sys.executable, "-m", "venv", str(folder)], log):
            raise RuntimeError("could not create the environment")

    if spec["cuda_torch"] and has_nvidia_gpu():
        check = "import sys, torch; sys.exit(not torch.cuda.is_available())"
        if subprocess.run([python, "-c", check], capture_output=True).returncode:
            print("NVIDIA GPU found: installing the CUDA build of PyTorch (about 2.5 GB)")
            if tee([python, "-m", "pip", "install", *CUDA_TORCH], log):
                print("Could not install it; this model will run on the CPU")

    # truststore lets Python trust the certificates Windows trusts (company proxies)
    packages = ["truststore", "huggingface_hub", *spec["packages"]]
    marker = folder / "installed.ok"
    if not marker.exists() or marker.read_text() != "\n".join(packages):
        if tee([python, "-m", "pip", "install", *packages], log):
            raise RuntimeError("package installation failed")
        marker.write_text("\n".join(packages))
    return python


def main():
    models = load_models()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="*", help=", ".join(models))
    p.add_argument("--limit", type=int, default=3, help="first N lines (default: 3)")
    p.add_argument("--download-only", action="store_true")
    a = p.parse_args()
    unknown = set(a.models) - set(models)
    if unknown:
        p.error(f"unknown model: {', '.join(unknown)}")
    if sys.version_info < (3, 10):
        p.error("Python 3.10 or newer is required")

    (ROOT / "logs").mkdir(exist_ok=True)
    results = {}
    for name in a.models or models:
        print(f"\n===== {name} =====", flush=True)
        with open(ROOT / "logs" / f"{name}.log", "wb") as log:
            try:
                python = prepare_env(name, models[name], log)
                cmd = [python, "-m", "tts_eval", name, "--limit", str(a.limit)]
                if a.download_only:
                    cmd.append("--download-only")
                results[name] = "FAILED, see log" if tee(cmd, log) else "ok"
            except KeyboardInterrupt:
                print("\nStopped. Run the same command again to continue.")
                return 1
            except Exception as e:  # carry on with the next model
                log.write(f"{type(e).__name__}: {e}\n".encode())
                results[name] = f"FAILED: {e}"
    print("\n===== summary =====")
    for name, result in results.items():
        print(f"{name:22} {result}")
    return int(any(r != "ok" for r in results.values()))


if __name__ == "__main__":
    sys.exit(main())
