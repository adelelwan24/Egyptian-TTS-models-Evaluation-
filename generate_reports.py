"""Build one TTS report per model. This is the only command you need.

    python generate_reports.py                        all models
    python generate_reports.py cairo-tts              one model
    python generate_reports.py voicetut-tts --limit 3 quick trial

Each model gets its own virtual environment (installed on first use). Output is
shown live and copied to logs/<model>.log. Run it again after an interruption:
audio that was already generated is reused.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENVS = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "egyptian-tts"

PACKAGES = {
    "tiny-voca-arabic": ["numpy", "onnxruntime"],
    "cairo-tts": ["cairo-tts"],
    "voicetut-tts": ["torch", "git+https://github.com/k2-fsa/OmniVoice.git", "voicetut-tts"],
    "namaa-egyptian-tts": ["chatterbox-tts"],
}


def child_env():
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1",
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


def prepare_env(name, log):
    folder = ENVS / name
    python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        print(f"Creating environment {folder}")
        if tee([sys.executable, "-m", "venv", str(folder)], log):
            raise RuntimeError("could not create the environment")
    marker = folder / "installed.ok"
    if not marker.exists():
        if tee([str(python), "-m", "pip", "install", *PACKAGES[name]], log):
            raise RuntimeError("package installation failed")
        marker.write_text("ok")
    # lets Python trust the certificates that Windows trusts (company proxies)
    if subprocess.run([str(python), "-c", "import truststore"], capture_output=True).returncode:
        if tee([str(python), "-m", "pip", "install", "truststore"], log):
            raise RuntimeError("could not install truststore")
    return str(python)


def worker(name, rest):
    """Runs inside the model's environment."""
    try:
        import truststore
        truststore.inject_into_ssl()  # certificate checking stays on
    except ImportError:
        pass
    import runpy
    sys.path.insert(0, str(ROOT))
    sys.argv = ["run.py", name, *rest]
    runpy.run_path(str(ROOT / "run.py"), run_name="__main__")


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        return worker(sys.argv[2], sys.argv[3:])
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="*", help=", ".join(PACKAGES))
    p.add_argument("--limit", type=int, help="only the first N lines")
    p.add_argument("--no-venv", action="store_true", help="use this Python as it is")
    a = p.parse_args()
    unknown = set(a.models) - set(PACKAGES)
    if unknown:
        p.error(f"unknown model: {', '.join(unknown)}")
    if sys.version_info < (3, 10):
        p.error("Python 3.10 or newer is required")
    (ROOT / "logs").mkdir(exist_ok=True)
    results = {}
    for name in a.models or PACKAGES:
        print(f"\n===== {name} =====", flush=True)
        with open(ROOT / "logs" / f"{name}.log", "wb") as log:
            try:
                python = sys.executable if a.no_venv else prepare_env(name, log)
                cmd = [python, str(Path(__file__).resolve()), "--worker", name]
                if a.limit:
                    cmd += ["--limit", str(a.limit)]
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
