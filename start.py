#!/usr/bin/env python3
"""
FraudGuard Enterprise Intelligence Platform — Single-Command Launcher.

Automatically prepares the Python virtual environment, installs dependencies,
creates .env if missing, ensures trained model artifacts exist, and launches
the FastAPI backend + Streamlit dashboard with a single command:

    python start.py
"""

import argparse
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
VENV_DIR = ROOT_DIR / ".venv"
REQUIREMENTS_FILE = ROOT_DIR / "requirements.txt"
ENV_FILE = ROOT_DIR / ".env"
ENV_EXAMPLE_FILE = ROOT_DIR / ".env.example"

REQUIRED_ARTIFACTS = [
    ROOT_DIR / "models_artifacts" / "best_model.joblib",
    ROOT_DIR / "models_artifacts" / "preprocessor.joblib",
    ROOT_DIR / "models_artifacts" / "metadata.json",
]


def check_python_version() -> None:
    if sys.version_info < (3, 10):
        print(
            f"[ERROR] Python 3.10+ is required, but found "
            f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}."
        )
        sys.exit(1)


def in_virtualenv() -> bool:
    return (
        hasattr(sys, "real_prefix")
        or (hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix)
    )


def get_venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def requirements_hash() -> str:
    if not REQUIREMENTS_FILE.is_file():
        return ""
    return hashlib.sha256(REQUIREMENTS_FILE.read_bytes()).hexdigest()


def ensure_environment(use_venv: bool = True) -> Path:
    """Creates .venv (if needed) and installs requirements.txt when out of date."""
    if not use_venv or in_virtualenv():
        python_exe = Path(sys.executable)
        print(f"[ENV] Using active Python interpreter: {python_exe}")
        return python_exe

    venv_python = get_venv_python()
    if not venv_python.is_file():
        print(f"[ENV] Creating virtual environment at {VENV_DIR} ...")
        subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)], check=True)

    stamp_file = VENV_DIR / ".deps_installed"
    current_hash = requirements_hash()
    installed_hash = stamp_file.read_text(encoding="utf-8").strip() if stamp_file.is_file() else ""

    if current_hash != installed_hash:
        print("[ENV] Installing dependencies from requirements.txt ...")
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", "--upgrade", "pip"],
            check=True,
        )
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)],
            check=True,
        )
        stamp_file.write_text(current_hash, encoding="utf-8")
        print("[ENV] Dependencies installed.")
    else:
        print("[ENV] Virtual environment and dependencies are ready.")

    return venv_python


def ensure_env_file() -> None:
    if not ENV_FILE.is_file() and ENV_EXAMPLE_FILE.is_file():
        shutil.copyfile(ENV_EXAMPLE_FILE, ENV_FILE)
        print("[ENV] Created .env from .env.example.")


def load_env_file() -> None:
    """Loads key=value pairs from .env into os.environ without overriding existing vars."""
    if not ENV_FILE.is_file():
        return
    for raw_line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def ensure_model_artifacts(python_exe: Path, force_train: bool = False) -> None:
    missing = [p for p in REQUIRED_ARTIFACTS if not p.is_file()]
    needs_train = force_train or bool(missing)

    if not needs_train:
        # Verify the pickled model is compatible with the installed scikit-learn version
        probe = subprocess.run(
            [str(python_exe), "-c", "from src.models.predict import FraudPredictor; FraudPredictor()"],
            cwd=str(ROOT_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if probe.returncode != 0:
            print("[ML] Existing model artifacts are incompatible with current environment. Retraining...")
            needs_train = True

    if needs_train:
        reason = "Training requested (--train)" if force_train else "Model artifacts missing or incompatible"
        print(f"[ML] {reason}. Running run_pipeline.py ...")
        subprocess.run(
            [str(python_exe), str(ROOT_DIR / "run_pipeline.py")],
            cwd=str(ROOT_DIR),
            check=True,
        )
    else:
        print("[ML] Pre-trained model artifacts verified in models_artifacts/.")


def wait_for_api(url: str, timeout_sec: int = 30) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(0.5)
    return False


def terminate_processes(processes: list[subprocess.Popen]) -> None:
    for proc in processes:
        if proc.poll() is None:
            proc.terminate()
    for proc in processes:
        if proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FraudGuard single-command environment setup and launcher"
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Force re-running the ML training pipeline before starting",
    )
    parser.add_argument(
        "--api-only",
        action="store_true",
        help="Start only the FastAPI REST server",
    )
    parser.add_argument(
        "--dashboard-only",
        action="store_true",
        help="Start only the Streamlit Operations Dashboard",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Set up the environment and run the pytest test suite",
    )
    parser.add_argument(
        "--no-venv",
        action="store_true",
        help="Use the current Python interpreter without creating/using .venv",
    )
    parser.add_argument(
        "--api-port",
        type=int,
        default=int(os.environ.get("API_PORT", 8000)),
        help="Port for FastAPI (default: 8000 or API_PORT env var)",
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=int(os.environ.get("DASHBOARD_PORT", os.environ.get("PORT", 8501))),
        help="Port for Streamlit (default: 8501 or DASHBOARD_PORT/PORT env var)",
    )
    args = parser.parse_args()

    check_python_version()
    os.chdir(ROOT_DIR)

    python_exe = ensure_environment(use_venv=not args.no_venv)
    ensure_env_file()
    load_env_file()

    if args.test:
        print("[TEST] Running automated test suite...")
        result = subprocess.run(
            [str(python_exe), "-m", "pytest", "tests/", "-v"],
            cwd=str(ROOT_DIR),
        )
        sys.exit(result.returncode)

    ensure_model_artifacts(python_exe, force_train=args.train)

    run_api = not args.dashboard_only
    run_dashboard = not args.api_only
    processes: list[subprocess.Popen] = []

    def handle_signal(signum, frame):
        print("\n[SHUTDOWN] Stopping FraudGuard services...")
        terminate_processes(processes)
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handle_signal)

    try:
        if run_api:
            api_cmd = [
                str(python_exe),
                "-m",
                "uvicorn",
                "api.app:app",
                "--host",
                "0.0.0.0",
                "--port",
                str(args.api_port),
            ]
            print(f"[API] Starting FastAPI on http://localhost:{args.api_port} ...")
            api_proc = subprocess.Popen(api_cmd, cwd=str(ROOT_DIR))
            processes.append(api_proc)

            if wait_for_api(f"http://localhost:{args.api_port}/health", timeout_sec=30):
                print(f"[API] Ready! Swagger Docs: http://localhost:{args.api_port}/docs")
            else:
                print("[API] Warning: Health check did not respond within 30s (still starting).")

        if run_dashboard:
            dash_cmd = [
                str(python_exe),
                "-m",
                "streamlit",
                "run",
                "dashboard/app.py",
                "--server.port",
                str(args.dashboard_port),
                "--server.address",
                "0.0.0.0",
                "--server.headless",
                "true",
            ]
            print(f"[DASHBOARD] Starting Streamlit on http://localhost:{args.dashboard_port} ...")
            dash_proc = subprocess.Popen(dash_cmd, cwd=str(ROOT_DIR))
            processes.append(dash_proc)

        print("\n" + "=" * 64)
        print("  FraudGuard Enterprise Intelligence Platform is running!")
        if run_api:
            print(f"  - REST API:      http://localhost:{args.api_port}")
            print(f"  - Swagger Docs:  http://localhost:{args.api_port}/docs")
        if run_dashboard:
            print(f"  - Dashboard UI:  http://localhost:{args.dashboard_port}")
        print("  Press Ctrl+C to stop all services.")
        print("=" * 64 + "\n")

        # Monitor child processes
        while True:
            for proc in processes:
                ret = proc.poll()
                if ret is not None:
                    print(f"[EXIT] A service exited with code {ret}. Stopping remaining services...")
                    terminate_processes(processes)
                    sys.exit(ret)
            time.sleep(1)

    except KeyboardInterrupt:
        handle_signal(None, None)


if __name__ == "__main__":
    main()
