import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def wait_http(url: str, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def tail(path: Path, lines: int = 20) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])
    except OSError:
        return ""


def stop(process) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description="一键启动 API 与 Streamlit")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ui-port", type=int, default=8501)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    env = os.environ.copy()
    if not args.online:
        env["HF_HUB_OFFLINE"] = "1"
    env["KB_API_URL"] = f"http://127.0.0.1:{args.port}"
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)

    api_log = (data_dir / f"api-{args.port}.log").open("w", encoding="utf-8")
    api_cmd = [
        PY, "-m", "uvicorn", "app.api.main:app",
        "--host", "127.0.0.1", "--port", str(args.port),
    ]
    if args.reload:
        api_cmd.append("--reload")
    api = subprocess.Popen(api_cmd, cwd=str(ROOT), env=env, stdout=api_log, stderr=subprocess.STDOUT)
    ui = None
    ui_log = None
    try:
        if not wait_http(f"http://127.0.0.1:{args.port}/health", 60):
            print(f"API 启动失败，日志 {data_dir / f'api-{args.port}.log'}")
            print(tail(data_dir / f"api-{args.port}.log"))
            return 1
        ui_log = (data_dir / f"ui-{args.ui_port}.log").open("w", encoding="utf-8")
        ui_cmd = [
            PY, "-m", "streamlit", "run", "app/ui/streamlit_app.py",
            "--server.address", "127.0.0.1",
            "--server.port", str(args.ui_port), "--server.headless=true",
            "--browser.gatherUsageStats=false",
        ]
        ui = subprocess.Popen(ui_cmd, cwd=str(ROOT), env=env, stdout=ui_log, stderr=subprocess.STDOUT)
        if not wait_http(f"http://127.0.0.1:{args.ui_port}/_stcore/health", 60):
            print(f"UI 启动失败，日志 {data_dir / f'ui-{args.ui_port}.log'}")
            print(tail(data_dir / f"ui-{args.ui_port}.log"))
            return 1
        print(f"API: http://127.0.0.1:{args.port}")
        print(f"UI : http://127.0.0.1:{args.ui_port}  (Ctrl+C 停止)")
        sys.stdout.flush()
        while True:
            if api.poll() is not None:
                print("API 进程已退出")
                print(tail(data_dir / f"api-{args.port}.log"))
                return 1
            if ui.poll() is not None:
                print("UI 进程已退出")
                return 0
            time.sleep(1)
    except KeyboardInterrupt:
        print("正在停止...")
        return 0
    finally:
        stop(ui)
        stop(api)
        if ui_log:
            ui_log.close()
        api_log.close()


if __name__ == "__main__":
    sys.exit(main())
