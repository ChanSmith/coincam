import argparse
import os
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="CoinCAM — Stock-Aware 3D Coin CAM for Makera Z1")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8420, help="Bind port (default: 8420)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open web browser automatically")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Auto-reload server when Python files in coincam/ change",
    )
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"\n========================================================")
    print(f"  CoinCAM for Makera Z1 running at: {url}")
    if args.reload:
        print(f"  Auto-reload enabled (watching coincam/*.py)")
    print(f"========================================================\n")

    if not args.no_browser and not os.environ.get("COINCAM_BROWSER_OPENED"):
        os.environ["COINCAM_BROWSER_OPENED"] = "1"

        def _open():
            time.sleep(1.2)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    if args.reload:
        watch_dir = str(Path(__file__).resolve().parent / "coincam")
        uvicorn.run(
            "coincam.server:app",
            host=args.host,
            port=args.port,
            reload=True,
            reload_dirs=[watch_dir],
            reload_excludes=["*.pyc", "__pycache__", "*.nbc", "*.nbi"],
        )
    else:
        uvicorn.run("coincam.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
