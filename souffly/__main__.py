"""Start: python -m souffly"""
from __future__ import annotations

import argparse
import sys
import threading
import webbrowser

from .acoustic import NAME, AcousticModel, download_model, model_ready
from .audio import FileSource, input_devices
from .config import ROOT, Config, History
from .engine import Engine
from .presenter import PresenterError, connect
from .web import make_server

MODEL_DIR = ROOT / "models" / NAME


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")  # some Windows consoles cannot print every character
    ap = argparse.ArgumentParser(prog="souffly", description="Follows live singing and advances FreeShow or SongBeamer.")
    ap.add_argument("command", nargs="?", default="run", choices=["run", "check", "devices", "download"],
                    help="run: start (default), check: test the connection, devices: list audio inputs, download: get the model")
    ap.add_argument("--file", help="play an audio file in real time instead of using a microphone")
    ap.add_argument("--no-browser", action="store_true", help="do not open the interface automatically")
    args = ap.parse_args()
    cfg_path = ROOT / "config.json"
    cfg = Config.load(cfg_path)

    if args.command == "download":
        download_model(MODEL_DIR)
        return 0
    if args.command == "devices":
        for d in input_devices():
            print(f"{d['id']:3}  {d['name']}  ({d['channels']} channels)")
        return 0
    if args.command == "check":
        return check(cfg)

    if not model_ready(MODEL_DIR):
        print("The speech model is missing. Please run the setup for your system, see README.md.")
        return 1
    print("Loading speech model ...")
    engine = Engine(cfg, cfg_path, History(ROOT / "history.json"), AcousticModel(MODEL_DIR, cfg.threads),
                    source=FileSource(args.file) if args.file else None)
    try:
        server = make_server(engine, cfg.web_port)
    except OSError:
        print(f"Port {cfg.web_port} is in use. Is Souffly already running? If not, change web_port in config.json.")
        return 1
    engine.start()
    url = f"http://127.0.0.1:{cfg.web_port}/"
    print(f"Souffly is running: {url}  (stop with Ctrl+C)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    engine.stop()
    return 0


def check(cfg: Config) -> int:
    """Shows what Souffly sees in FreeShow or SongBeamer. Does not change anything."""
    presenter = connect(cfg)
    try:
        out = presenter.output()
        if out is None:
            print(f"Connected to {presenter.name}, but no song is being output right now.")
            return 0
        song = presenter.build(out.show_id, presenter.show(out.show_id), out.layout, cfg.lines_per_step or 0)
    except PresenterError as e:
        print(e)
        return 1
    print(f"Connected to {presenter.name}. Song: {song.name}")
    if presenter.has_sublines:
        print(f"Lines per subline: {cfg.lines_per_step if cfg.lines_per_step is not None else 'not measured yet'}")
    cur = song.find(out.pos)
    for i, s in enumerate(song.steps):
        print(f"{'>' if i == cur else ' '} slide {s.pos.index + 1:2} line {s.pos.line + 1:2}  {s.text or '(empty)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
