"""Small local interface. Only reachable from this computer."""
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .audio import input_devices
from .presenter import PresenterError

PAGE = Path(__file__).with_name("ui.html")


class Server(ThreadingHTTPServer):
    # Otherwise two Souffly windows could share the same port on Windows
    allow_reuse_address = os.name != "nt"


def make_server(engine, port: int) -> Server:
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _reply(self, data, code: int = 200, kind: str = "application/json") -> None:
            body = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _trusted(self) -> bool:
            """Other websites in the same browser must not control Souffly."""
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (origin is None or origin.removeprefix("http://") in hosts)

        def do_GET(self):
            if not self._trusted():
                return self._reply({"error": "forbidden"}, 403)
            if self.path == "/":
                return self._reply(PAGE.read_bytes(), kind="text/html")
            if self.path == "/state":
                return self._reply(engine.state())
            if self.path == "/steps":
                return self._reply(engine.steps())
            if self.path == "/devices":
                try:
                    return self._reply(input_devices())
                except Exception as e:  # noqa: BLE001
                    return self._reply({"error": str(e)}, 500)
            self._reply({"error": "not found"}, 404)

        def do_POST(self):
            if not self._trusted() or self.headers.get("Content-Type") != "application/json":
                return self._reply({"error": "forbidden"}, 403)
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                self._reply(self._act(data))
            except PresenterError as e:
                self._reply({"error": str(e)}, 502)
            except (ValueError, KeyError, TypeError) as e:
                self._reply({"error": f"Invalid request: {e}"}, 400)

        def _act(self, data: dict) -> dict:
            if self.path == "/auto":
                engine.set_auto(data["on"])
            elif self.path == "/go":
                engine.go(int(data["step"]))
            elif self.path == "/measure":
                return {"lines": engine.measure()}
            elif self.path == "/forget":
                if engine.song:
                    engine.history.forget(engine.song)
                    if engine.tracker:
                        engine.tracker.set_transitions({})
            elif self.path == "/settings":
                if "program" in data:
                    engine.set_program(data["program"])
                if "lead" in data:
                    engine.cfg.lead_seconds = max(-2.0, min(2.0, float(data["lead"])))
                if "device" in data:
                    engine.cfg.audio_device = data["device"]
                    engine.cfg.audio_channel = str(data.get("channel") or "1")[:40]
                    engine.open_audio()
                engine.cfg.save(engine.cfg_path)
            else:
                raise ValueError("unknown command")
            return {"ok": True}

    return Server(("127.0.0.1", port), Handler)
