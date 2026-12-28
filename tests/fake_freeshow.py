"""Imitation of the FreeShow REST API for tests, based on the source code of FreeShow 1.6.9."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeFreeShow:
    def __init__(self, show: dict, lines: int = 0, password: str = "", delay: float = 0.0):
        self.show, self.lines, self.password = show, lines, password
        self.delay = delay  # FreeShow takes at least 50 ms to answer a query
        self.log: list[str] = []
        self.times: list[float] = []
        self.slide = {"id": "show1", "layout": "l", "index": 0}
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                code, body = outer.handle(data, self.headers.get("Authorization"))
                raw = b"" if body is None else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def _layout(self):
        out = []
        for e in self.show["layouts"]["l"]["slides"]:
            s = self.show["slides"][e["id"]]
            out.append((s, e))
            out += [(self.show["slides"][c], (e.get("children") or {}).get(c, {})) for c in s.get("children", [])]
        return out

    def handle(self, data, auth):
        if self.password and auth != f"Bearer {self.password}":
            return 401, {"status": 401, "error": "Unauthorized"}
        a = data["action"]
        if not a.startswith("get_"):
            self.log.append(a)
            self.times.append(time.monotonic())
        else:
            time.sleep(self.delay)
        if a == "get_output":
            return 200, {"action": a, "data": {"slide": self.slide} if self.slide else {}}
        if a == "get_show":
            return 200, {"action": a, "id": data["id"], "data": self.show}
        if a == "next_slide":
            self._next()
        elif a == "previous_slide":
            self._previous()
        elif a == "index_select_slide":
            i = data["index"] - 1  # triggerAction subtracts 1
            same = self.slide and self.slide["index"] == i and self.slide.get("layout") == data.get("layoutId")
            if not same and i < len(self._layout()):
                self.slide = {"id": data["showId"], "layout": data.get("layoutId") or "l", "index": i, "line": 0}
        return 204, None

    def _count(self, slide):
        return max((len(i.get("lines", [])) for i in slide["items"]), default=0)

    def _next(self):
        s, layout = self.slide, self._layout()
        cur, data = layout[s["index"]]
        reveal = max((len(i["lines"]) for i in cur["items"] if i.get("lineReveal")), default=None)
        line = s.get("line") or 0
        lines_done = not self.lines or line + self.lines >= self._count(cur)
        reveal_done = reveal is None or s.get("revealCount", 0) >= reveal
        new = {"id": s["id"], "layout": s["layout"], "index": s["index"]}
        if not lines_done or not reveal_done:
            if self.lines:
                new["line"] = line + self.lines
            if reveal is not None:
                new["revealCount"] = s.get("revealCount", 0) + 1
        else:
            new["index"] = 0 if data.get("end") else s["index"] + 1
            while new["index"] < len(layout) and layout[new["index"]][1].get("disabled"):
                new["index"] += 1
        if new["index"] < len(layout):
            self.slide = new

    def _previous(self):
        s = self.slide
        if (s.get("line") or 0) > 0:
            self.slide = {**s, "line": s["line"] - self.lines}
        elif s["index"] > 0:
            i = s["index"] - 1
            n = self._count(self._layout()[i][0])
            last = max(0, -(-n // self.lines) - 1) * self.lines if self.lines else 0
            self.slide = {"id": s["id"], "layout": s["layout"], "index": i, "line": last}


def make_show(slides: list, name: str = "Test song") -> dict:
    """slides: list of (group, [lines]) or (group, [lines], {layout data}, {item data})"""
    out, order = {}, []
    for i, (group, lines, *rest) in enumerate(slides):
        data, item = (rest + [{}, {}])[:2]
        out[f"s{i}"] = {"group": group, "items": [{"lines": [{"text": [{"value": l}]} for l in lines], **item}]}
        order.append({"id": f"s{i}", **data})
    return {"name": name, "slides": out, "layouts": {"l": {"slides": order}}, "settings": {"activeLayout": "l"}}
