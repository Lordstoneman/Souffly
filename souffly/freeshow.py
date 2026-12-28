"""Connection to FreeShow through its REST API (port 5506).

Enable it in FreeShow under Settings > Connection > API.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from .presenter import Output, PresenterError
from .song import Position, Song, build_song, item_lines, layout_slides


class FreeShowError(PresenterError):
    pass


class FreeShow:
    name = "FreeShow"
    has_sublines = True

    def __init__(self, host: str = "127.0.0.1", port: int = 5506, password: str = "", timeout: float = 3.0):
        self.url = f"http://{host}:{port}/"
        self.password = password
        self.timeout = timeout
        # Local connection, a configured proxy must not get in the way
        self._open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    def call(self, action: str, **data):
        headers = {"Content-Type": "application/json"}
        if self.password:
            headers["Authorization"] = f"Bearer {self.password}"
        body = json.dumps({"action": action, **data}).encode()
        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        try:
            with self._open(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise FreeShowError("FreeShow rejected the password. Please check it in config.json.") from e
            raise FreeShowError(f"FreeShow answered with HTTP {e.code}.") from e
        except (OSError, TimeoutError) as e:
            raise FreeShowError("FreeShow cannot be reached. Is it running, and is the API enabled?") from e
        if not raw:
            return None
        try:
            reply = json.loads(raw)
        except ValueError as e:
            raise FreeShowError("Unexpected answer from FreeShow.") from e
        return reply.get("data") if isinstance(reply, dict) else None

    # --- Reading ---

    def output(self) -> Output | None:
        """What is being output right now. None if there is nothing, or something other than a show."""
        slide = (self.call("get_output") or {}).get("slide")
        if not slide or slide.get("type", "show") not in (None, "show") or slide.get("id") in (None, "temp", "tempText"):
            return None
        if not isinstance(slide.get("index"), int):
            return None
        pos = Position(
            slide["index"],
            int(slide.get("line") or 0),
            int(slide.get("revealCount") or 0),
            bool(slide.get("itemClickReveal")),
        )
        return Output(slide["id"], slide.get("layout"), pos)

    def show(self, show_id: str) -> dict:
        data = self.call("get_show", id=show_id)
        if not data:
            raise FreeShowError("FreeShow did not return this show.")
        return data

    @staticmethod
    def changed(old: dict, new: dict) -> bool:
        return any(new.get(k) != old.get(k) for k in ("slides", "layouts"))

    def build(self, show_id: str, raw: dict, layout: str | None, lines_per_step: int) -> Song:
        return build_song(show_id, raw, layout, lines_per_step)

    # --- Controlling ---

    def next(self) -> None:
        self.call("next_slide")

    def previous(self) -> None:
        self.call("previous_slide")

    def select(self, out: Output, index: int, restart: bool = False) -> None:
        """Outputs a slide. restart: begin at line 1 even if this very slide is already showing.

        FreeShow ignores the selection of the current slide as long as the layout ID is included. Without
        it the active layout applies, so restart may only be used while that layout is being output.
        """
        # The API counts from 1, get_output from 0
        data = {"showId": out.show_id, "index": index + 1}
        if out.layout and not restart:
            data["layoutId"] = out.layout
        self.call("index_select_slide", **data)

    def _wait(self, wanted, timeout: float = 1.2) -> Output | None:
        """Waits until the output matches. Returns the last output seen."""
        end = time.monotonic() + timeout
        while True:
            out = self.output()
            if (out and wanted(out)) or time.monotonic() > end:
                return out
            time.sleep(0.03)

    def goto(self, song: Song, current: int, target: int) -> None:
        """Sends all clicks from current to target back to back, without asking in between.

        A different slide is selected directly instead of being clicked through. That is unambiguous
        even if someone clicks by hand at the same moment. FreeShow processes the commands in order.
        """
        steps = song.steps
        index = steps[target].pos.index
        if steps[current].pos.index == index:
            clicks = target - current
        else:
            first = next(i for i, s in enumerate(steps) if s.pos.index == index)
            self.select(Output(song.id, song.layout or None, steps[current].pos), index)
            clicks = target - first
        for _ in range(abs(clicks)):
            self.next() if clicks > 0 else self.previous()

    def settle(self, song: Song, target: int, timeout: float = 0.8, stop=lambda: False) -> Output | None:
        """Waits until FreeShow shows target. Returns the last output seen."""
        return self._wait(lambda o: stop() or o.show_id != song.id or song.find(o.pos) == target, timeout)

    def measure_lines(self, song: Song) -> int:
        """Finds the line limit of the output style: pick a slide with several lines, click next once, look."""
        start = self.output()
        if start is None:
            raise FreeShowError("Please output a song in FreeShow first.")
        show = self.show(start.show_id)
        layout = start.layout or (show.get("settings") or {}).get("activeLayout")
        candidates = []
        for i, (slide, data, _) in enumerate(layout_slides(show, layout)):
            items = slide.get("items") or []
            special = any(it.get("lineReveal") or it.get("clickReveal") for it in items)
            count = max((len(item_lines(it)) for it in items), default=0)
            if count > 1 and not special and not data.get("disabled"):
                candidates.append((count, i))
        if not candidates:
            raise FreeShowError("This song has no slide with several lines. Please output a different one.")
        index = max(candidates)[1]
        restart = layout == (show.get("settings") or {}).get("activeLayout")
        self.select(start, index, restart)
        self._wait(lambda o: o.pos.index == index and o.pos.line == 0)
        self.next()
        after = self._wait(lambda o: o.pos != Position(index))
        lines = after.pos.line if after and after.pos.index == index else 0
        self.select(start, start.pos.index, restart)  # back to the original slide
        return lines
