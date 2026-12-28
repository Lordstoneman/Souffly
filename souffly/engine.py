"""Connects audio, recognition, tracker and the presentation program (FreeShow or SongBeamer).

Three threads, so that nothing has to wait for anything else:

* Listening: woken by the audio, computes and decides immediately.
* Clicking: sends the switch to the program and checks afterwards that it arrived.
* Watching: asks the program what is visible and notices manual clicks.
"""
from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path

import numpy as np

from .acoustic import FRAME_SAMPLES, RATE, AcousticModel, Resampler, Vocabulary, VoiceLevel
from .audio import MicSource
from .config import PROGRAMS, Config, History
from .decide import Decider
from .presenter import PresenterError, connect
from .song import Song
from .tracker import FRAME, Tracker

WINDOW = 4 * RATE  # how much audio the model sees at once
TAIL = 13  # latest frames (about 1 s) that only count provisionally
MIN_HOP = 2  # frames between two runs (0.16 s), more on slow computers
MAX_LOAD = 0.6  # compute for at most this share of the time
MANUAL_HOLD = 1.5  # do nothing for this long after a manual click
POLL = 0.25


class Engine:
    def __init__(self, cfg: Config, cfg_path: Path, history: History, model: AcousticModel,
                 source=None, presenter=None):
        self.cfg, self.cfg_path, self.history = cfg, cfg_path, history
        self.model = model
        self.presenter = presenter or connect(cfg)
        self.source = source
        self._fixed_source = source is not None

        self.lock = threading.RLock()  # protects song, tracker and display state
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

        self.auto = False
        self.song: Song | None = None
        self.tracker: Tracker | None = None
        self.decider: Decider | None = None
        self.vocabulary: Vocabulary | None = None
        self.current: int | None = None  # visible step
        self.estimate = None
        self.suggestion: int | None = None
        self.heard = ""
        self.level_db = -120.0
        self.compute_ms = 0.0
        self.click_ms = 0
        self.audio_error = ""
        self.presenter_error = f"Connecting to {self.presenter.name} ..."
        self.notice = ""

        self._raw_show = None
        self._revision = ""
        self._last_pos = None
        self._hold_until = 0.0
        self._sung: tuple[int, bool] | None = None  # last step sung, and whether it was sung to the end
        self._want: tuple[Song, int, int] | None = None  # (song, from, to) for the click thread
        self._clicking = threading.Event()
        self._click_running = False
        self._click_count = 0  # invalidates queries that were overtaken by a click

    # --- Life cycle ---

    def start(self) -> None:
        if self.source is None:
            self.open_audio()
        for target in (self._listen_loop, self._click_loop, self._watch_loop):
            thread = threading.Thread(target=self._guard, args=(target,), daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._stop.set()
        self._clicking.set()
        for thread in self._threads:
            thread.join(3)
        if self.source:
            self.source.close()

    def _guard(self, loop) -> None:
        """An unexpected error must not stop everything during a service or concert."""
        while not self._stop.is_set():
            try:
                loop()
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self.notice = f"Internal error, still running: {e}"
                self._stop.wait(1)

    def open_audio(self) -> None:
        old, self.source = self.source, None
        if old:
            old.close()
        try:
            self.source = MicSource(self.cfg.audio_device, self.cfg.audio_channel)
            self.audio_error = ""
        except Exception as e:  # noqa: BLE001  (PortAudio missing, device gone, ...)
            self.audio_error = f"Audio input not available: {e}"

    # --- Listening ---

    def _listen_loop(self) -> None:
        source = None
        last_retry = time.monotonic()
        while not self._stop.is_set():
            if self.source is not source:  # new device: start over
                source = self.source
                audio = np.zeros(0, dtype=np.float32)  # last seconds at 16 kHz, whole frames only
                rest = np.zeros(0, dtype=np.float32)
                voice: list[float] = []
                level = VoiceLevel()
                frames = done = 0  # frames in total and frames processed
                resample = Resampler(source.stream.rate) if source else None
            if source is None or not source.alive:
                if source is not None:
                    self.audio_error = "No audio is arriving any more."
                if not self._fixed_source and time.monotonic() - last_retry > 4:
                    last_retry = time.monotonic()
                    self.open_audio()
                self._stop.wait(0.2)
                continue

            rest = np.concatenate([rest, resample(source.stream.read(0.5))])
            count = len(rest) // FRAME_SAMPLES
            if not count:
                continue
            new, rest = rest[: count * FRAME_SAMPLES], rest[count * FRAME_SAMPLES :]
            for frame in new.reshape(count, FRAME_SAMPLES):
                voice.append(level(frame))
            voice = voice[-60:]
            audio = np.concatenate([audio, new])[-WINDOW:]
            frames += count
            self.level_db = 20 * float(np.log10(np.sqrt(np.mean(audio[-RATE:] ** 2)) + 1e-6))

            hop = max(MIN_HOP, int(np.ceil(self.compute_ms / 1000 / MAX_LOAD / FRAME)))
            if frames - done < hop or len(audio) < RATE:
                continue
            fresh = min(frames - done, WINDOW // FRAME_SAMPLES - TAIL)
            done = frames
            self._hear(audio, voice, fresh, frames * FRAME)

    def _hear(self, audio, voice, fresh: int, now: float) -> None:
        began = time.perf_counter()
        with self.lock:
            tracker, vocabulary = self.tracker, self.vocabulary
        if tracker is None:
            return
        logprobs = self.model(audio)
        take = min(fresh + TAIL, len(logprobs) - 1, len(voice))
        pieces = vocabulary(logprobs[-take:])
        levels = voice[-take:]
        split = max(0, take - TAIL)
        with self.lock:
            if self.tracker is not tracker:
                return
            tracker.advance(now, pieces[:split], pieces[split:], levels[:split], levels[split:])
            self.heard = self.model.text(logprobs)
            self._decide(now)
        ms = (time.perf_counter() - began) * 1000
        self.compute_ms = ms if not self.compute_ms else 0.9 * self.compute_ms + 0.1 * ms

    def _decide(self, now: float) -> None:
        cur = self.current
        lead = self.cfg.lead_seconds
        est = self.estimate = self.tracker.estimate(lead)
        if cur is None:
            return
        self._remember(est)
        target = self.decider.decide(est, self.tracker, cur, now, delay=max(0.0, -lead))
        if target is not None or est.step == cur:
            self.suggestion = target
        if target is None or not self.auto or self.needs_lines or time.monotonic() < self._hold_until:
            return
        self.suggestion = None
        self._send(target)

    def _send(self, target: int) -> None:
        """Hands the switch to the click thread. From now on target counts as visible."""
        self._want = self.song, self.current, target
        self._click_running = True
        self._click_count += 1
        self.current = target
        self.tracker.focus(target)
        self._clicking.set()

    # --- Clicking ---

    def _click_loop(self) -> None:
        while not self._stop.is_set():
            self._clicking.wait()
            with self.lock:
                want, self._want = self._want, None
                self._clicking.clear()
            if want is None:
                continue
            song, current, target = want
            try:
                self._click(song, current, target)
                self.presenter_error = ""
            except PresenterError as e:
                self.presenter_error = str(e)
            with self.lock:
                self._click_count += 1
                self._click_running = self._want is not None

    def _click(self, song: Song, current: int, target: int) -> None:
        began = time.perf_counter()
        self.presenter.goto(song, current, target)
        self.click_ms = int((time.perf_counter() - began) * 1000)
        out = self.presenter.settle(song, target, stop=self._clicking.is_set)
        if out and out.show_id == song.id and song.find(out.pos) == current != target:
            # Nothing happened: repeat once
            self.presenter.goto(song, current, target)
            self.presenter.settle(song, target, stop=self._clicking.is_set)

    # --- Watching ---

    def _watch_loop(self) -> None:
        next_reload = 0.0
        while not self._stop.is_set():
            try:
                self._sync()
                self.presenter_error = ""
                if self.current is not None and time.monotonic() >= next_reload:
                    next_reload = time.monotonic() + 10
                    self._reload_if_edited()
                self._stop.wait(POLL)
            except PresenterError as e:
                self.presenter_error = str(e)
                self._stop.wait(2)

    def _sync(self) -> None:
        """Adopts what the program is showing."""
        with self.lock:
            if self._click_running:
                return
            count, presenter = self._click_count, self.presenter
        out = presenter.output()
        if presenter is not self.presenter:
            return
        if out and (self.song is None or out.show_id != self.song.id
                    or (out.layout and out.layout != self.song.layout)):
            self._load(out.show_id, out.layout)
            self._revision = out.revision
        elif out and out.revision != self._revision:
            self._reload_if_edited()
            self._revision = out.revision
        with self.lock:
            if count != self._click_count or presenter is not self.presenter:
                return  # a click came in between, the answer is outdated
            if out is None:
                self.current = self.suggestion = None
                return
            self._learn_lines(out.pos)
            self._last_pos = out.pos
            step = self.song.find(out.pos)
            if step is not None and step != self.current:
                self._moved_by_hand(step)

    def _moved_by_hand(self, step: int) -> None:
        self.current = step
        self.suggestion = None
        self._hold_until = time.monotonic() + MANUAL_HOLD
        t, est = self.tracker, self.estimate
        if t is None:
            return
        t.focus(step)
        # If someone clicks right where the tracker already is, its knowledge is kept
        if est and est.confidence > 0.6 and (step in t.copies(est.step) or t.successor(est.sung_step)[0] == step):
            return
        t.anchor(step)
        self._sung = None

    def _load(self, show_id: str, layout: str | None) -> None:
        try:
            raw = self.presenter.show(show_id)
            with self.lock:
                self._raw_show = raw
                self._last_pos = None
                self.heard = ""
                self._rebuild(show_id, layout)
        except PresenterError:
            self._unload()  # never click in a new song with the text of the old one
            raise

    def _unload(self) -> None:
        with self.lock:
            self.song = self.tracker = self.decider = self.vocabulary = self._raw_show = self._last_pos = None
            self.current = self.estimate = self.suggestion = self._sung = self._want = None

    def _rebuild(self, show_id: str, layout: str | None) -> None:
        self.song = song = self.presenter.build(show_id, self._raw_show, layout, self.cfg.lines_per_step or 0)
        self.vocabulary = Vocabulary(self.model.tokens, [s.text for s in song.steps if s.text])
        self.tracker = Tracker(song, self.vocabulary.pieces, self.history.transitions(song))
        self.decider = Decider(song)
        self.current = self.estimate = self.suggestion = self._sung = self._want = None
        if not self.tracker.usable:
            self.tracker = None

    def _reload_if_edited(self) -> None:
        song = self.song
        if song is None:
            return
        raw = self.presenter.show(song.id)
        if self.presenter.changed(self._raw_show or {}, raw):
            try:
                with self.lock:
                    self._raw_show = raw
                    self._rebuild(song.id, song.layout)
            except PresenterError:
                self._unload()
                raise

    # --- Sublines ---

    def _learn_lines(self, pos) -> None:
        """When someone clicks on from line 0, the new line reveals the value set in the output style."""
        last = self._last_pos
        if last and last.index == pos.index and last.line == 0 and pos.line > 0:
            known = self.cfg.lines_per_step
            if not known or pos.line % known:
                self.set_lines(pos.line)

    def set_lines(self, n: int) -> None:
        with self.lock:
            self.cfg.lines_per_step = n
            self.cfg.save(self.cfg_path)
            if self.song:
                self._rebuild(self.song.id, self.song.layout)

    @property
    def needs_lines(self) -> bool:
        return self.cfg.lines_per_step is None and self.song is not None and self.song.max_lines > 1

    # --- Learning arrangements ---

    def _remember(self, est) -> None:
        """Learns which text really followed which."""
        if est.sung_confidence < 0.8 or est.progress < 0.3:
            return
        copies = self.tracker.copies(est.sung_step)
        step = self.current if self.current in copies else est.sung_step
        if self._sung is None or step not in self.tracker.copies(self._sung[0]):
            if self._sung and self._sung[1]:
                self.history.add(self.song, self._sung[0], self._line_start(step))
                self.tracker.set_transitions(self.history.transitions(self.song))
            self._sung = step, False
        if est.progress >= 0.6:
            self._sung = self._sung[0], True

    def _line_start(self, step: int) -> int:
        """A jump is sometimes only recognized in the second line. The start of the slide is meant."""
        steps, a = self.song.steps, self._sung[0]
        natural = self.song.next_text(a)
        if natural is not None and step in self.tracker.copies(natural):
            return natural
        first = [i for i in self.tracker.text_steps if steps[i].pos.index == steps[step].pos.index]
        return first[0] if step in first[:2] else step

    # --- Operation ---

    def set_auto(self, on: bool) -> None:
        self.auto = bool(on)
        self.notice = ""

    def set_program(self, program: str) -> None:
        if program not in PROGRAMS:
            raise ValueError("unknown program")
        with self.lock:
            if program == self.cfg.program:
                return
            self.cfg.program = program
            self.presenter = connect(self.cfg)
            self.presenter_error = f"Connecting to {self.presenter.name} ..."
            self._click_count += 1
            self._revision = ""
            self._unload()

    def go(self, step: int) -> None:
        """Click on a line in the interface."""
        with self.lock:
            if self.song is None or self.current is None or not 0 <= step < len(self.song.steps):
                return
            if step != self.current and self.tracker:
                self._send(step)
                self._moved_by_hand(step)

    def measure(self) -> int:
        if self.song is None:
            raise PresenterError(f"Please output a song in {self.presenter.name} first.")
        auto, self.auto = self.auto, False
        try:
            n = self.presenter.measure_lines(self.song)
        finally:
            self.auto = auto
        with self.lock:
            self._last_pos = None
            self.set_lines(n)
        return n

    def state(self) -> dict:
        with self.lock:
            song, est, t = self.song, self.estimate, self.tracker
            nxt = None
            sublines = self.presenter.has_sublines
            if t and self.current is not None:
                nxt, _ = t.successor(self.current)
            problems = [p for p in (self.presenter_error, self.audio_error, self.notice) if p]
            if song and self.needs_lines:
                problems.append("Lines per subline are still unknown. Measure them once, or click on in FreeShow yourself.")
            elif song and t is None:
                problems.append("This show contains no text.")
            sung = None
            if est and t and t.last_sung is not None:
                sung = self.current if self.current in t.copies(est.sung_step) else est.sung_step
            return {
                "auto": self.auto,
                "program": self.cfg.program,
                "sublines": sublines,
                "song": None if song is None else {"key": f"{song.id}/{song.layout}/{id(song)}", "name": song.name},
                "current": self.current,
                "next": nxt,
                "sung": sung,
                "progress": round(est.progress, 2) if est else 0,
                "confidence": round(est.confidence, 2) if est else 0,
                "suggestion": self.suggestion,
                "heard": self.heard,
                "level": round(self.level_db, 1),
                "compute_ms": round(self.compute_ms),
                "click_ms": self.click_ms,
                "lead": self.cfg.lead_seconds,
                "lines": self.cfg.lines_per_step,
                "channel": self.cfg.audio_channel,
                "device": self.source.name if self.source else "",
                "problems": problems,
            }

    def steps(self) -> list[dict]:
        with self.lock:
            if self.song is None:
                return []
            return [{"text": s.text, "group": s.group, "slide": s.pos.index, "hidden": s.passthrough}
                    for s in self.song.steps]
