"""Decides whether to actually switch. Kept apart from the tracker so that it can be tested."""
from __future__ import annotations

from .song import Song
from .tracker import Estimate, Tracker


class Decider:
    def __init__(self, song: Song, next_threshold: float = 0.5, jump_threshold: float = 0.8,
                 blank_after: float = 2.5):
        self.song = song
        self.next_threshold = next_threshold
        self.jump_threshold = jump_threshold
        self.blank_after = blank_after
        self._wanted: tuple[int, float] | None = None  # desired step and since when

    def decide(self, est: Estimate, tracker: Tracker, current: int, now: float,
               delay: float = 0.0) -> int | None:
        """Target step, or None for "stay". delay: hold back regular switches by this many seconds."""
        target, natural = self._choose(est, tracker, current, now)
        if target is None:
            self._wanted = None
            return None
        if self._wanted is None or self._wanted[0] != target:
            self._wanted = target, now
        if natural and now - self._wanted[1] < delay:
            return None
        self._wanted = None
        return target

    def _choose(self, est, tracker, current, now) -> tuple[int | None, bool]:
        steps = self.song.steps
        if tracker.last_sung is None:
            return None, False

        following = current + 1
        pause_planned = steps[current].blank or (
            following < len(steps) and steps[following].blank and not steps[following].passthrough)

        # The obvious next text, even if it appears several times in a row
        natural = [self.song.next_text(current), tracker.successor(current)[0]]
        for n in natural:
            if n is None or n == current:
                continue
            meant = est.step == n or (n in tracker.copies(est.step) and current not in tracker.copies(est.step))
            if pause_planned:
                # Do not run ahead around a blank slide, only switch once the text has really begun
                meant = tracker.begun(n) >= self.next_threshold
            if meant and (pause_planned or est.confidence >= self.next_threshold):
                return n, True
        if pause_planned and not steps[current].blank and now - tracker.last_sung >= self.blank_after \
                and tracker.finished(current) >= 0.5:
            return following, False
        if est.step == current or current in tracker.copies(est.step):
            return None, False
        if pause_planned and est.step in natural:
            return None, False
        if steps[current].blank and tracker.finished(est.step) >= 0.5:
            return None, False  # the text before this empty slide is over, nothing new has begun
        return (tracker.nearest(est.step, current) if est.confidence >= self.jump_threshold else None), False
