"""Follows the position in the known lyrics without recognizing words first.

The acoustic model provides probabilities for word pieces every 80 ms. The tracker uses them to test
every position in the lyrics directly: how well does the sound fit if this is being sung right now?
Even half a word shifts the probabilities, and a misheard word does not throw it off track.

The state is the number of characters sung so far in the whole text. There are two assumptions:

* Jumps happen almost only at the end of a line or section, and mostly to the start of a section.
* If someone is singing but nothing is recognized, the position still moves on slowly.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np

from .song import Song

FRAME = 0.08  # seconds per model frame
DEAF = 10.0  # keep moving this many seconds without recognized words, after that it is probably an interlude
FAR_COPY = 0.15  # jump target far away although the same text also exists nearby
CHARS_PER_SECOND = 9.0  # typical singing speed, only used for the lead time


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c) and c not in "'’`")
    return " ".join(re.sub(r"[^\w]+|_", " ", text).split())


@dataclass
class Estimate:
    step: int  # step that should be visible now
    confidence: float
    sung_step: int  # step that is being sung
    sung_confidence: float
    progress: float  # 0..1 within sung_step


class Tracker:
    def __init__(self, song: Song, pieces: list[str], transitions=None,
                 trust: float = 0.5, floor: float = 0.01, substitute: float = 0.05,
                 drift: float = 0.07, stray: float = 5e-4, jump: float = 0.3):
        self.song = song
        self.trust, self.floor = trust, floor
        self.drift, self.stray, self.jump = drift, stray, jump

        text = ""
        self.starts: dict[int, int] = {}
        self.ends: dict[int, int] = {}
        self.text_of: dict[int, str] = {}
        self.words: dict[int, list[int]] = {}  # character position of each word start
        for i, step in enumerate(song.steps):
            line = normalize(step.text)
            if not line:
                continue
            self.starts[i] = len(text)
            text += " " + line
            self.ends[i] = len(text)
            self.text_of[i] = line
            self.words[i] = [self.starts[i] + m.start() for m in re.finditer(r"\S+", line)]
        self.text_steps = list(self.starts)
        self.size = len(text)
        self.last_sung: float | None = None  # when something matching the lyrics was last heard
        if not text:
            return

        # All ways to assemble the lyrics from word pieces
        index = {p: k for k, p in enumerate(pieces)}
        longest = max(map(len, pieces), default=1)
        arcs = [(c, c + n, index[text[c : c + n]]) for c in range(self.size)
                for n in range(1, min(longest, self.size - c) + 1) if text[c : c + n] in index]
        self._from, self._to, self._piece = np.array(arcs, dtype=np.int64).reshape(-1, 3).T
        length = self._to - self._from
        self._substitute = np.where((length >= 2) & (length <= 4), substitute, 0.0)

        self._prepare_jumps()
        self.set_transitions(transitions or {})
        self.anchor(self.text_steps[0])

    @property
    def usable(self) -> bool:
        return self.size > 0

    # --- Prior knowledge ---------------------------------------------------------------------

    def _prepare_jumps(self) -> None:
        steps = self.song.steps
        target = np.zeros(self.size + 1)
        self._leave = np.zeros(self.size + 1)  # probability of a jump when reaching the end of a line
        prev = None
        for i in self.text_steps:
            new_slide = prev is None or steps[prev].pos.index != steps[i].pos.index
            new_section = new_slide and (prev is None or steps[prev].group != steps[i].group)
            target[self.starts[i]] += 1.0 if new_section else 0.5 if new_slide else 0.15
            if prev is not None:
                self._leave[self.ends[prev]] = self.jump * (1.0 if new_section else 0.15)
            prev = i
        self._leave[self.ends[prev]] = self.jump
        self._base_target = target
        self._waiting = np.zeros(self.size, dtype=bool)
        self._waiting[list(self.starts.values())] = True
        self.focus(self.text_steps[0])

    def focus(self, step: int) -> None:
        """Remembers what is visible. If a text appears several times, the nearby copy is meant."""
        target = self._base_target.copy()
        for i in self.text_steps:
            copies = self.copies(i)
            if i != min(copies, key=lambda k: (abs(k - step), k)):
                target[self.starts[i]] *= FAR_COPY
        self._target = target / target.sum()

    def set_transitions(self, transitions: dict[tuple[int, int], int]) -> None:
        """Learned transitions: (from step, to step) -> count."""
        self._learned: list[tuple[int, int, float]] = []
        self._best: dict[int, tuple[int, float]] = {}
        by_from: dict[int, dict[int, int]] = {}
        for (a, b), n in transitions.items():
            if a in self.ends and b in self.starts:
                by_from.setdefault(a, {})[b] = n
        for a, targets in by_from.items():
            total = sum(targets.values()) + 1.0  # +1 for the order in the layout
            natural = self.song.next_text(a)
            probs = {natural: 1.0 / total} if natural is not None else {}  # first: wins a tie
            for b, n in targets.items():
                probs[b] = probs.get(b, 0.0) + n / total
            self._best[a] = max(probs.items(), key=lambda kv: kv[1])
            self._learned += [(self.ends[a], self.starts[b], p) for b, p in probs.items() if b != natural]

    def successor(self, step: int) -> tuple[int | None, float]:
        """The guess which text comes next."""
        return self._best.get(step) or (self.song.next_text(step), 1.0)

    def anchor(self, step: int, strength: float = 0.9) -> None:
        """Moves the position to the start of a step, e.g. after a manual click."""
        if not self.usable:
            return
        at = step if step in self.starts else self.song.next_text(step)
        c = self.starts[at] if at is not None else self.size
        self._rest = self._target * (1 - strength)
        self._rest[c] += strength
        self._arc = np.zeros(len(self._from))
        self.belief = self._rest.copy()

    # --- Filter ------------------------------------------------------------------------------

    def _frame(self, rest, arc, logp, voice):
        """One model frame. logp: [nothing new, unknown piece, word pieces ...]"""
        p = np.exp(logp * self.trust)
        stay = max(p[0], self.floor**self.trust)
        something = max(0.0, 1.0 - np.exp(logp[0])) ** self.trust

        arrived = np.bincount(self._to, arc, self.size + 1)
        leaving = arrived * self._leave
        arrived -= leaving
        for a, b, prob in self._learned:
            moved = (arrived[a] + leaving[a]) * prob
            arrived[a] *= 1 - prob
            leaving[a] *= 1 - prob
            arrived[b] += moved
        here = rest + arrived

        source = here[self._from] + arc
        heard = p[2 + self._piece] * source
        new_arc = heard + self._substitute * something * source
        new_rest = stay * here
        slide = (0.02 + self.drift) * voice * new_rest[:-1]
        slide[self._waiting] *= 0.3  # singers often simply wait before a line
        new_rest[:-1] -= slide
        new_rest[1:] += slide
        new_rest += stay * (leaving.sum() + self.stray * here.sum()) * self._target

        total = new_rest.sum() + new_arc.sum()
        return new_rest / total, new_arc / total, heard / total

    def advance(self, now: float, fresh, tail, voice_fresh, voice_tail) -> None:
        """fresh: new frames that count for good. tail: latest frames, only used for the estimate.

        The last frames are unreliable because the model has not heard what follows. They are computed
        again next time with more context. now is the time at the end of tail.
        """
        t = now - (len(fresh) + len(tail)) * FRAME
        for logp, v in zip(fresh, voice_fresh):
            t += FRAME
            self._rest, self._arc, heard = self._frame(self._rest, self._arc, logp, v if self._recent(t) else 0.0)
            self._listen(t, heard)
        rest, arc = self._rest, self._arc
        for logp, v in zip(tail, voice_tail):
            t += FRAME
            rest, arc, heard = self._frame(rest, arc, logp, v if self._recent(t) else 0.0)
            self._listen(t, heard)
        self.belief = rest + np.bincount(self._to, arc, self.size + 1)

    def _recent(self, t: float) -> bool:
        return self.last_sung is not None and t - self.last_sung < DEAF

    def _listen(self, t: float, heard) -> None:
        if heard.sum() > 0.3:
            self.last_sung = t

    # --- Evaluation ---------------------------------------------------------------------------

    def estimate(self, lead: float = 0.0) -> Estimate | None:
        """Which step should be visible now?

        The switch happens as soon as the last word of the line begins, or earlier by lead.
        """
        if not self.usable:
            return None
        show = np.zeros(len(self.song.steps))
        sung = np.zeros(len(self.song.steps))
        early = max(0.0, lead) * CHARS_PER_SECOND
        for i in self.text_steps:
            a, b = self.starts[i], self.ends[i]
            cut = int(max(a + 0.4 * (b - a), self.words[i][-1] + 1 - early))
            here, leaving = self.belief[a:cut].sum(), self.belief[cut:b].sum()
            show[i] += here
            sung[i] = here + leaving
            following = self.successor(i)[0]
            show[i if following is None else following] += leaving
        show[self.text_steps[-1]] += self.belief[-1]

        s = self._pool(sung)[0]
        a, b = self.starts[s], self.ends[s]
        progress = float(np.argmax(self.belief[a:b]) / max(1, b - a))

        self._shown = show
        step, confidence = self._pool(show)
        return Estimate(step, confidence, s, self._pool(sung)[1], progress)

    def _pool(self, mass) -> tuple[int, float]:
        """Most likely step. Identical text (chorus) is pooled, otherwise every copy would look uncertain."""
        same: dict[str, float] = {}
        for i in self.text_steps:
            same[self.text_of[i]] = same.get(self.text_of[i], 0.0) + mass[i]
        text = max(same, key=same.get)
        return max((i for i in self.text_steps if self.text_of[i] == text), key=lambda i: mass[i]), float(same[text])

    def nearest(self, step: int, current: int) -> int:
        """The copy of step that fits the current position best."""
        best = self._shown[step]
        likely = [i for i in self.copies(step) if self._shown[i] >= 0.3 * best]
        return min(likely, key=lambda i: abs(i - current))

    def begun(self, step: int) -> float:
        """Probability that this text is being sung, not just that it is up next."""
        return float(sum(self.belief[self.starts[i] + 4 : self.ends[i] + 1].sum() for i in self.copies(step)))

    def finished(self, step: int) -> float:
        """Probability that the text was sung up to its last word and nothing new has started."""
        return float(sum(self.belief[self.words[i][-1] + 1 : self.ends[i] + 4].sum() for i in self.copies(step)))

    def copies(self, step: int) -> list[int]:
        """All steps with the same text."""
        text = self.text_of.get(step)
        return [i for i in self.text_steps if self.text_of[i] == text]
