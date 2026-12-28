"""Audio sources: microphone/mixer, or a file that is played in real time."""
from __future__ import annotations

import subprocess
import threading
import time

import numpy as np


class Stream:
    """Hands audio from the device to the recognition and wakes it as soon as there is something new."""

    def __init__(self, rate: int, max_seconds: float = 5.0):
        self.rate = rate
        self._chunks: list[np.ndarray] = []
        self._size = 0
        self._limit = int(rate * max_seconds)
        self._ready = threading.Condition()

    def write(self, x: np.ndarray) -> None:
        with self._ready:
            self._chunks.append(x)
            self._size += len(x)
            while self._size - len(self._chunks[0]) > self._limit:  # recognition is stuck: drop old audio
                self._size -= len(self._chunks.pop(0))
            self._ready.notify()

    def read(self, timeout: float) -> np.ndarray:
        """Everything new. Empty if nothing arrived within timeout."""
        with self._ready:
            if not self._chunks:
                self._ready.wait(timeout)
            chunks, self._chunks, self._size = self._chunks, [], 0
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def parse_channels(text: str, available: int) -> list[int]:
    """"1+3" -> [0, 2]. Invalid channels are dropped, channel 1 is the fallback."""
    wanted = {int(p) - 1 for p in str(text).replace(",", "+").split("+") if p.strip().isdigit()}
    return sorted(c for c in wanted if 0 <= c < available) or [0]


class MicSource:
    def __init__(self, device=None, channels: str = "1"):
        import sounddevice as sd

        if device is None:
            device = _fast_default(sd)
        info = sd.query_devices(device, "input")
        picks = parse_channels(channels, info["max_input_channels"])
        rate = int(info["default_samplerate"])
        self.name = info["name"]
        self.stream = Stream(rate)
        self._last_block = time.monotonic()

        def callback(data, frames, t, status):
            self.stream.write(data[:, picks].mean(axis=1))
            self._last_block = time.monotonic()

        self._stream = sd.InputStream(device=device, channels=max(picks) + 1, samplerate=rate, dtype="float32",
                                      blocksize=int(rate * 0.02), latency="low", callback=callback)
        self._stream.start()

    @property
    def alive(self) -> bool:
        return self._stream.active and time.monotonic() - self._last_block < 3

    def close(self) -> None:
        self._stream.close()


def _fast_default(sd):
    """WASAPI instead of MME on Windows: same hardware, but much less delay."""
    for api in sd.query_hostapis():
        if "WASAPI" in api["name"] and api["default_input_device"] >= 0:
            return api["default_input_device"]
    return None


class FileSource:
    """Feeds in an audio file silently in real time. For trying things out without a band. Needs ffmpeg."""

    def __init__(self, path: str, rate: int = 16000):
        cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"]
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        self.name = str(path)
        self.stream = Stream(rate)
        self._data = np.frombuffer(raw, dtype=np.float32)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._play, daemon=True)
        self._thread.start()

    def _play(self) -> None:
        block = self.stream.rate // 50
        start = time.monotonic()
        for i in range(0, len(self._data), block):
            wait = start + i / self.stream.rate - time.monotonic()
            if self._stop.wait(max(0, wait)):
                return
            self.stream.write(self._data[i : i + block])

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def close(self) -> None:
        self._stop.set()


def input_devices() -> list[dict]:
    """Inputs. Windows lists every device several times, only the fast drivers are kept."""
    import sounddevice as sd

    apis = [a["name"] for a in sd.query_hostapis()]
    fast = [a for a in apis if "WASAPI" in a or "ASIO" in a]
    return [{"id": i, "name": d["name"] + (f" · {apis[d['hostapi']]}" if len(fast or apis) > 1 else ""),
             "channels": d["max_input_channels"]}
            for i, d in enumerate(sd.query_devices())
            if d["max_input_channels"] > 0 and (not fast or apis[d["hostapi"]] in fast)]
