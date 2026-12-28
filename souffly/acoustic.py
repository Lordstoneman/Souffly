"""Acoustic model: how likely is each word piece in every 80 ms frame?

NVIDIA FastConformer CTC (German, English, Spanish, French), 130 MB, runs on the CPU.
"""
from __future__ import annotations

import hashlib
import math
import os
import shutil
import ssl
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from .tracker import normalize

RATE = 16000
FRAME_SAMPLES = 1280  # 80 ms

NAME = "sherpa-onnx-nemo-fast-conformer-ctc-en-de-es-fr-14288-int8"
URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{NAME}.tar.bz2"
SHA256 = "ea7434ecff117272a70b8a60b70cfc2f04b9b07553aa0ecb91065b69c7b91ec5"


class AcousticModel:
    def __init__(self, model_dir: Path, threads: int = 0):
        # ONNX Runtime sends usage data to Microsoft by default. Souffly stays local.
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # must be set before the import (Linux, Mac)
        import onnxruntime as ort

        ort.disable_telemetry_events()  # Windows
        model_dir = Path(model_dir)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads or max(1, min(4, (os.cpu_count() or 2) // 2))
        options.inter_op_num_threads = 1
        # Load as bytes, so that non-ASCII characters in the path (C:\\Users\\Jörg) cannot cause trouble
        model = (model_dir / "model.int8.onnx").read_bytes()
        self._session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
        lines = (model_dir / "tokens.txt").read_text(encoding="utf-8").splitlines()
        self.tokens = [line.rsplit(" ", 1)[0].replace("\u2581", " ") for line in lines if line]
        self._blank = len(self.tokens) - 1
        self._window = np.zeros(512, dtype=np.float32)
        self._window[56:456] = np.hanning(400)
        self._mel = _mel_filters().T

    def __call__(self, samples: np.ndarray) -> np.ndarray:
        """Log probabilities (frames x tokens) for 16 kHz audio. The last frame ends where the audio ends."""
        features = self._features(samples)
        return self._session.run(None, {
            "audio_signal": features.T[None],
            "length": np.array([len(features)], dtype=np.int64),
        })[0][0]

    def _features(self, x: np.ndarray) -> np.ndarray:
        """Log-mel spectrogram as in NVIDIA NeMo."""
        x = np.append(x[:1], x[1:] - 0.97 * x[:-1]).astype(np.float32)
        x = np.pad(x, 256)
        frames = np.lib.stride_tricks.sliding_window_view(x, 512)[::160] * self._window
        power = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32) ** 2
        mel = np.log(power @ self._mel + 2.0**-24)
        return ((mel - mel.mean(0)) / (mel.std(0, ddof=1) + 1e-5)).astype(np.float32)

    def text(self, logprobs: np.ndarray) -> str:
        """What the model hears without knowing the lyrics. For display only."""
        out, last = [], self._blank
        for i in logprobs.argmax(1):
            if i != last and i != self._blank:
                out.append(self.tokens[i])
            last = i
        return "".join(out).strip()


class Vocabulary:
    """Groups the model tokens into the word pieces that occur in a song."""

    def __init__(self, tokens: list[str], texts: list[str]):
        whole = " " + " ".join(normalize(t) for t in texts)
        forms = []
        for token in tokens[1:-1]:
            form = normalize(token)
            forms.append(" " + form if form and token.startswith(" ") else form)
        self.pieces = sorted({f for f in forms if f and f in whole})
        index = {p: k + 2 for k, p in enumerate(self.pieces)}
        # Column 0: nothing new (including punctuation), column 1: pieces that are not in the lyrics
        columns = [1] + [index.get(f, 1) if f else 0 for f in forms] + [0]
        self._matrix = np.zeros((len(tokens), len(self.pieces) + 2), dtype=np.float32)
        self._matrix[np.arange(len(tokens)), columns] = 1.0

    def __call__(self, logprobs: np.ndarray) -> np.ndarray:
        return np.log(np.exp(logprobs) @ self._matrix + 1e-9)


class Resampler:
    """Converts the stream from the audio device (44.1 or 48 kHz) to 16 kHz on the fly."""

    TAPS = 24  # zero crossings per side

    def __init__(self, rate: int):
        g = math.gcd(rate, RATE)
        self._up, self._down = RATE // g, rate // g
        scale = min(1.0, RATE / rate) * 0.95
        self._half = int(math.ceil(self.TAPS / scale))
        t = np.arange(-self._half, self._half + 1)[None, :] - np.arange(self._up)[:, None] / self._up
        self._filters = (scale * np.sinc(scale * t) * (0.5 + 0.5 * np.cos(np.pi * np.clip(t / (self._half + 1), -1, 1)))
                         ).astype(np.float32)
        self._tail = np.zeros(self._half, dtype=np.float32)
        self._offset = -self._half  # input index of _tail[0]
        self._next = 0  # next output index

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self._up == self._down:
            return x
        buf = np.concatenate([self._tail, x])
        end = self._offset + len(buf)
        n = np.arange(self._next, max(self._next, ((end - self._half - 1) * self._up) // self._down + 1))
        if len(n):
            position = n * self._down
            base, phase = position // self._up, position % self._up
            idx = (base - self._offset - self._half)[:, None] + np.arange(2 * self._half + 1)
            out = np.einsum("ij,ij->i", buf[idx], self._filters[phase])
            self._next = int(n[-1]) + 1
        else:
            out = np.zeros(0, dtype=np.float32)
        keep = max(0, (self._next * self._down) // self._up - self._half - self._offset)
        self._tail = buf[keep:]
        self._offset += keep
        return out


class VoiceLevel:
    """Rates from 0 to 1 whether a frame contains singing, relative to the level of the last 20 seconds."""

    def __init__(self):
        self._history: list[float] = []

    def __call__(self, frame: np.ndarray) -> float:
        db = 10 * math.log10(float(np.mean(frame**2)) + 1e-10)
        self._history = self._history[-249:] + [db]
        low, high = np.quantile(self._history, [0.1, 0.95])
        if high - low <= 8:
            return 0.0
        return float(np.clip((db - low - 0.35 * (high - low)) / (0.25 * (high - low)), 0, 1))


def _mel_filters(bands: int = 80, size: int = 512) -> np.ndarray:
    """Slaney mel filter bank."""
    step = math.log(6.4) / 27
    top = 15 + math.log(RATE / 2 / 1000) / step
    mel = np.linspace(0, top, bands + 2)
    hz = np.where(mel < 15, mel * 200 / 3, 1000 * np.exp((mel - 15) * step))
    bins = np.linspace(0, RATE / 2, size // 2 + 1)
    ramps = hz[:, None] - bins
    width = np.diff(hz)
    filters = np.maximum(0, np.minimum(-ramps[:-2] / width[:-1, None], ramps[2:] / width[1:, None]))
    return (filters * (2 / (hz[2:] - hz[:-2]))[:, None]).astype(np.float32)


# --- Download ---------------------------------------------------------------------------------


def model_ready(model_dir: Path) -> bool:
    return all((Path(model_dir) / n).exists() for n in ("model.int8.onnx", "tokens.txt"))


class _HashingReader:
    def __init__(self, raw, total: int):
        self.raw, self.total, self.done, self.sha = raw, total, 0, hashlib.sha256()

    def read(self, n: int = -1) -> bytes:
        data = self.raw.read(n)
        self.sha.update(data)
        self.done += len(data)
        if self.total and sys.stdout.isatty():
            print(f"\r  {self.done / 1e6:5.0f} / {self.total / 1e6:.0f} MB", end="", flush=True)
        return data


def _open_url(url: str):
    """HTTPS using the certificates of the operating system.

    On Windows, plain Python only sees root certificates that were used there before, and otherwise
    fails with CERTIFICATE_VERIFY_FAILED. truststore lets Windows do the verification.
    """
    try:
        import truststore

        context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        context = ssl.create_default_context()
    return urllib.request.urlopen(url, timeout=60, context=context)


def download_model(model_dir: Path) -> None:
    """Downloads the model and unpacks it on the fly, without storing the archive.

    If the archive is already next to the target folder (downloaded by hand), it is used instead.
    """
    model_dir = Path(model_dir)
    archive = model_dir.with_name(model_dir.name + ".tar.bz2")
    tmp = model_dir.with_name(model_dir.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        free = shutil.disk_usage(tmp).free
        if free < 4e8:
            raise SystemExit(f"Not enough disk space: {free / 1e6:.0f} MB free, about 400 MB needed.")
        if archive.exists():
            print(f"Unpacking {archive}")
            with open(archive, "rb") as f:
                _unpack(f, archive.stat().st_size, tmp)
        else:
            print(f"Downloading model (about 100 MB) from {URL}")
            with _open_url(URL) as resp:
                _unpack(resp, int(resp.headers.get("Content-Length") or 0), tmp)
        shutil.rmtree(model_dir, ignore_errors=True)
        tmp.rename(model_dir)
    except (OSError, EOFError, tarfile.TarError, ValueError) as e:
        raise SystemExit(
            f"\nThe model could not be loaded: {e}\n\n"
            f"Just try again. If it still fails, download it in your browser:\n{URL}\n"
            f"Put the unchanged file into this folder and run the setup again:\n{archive.parent}"
        ) from None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _unpack(raw, size: int, target: Path) -> None:
    reader = _HashingReader(raw, size)
    with tarfile.open(fileobj=reader, mode="r|bz2") as tar:
        for member in tar:
            if member.isfile() and "test_wavs" not in member.name:
                with tar.extractfile(member) as src, open(target / Path(member.name).name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    while reader.read(1 << 16):
        pass
    print()
    if reader.sha.hexdigest() != SHA256:
        raise ValueError("The checksum does not match, the file is damaged or incomplete.")
