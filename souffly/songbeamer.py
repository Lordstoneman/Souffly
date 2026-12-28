"""Connection to SongBeamer through OSC (UDP port 10023).

Enable it in SongBeamer under Extras > Midi / OSC Setup > OSC.
SongBeamer reports the song file and the page number. The lyrics are read from the file itself.
"""
from __future__ import annotations

import re
import socket
import struct
import threading
import time
from pathlib import Path

from .presenter import Output, PresenterError
from .sng import Sng, agrees, decode
from .song import Position, Song, Step

FILE, PAGE, COUNT = "/presentation/filename", "/presentation/page", "/presentation/pagecount"
STATE, CAPTION = "/presentation/state", "/presentation/pagecaption"
PRIMARY, LANGUAGES, ITEM = "/presentation/primarylanguage", "/presentation/languages", "/playlist/itemindex"
SHOWS_PAGE = (2, "2", "page")


# --- OSC messages ---

def _pad(data: bytes) -> bytes:
    return data + bytes(4 - len(data) % 4)


def pack(address: str, *args) -> bytes:
    tags, body = ",", b""
    for a in args:
        if isinstance(a, int):
            tags, body = tags + "i", body + struct.pack(">i", a)
        else:
            tags, body = tags + "s", body + _pad(str(a).encode())
    return _pad(address.encode()) + _pad(tags.encode()) + body


def unpack(data: bytes) -> tuple[str, list]:
    def text(at: int) -> tuple[str, int]:
        end = data.index(0, at)
        return data[at:end].decode(errors="replace"), (end + 4) & ~3

    address, at = text(0)
    if at >= len(data):
        return address, []
    tags, at = text(at)
    args: list = []
    for t in tags[1:]:
        if t == "s":
            value, at = text(at)
        elif t in "ifr":
            value = struct.unpack_from(">f" if t == "f" else ">i", data, at)[0]
            at += 4
        elif t in "dh":
            value = struct.unpack_from(">d" if t == "d" else ">q", data, at)[0]
            at += 8
        else:
            break
        args.append(value)
    return address, args


class SongBeamer:
    name = "SongBeamer"
    has_sublines = False

    def __init__(self, host: str = "127.0.0.1", port: int = 10023, folder: str = "", language: int = 0,
                 timeout: float = 1.2):
        self.address = host, port
        self.folder = folder
        self.language = language
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()  # one question at a time
        self._version: tuple[int, int] | None = None
        self._silent: set[str] = set()  # addresses this version does not know
        self._captions: tuple[tuple, list[str] | None] | None = None
        self._seen: dict[int, str] = {}  # verse markers noticed while pages were on screen
        self._seen_for: tuple = ()
        self._last: tuple = ()
        self._pages: list | None = None  # of the song that was built last
        self._doubts = 0

    # --- Talking ---

    def _connect(self) -> socket.socket:
        if self._sock is None:
            try:
                info = socket.getaddrinfo(*self.address, socket.AF_INET, socket.SOCK_DGRAM)[0]
                self._sock = socket.socket(*info[:2])
                self._sock.connect(info[4])
            except OSError as e:
                self._sock = None
                raise PresenterError(f"The address {self.address[0]} for SongBeamer is not valid.") from e
        return self._sock

    def _ask(self, *addresses: str, optional: tuple[str, ...] = (), timeout: float | None = None) -> dict:
        """Current values. Optional ones are missing from the result if SongBeamer does not know them."""
        optional = tuple(a for a in optional if a not in self._silent)
        with self._lock:
            sock = self._connect()
            try:
                sock.setblocking(False)
                for _ in range(1000):  # late answers to earlier questions
                    try:
                        sock.recv(65536)
                    except BlockingIOError:
                        break
                    except OSError:
                        continue  # leftover "port unreachable" from last time
                got, refused = {}, False
                end = time.monotonic() + (timeout or self.timeout)
                while time.monotonic() < end and not refused:
                    missing = [a for a in (*addresses, *optional) if a not in got]
                    if not missing or (got and all(a in got for a in addresses) and time.monotonic() > end - 0.6):
                        break
                    for a in missing:
                        sock.send(pack(a))
                    retry = min(end, time.monotonic() + 0.3)  # UDP may lose something, so ask again
                    while missing and (left := retry - time.monotonic()) > 0:
                        sock.settimeout(left)
                        try:
                            address, args = unpack(sock.recv(65536))
                        except TimeoutError:
                            break
                        except (ValueError, struct.error):
                            continue
                        if address in missing and args:
                            got[address] = args if address == "/xinfo" else args[0]
                            missing.remove(address)
            except OSError:
                refused = True  # nobody is listening on that port
        if refused or (not got and "/xinfo" not in addresses and not self._alive()):
            raise PresenterError("SongBeamer cannot be reached. Is it running, and is OSC enabled "
                                 "(Extras > Midi / OSC Setup > OSC)?")
        if all(a in got for a in addresses):
            self._silent.update(a for a in optional if a not in got)
        return got

    def _alive(self) -> bool:
        try:
            info = self._ask("/xinfo", timeout=0.7).get("/xinfo")
        except PresenterError:
            return False
        if info is None:
            return False
        m = re.match(r"(\d+)\.(\d+)", str(info[-1]))
        self._version = (int(m[1]), int(m[2])) if m else (0, 0)
        return True

    # --- Reading ---

    def output(self) -> Output | None:
        """What is being shown right now. None if the screen is blank or shows something other than a song."""
        got = self._ask(STATE, FILE, PAGE, COUNT, optional=(CAPTION, ITEM))
        out = self._read(got)
        if out is None or not all(a in got for a in (COUNT, STATE)):
            return None
        song = out.show_id, int(got[COUNT]), got.get(ITEM)
        if song != self._seen_for:
            self._seen_for, self._seen, self._last = song, {}, ()
        page = out.pos.index + 1
        now = page, str(got.get(CAPTION) or "").strip()
        if now == self._last and now[1] and self._seen.get(page) != now[1]:  # twice, because the page may just change
            self._seen[page] = now[1]
            if self._pages and not agrees(self._pages, self._seen):
                self._doubts += 1  # wrong assumption: arrange the pages again
                self._captions = None
        self._last = now
        return Output(out.show_id, None, out.pos, f"{song[1:]}/{self._doubts}")

    @staticmethod
    def _read(got: dict) -> Output | None:
        path = str(got.get(FILE) or "")
        page = int(got.get(PAGE) or 0)
        if got.get(STATE, 2) not in SHOWS_PAGE or not path.lower().endswith(".sng") or page < 1:
            return None
        return Output(path, None, Position(page - 1))

    def _open(self, path: str) -> str:
        name = re.split(r"[\\/]", path)[-1]
        try:
            if self.folder:  # SongBeamer runs on a different computer
                found = next((p for p in Path(self.folder).expanduser().rglob("*.sng") if p.name == name), None)
                if found is None:
                    raise PresenterError(f'"{name}" is not in {self.folder} (songbeamer_folder in config.json).')
                return decode(found.read_bytes())
            return decode(Path(path).read_bytes())
        except OSError as e:
            raise PresenterError(f'The song file "{name}" cannot be read. If SongBeamer runs on another computer, enter '
                                 "the folder with the songs as songbeamer_folder in config.json.") from e

    def show(self, show_id: str) -> dict:
        self._silent.clear()  # an answer may just have been lost
        got = self._ask(FILE, COUNT, optional=(PRIMARY, LANGUAGES))
        if got.get(FILE) != show_id or COUNT not in got:
            raise PresenterError("SongBeamer is just switching to another song.")
        count, text = int(got[COUNT]), self._open(show_id)
        return {
            "text": text,
            "count": count,
            "languages": re.sub(r"[^1-4]", "", str(got.get(LANGUAGES) or "")),
            "primary": int(got.get(PRIMARY) or 1),
            "captions": self._all_captions(show_id, text, count),
            "seen": dict(self._seen),
            "doubts": self._doubts,
        }

    def _all_captions(self, show_id: str, text: str, count: int) -> list[str] | None:
        """Verse markers of all pages. SongBeamer answers this from version 6.17 on."""
        key = show_id, hash(text), self._seen_for, self._doubts
        if self._captions and self._captions[0] == key:
            return self._captions[1]
        if self._version is None and not self._alive():
            return None
        captions = None
        if self._version >= (6, 17) and count:
            wanted = [f"/presentation/pages/{i}/caption" for i in range(1, count + 1)]
            got = {}
            for i in range(0, count, 16):
                got.update(self._ask(*wanted[i:i + 16]))
            if all(a in got for a in wanted):
                captions = [str(got[a]) for a in wanted]
        self._captions = key, captions
        return captions

    @staticmethod
    def changed(old: dict, new: dict) -> bool:
        return any(old.get(k) != new.get(k) for k in ("text", "count", "languages", "primary", "captions", "doubts"))

    def build(self, show_id: str, raw: dict, layout: str | None = None, lines_per_step: int = 0) -> Song:
        sng = Sng(raw["text"])
        shown = raw["languages"]
        language = self.language or raw["primary"]
        if shown and str(language) not in shown and not self.language:
            language = int(shown[0])
        language = min(language, sng.languages)
        pages = self._pages = sng.resolve(raw["count"], shown, language, raw["captions"], raw["seen"])
        name = sng.title or re.sub(r"\.sng$", "", re.split(r"[\\/]", show_id)[-1], flags=re.I)
        if pages is None:
            hint = "" if (self._version or (0, 0)) >= (6, 17) else " SongBeamer 6.17 or newer also works without saving."
            raise PresenterError(f'The pages of "{name}" do not match its file. Please save the song with its verse '
                                 f"order in SongBeamer.{hint}")
        song = Song(show_id, "", name)
        song.steps = [Step(Position(i), p.text, p.marker) for i, p in enumerate(pages)]
        return song

    # --- Controlling ---

    def goto(self, song: Song, current: int, target: int) -> None:
        """Jumps straight to the page. Nothing is asked first, so this takes no time."""
        try:
            self._connect().send(pack(PAGE, song.steps[target].pos.index + 1))
        except OSError:
            pass  # reported by the next question

    def settle(self, song: Song, target: int, timeout: float = 0.8, stop=lambda: False) -> Output | None:
        """Waits until SongBeamer shows target. Returns the last output seen."""
        end = time.monotonic() + timeout
        while True:
            out = self._read(self._ask(FILE, PAGE))
            if stop() or time.monotonic() > end or (out and (out.show_id != song.id or song.find(out.pos) == target)):
                return out
            time.sleep(0.03)

    def measure_lines(self, song: Song) -> int:
        raise PresenterError("SongBeamer has no sublines, there is nothing to measure.")
