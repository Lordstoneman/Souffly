"""Imitation of SongBeamer's OSC interface for tests, based on its OSC documentation."""
from __future__ import annotations

import socket
import threading

from souffly.songbeamer import pack, unpack


class FakeSongBeamer:
    def __init__(self, path: str, captions: list[str], version: str = "6.17a", drop: int = 0, unknown=()):
        self.path, self.captions, self.version = str(path), captions, version
        self.page, self.state = 1, 2
        self.languages, self.primary, self.item = "", 1, 0
        self.drop = drop  # ignore this many packets first
        self.unknown = set(unknown)  # addresses that are not answered
        self.log: list[tuple] = []
        self.asked: list[str] = []
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self._open = True
        threading.Thread(target=self._serve, daemon=True).start()

    def close(self):
        self._open = False
        self.sock.close()

    def _serve(self):
        while self._open:
            try:
                data, sender = self.sock.recvfrom(65536)
            except OSError:
                return
            if self.drop:
                self.drop -= 1
                continue
            address, args = unpack(data)
            if args:
                self.log.append((address, *args))
                if address == "/presentation/page" and 1 <= args[0] <= len(self.captions):
                    self.page = args[0]
                continue  # SongBeamer does not confirm changes made through OSC
            self.asked.append(address)
            reply = self.answer(address)
            if reply is not None and address not in self.unknown:
                try:
                    self.sock.sendto(pack(address, *reply), sender)
                except OSError:
                    return

    def answer(self, address: str):
        parts = address.split("/")
        if address == "/xinfo":
            return "192.168.0.28", "osc-server", "SongBeamer", self.version
        if parts[2:3] == ["pages"]:
            number = int(parts[3])
            known = self.version >= "6.17" and 1 <= number <= len(self.captions)
            return (self.captions[number - 1],) if known else None
        values = {
            "/presentation/state": self.state, "/presentation/page": self.page,
            "/presentation/pagecount": len(self.captions), "/presentation/filename": self.path,
            "/presentation/pagecaption": self.captions[self.page - 1] if self.captions else "",
            "/presentation/primarylanguage": self.primary, "/presentation/languages": self.languages,
            "/playlist/itemindex": self.item,
        }
        return (values[address],) if address in values else None
