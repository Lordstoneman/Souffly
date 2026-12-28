"""Reads SongBeamer songs (.sng) and works out which text is on which page.

SongBeamer only reports page numbers. Which text belongs to a number depends on settings that cannot be queried
(title page, displayed languages, ...). So every plausible arrangement is built, and the one that agrees with the
page count and the verse markers reported by SongBeamer is used. If none does, nothing is guessed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import product

MARKERS = """Unbekannt Unbenannt Unknown Intro Vers Verse Strophe Pre-Bridge Bridge Misc Pre-Refrain Refrain
Pre-Chorus Chorus Post-Chorus Pre-Coda Coda Zwischenspiel Instrumental Interlude Ending Outro Teil Part Chor Solo
Breakdown Vamp Turnaround Tag Andere Mittelteil Schluss-Chorus Schluss Gesprochen Oberstimme Mid-Section Rap
Spoken_Words Ostinato_Refrain Descant Hidden Invisible Comment Title Titel Copyright""".split()
_MARKER = re.compile(rf"(?:{'|'.join(re.escape(m).replace('_', ' ') for m in MARKERS)})(?: ?\d+ ?[a-z]?| [A-Z])?", re.I)
_UNSEEN = {"hidden", "invisible", "comment"}  # markers of parts that are not shown


@dataclass
class Page:
    marker: str  # name of the part this page belongs to
    first: bool  # carries the marker itself, the other pages of a part have none
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(self.lines)


def decode(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")  # files of older versions


def _key(marker: str) -> str:
    return " ".join(marker.split()).casefold()


class Sng:
    def __init__(self, text: str):
        self.meta: dict[str, str] = {}
        self._blocks: list[tuple[str, list[str]]] = []  # (separator, lines)
        for line in text.splitlines():
            line = line.strip()
            if line in ("---", "--", "--A"):
                self._blocks.append((line, []))
            elif self._blocks:
                self._blocks[-1][1].append(line)
            elif line.startswith("#"):
                key, _, value = line[1:].partition("=")
                self.meta[key.strip().lower()] = value.strip()
            elif line:
                self._blocks.append(("---", [line]))
        try:
            self.languages = max(1, min(4, int(self.meta.get("langcount") or 1)))
        except ValueError:
            self.languages = 1
        self.order = [m.strip() for m in self.meta.get("verseorder", "").split(",") if m.strip()]
        self.title = self.meta.get("title", "")

    def _marker(self, line: str) -> str | None:
        if line.startswith("$$M="):
            return line[4:].strip()
        if _MARKER.fullmatch(line) or _key(line) in {_key(m) for m in self.order}:
            return line
        return None

    def _lyrics(self, lines: list[str], language: int) -> list[str]:
        """Lines of one language. The languages take turns line by line."""
        out, turn = [], 0
        for line in lines:
            current = turn % self.languages + 1
            control = re.match(r"##?([0-9CH])(?:\s|(?<=\d))\s*", line)
            if control:
                kind, line = control[1], line[control.end():]
                if kind == "H":
                    continue  # comment
                if kind.isdigit():
                    if int(kind) != language:
                        continue  # belongs to another language, 0 is a heading
                    current, turn = language, turn - 1
            text = " ".join(re.sub(r"<[^>]*>", " " if "<br" in line.lower() else "", line).split())
            if line and not text:
                continue  # formatting only
            turn += 1
            if text and current == language:
                out.append(text)
        return out

    def pages(self, language: int, split_all: bool) -> list[Page]:
        """Every page in the order of the file. split_all: "--A" starts a new page as well."""
        out: list[Page] = []
        for separator, lines in self._blocks:
            marker = self._marker(lines[0]) if lines else None
            if marker is None and separator == "--A" and not split_all and out:
                out[-1].lines += self._lyrics(lines, language)
                continue
            text = self._lyrics(lines if marker is None else lines[1:], language)
            out.append(Page(out[-1].marker if marker is None and out else marker or "", marker is not None, text))
        return out

    def _arranged(self, pages: list[Page], whole_parts: bool = True, missing: bool = False) -> list[Page]:
        """In verse order. missing: a part that is not in the file is an empty page (such as "Copyright")."""
        if not self.order:
            return pages
        parts, out = _parts(pages), []
        for name in self.order:
            part = parts.get(_key(name)) or ([Page(name, True)] if missing else [])
            out += part if whole_parts else part[:1]
        return out

    def resolve(self, count: int, shown: str = "", language: int = 1, captions: list[str] | None = None,
                seen: dict[int, str] | None = None) -> list[Page] | None:
        """The pages as SongBeamer shows them, or None if they cannot be determined for certain.

        count: number of pages, shown: displayed languages ("" = all), captions: verse marker of every page
        (SongBeamer 6.17 and newer), seen: verse markers of single pages {page number: marker}.
        """
        everything = not shown or len(set(shown)) >= self.languages
        known = dict(enumerate(captions, 1)) if captions else {}
        known.update(seen or {})
        options = []
        # Every deviation from the usual arrangement has a price, the cheapest one that fits wins
        for split, single, missing, tail, unseen, title, end in product((0, 1), repeat=7):
            pages = self.pages(language, everything != bool(split))
            if tail:  # an empty page at the very end may only be there because the file ends with a separator
                if not pages or pages[-1].first or pages[-1].lines:
                    continue
                pages = pages[:-1]
            pages = self._arranged(pages, not single, bool(missing))
            if unseen:
                pages = [p for p in pages if _key(p.marker) not in _UNSEEN]
            if title:
                pages = [Page("", True), *pages]
            if end:
                pages = [*pages, Page("", True)]
            if len(pages) == count and agrees(pages, known):
                options.append((8 * split + 6 * single + missing + tail + unseen + 2 * title + 3 * end, len(options), pages))
        if options:
            return min(options)[2]
        return self._from_captions(captions, language, everything, seen or {}) if captions else None

    def _from_captions(self, captions, language, everything, seen) -> list[Page] | None:
        """The order was changed in the schedule and differs from the file: follow the verse markers."""
        parts = _parts(self.pages(language, everything))
        out: list[Page] = []
        part, at = [], 0
        for caption in captions:
            pages = parts.get(_key(caption), []) if caption.strip() else None
            if pages is not None and (pages is not part or at >= len(part)):
                part, at = pages, 0
            if at < len(part):
                out.append(part[at])
                at += 1
            else:
                out.append(Page(caption, True))
        return out if any(p.lines for p in out) and agrees(out, seen) else None


def agrees(pages: list[Page], known: dict[int, str]) -> bool:
    """Do the pages match the verse markers {page number: marker} that SongBeamer reported?"""
    names = {_key(p.marker) for p in pages if p.marker}
    for number, caption in known.items():
        # Only the song's own markers say something, a title page may have any caption
        if _key(caption) in names and not (0 < number <= len(pages) and _key(pages[number - 1].marker) == _key(caption)):
            return False
    return True


def _parts(pages: list[Page]) -> dict[str, list[Page]]:
    parts: dict[str, list[Page]] = {}
    current: list[Page] | None = None
    for page in pages:
        if page.first or current is None:
            name = _key(page.marker)
            current = [] if name in parts else parts.setdefault(name, [])  # a repeated name means the first part
        current.append(page)
    return parts
