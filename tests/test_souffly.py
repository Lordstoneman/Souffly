import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_freeshow import FakeFreeShow, make_show  # noqa: E402
from fake_songbeamer import FakeSongBeamer  # noqa: E402

from souffly.acoustic import FRAME_SAMPLES, Resampler, Vocabulary, VoiceLevel  # noqa: E402
from souffly.audio import Stream, parse_channels  # noqa: E402
from souffly.config import Config, History  # noqa: E402
from souffly.decide import Decider  # noqa: E402
from souffly.engine import Engine  # noqa: E402
from souffly.freeshow import FreeShow, FreeShowError  # noqa: E402
from souffly.presenter import PresenterError  # noqa: E402
from souffly.sng import Sng, decode  # noqa: E402
from souffly.song import Position, build_song, song_from_text  # noqa: E402
from souffly.songbeamer import SongBeamer, pack, unpack  # noqa: E402
from souffly.tracker import FRAME, Tracker, normalize  # noqa: E402
from souffly.web import make_server  # noqa: E402

V1 = ["the morning comes on quiet feet", "and wakes the sparrows in the street",
      "a window opens to the sun", "the garden knows the day has begun"]
CH = ["we carry lanterns through the night", "till every café glows with light"]
V2 = ["now evening paints the harbor blue", "there is a table set for you"]
SLIDES = [("Verse 1", V1), ("Chorus", CH), ("Verse 2", V2), ("", [])]


def fake(slides=SLIDES, lines=1, **kw):
    f = FakeFreeShow(make_show(slides), lines, **kw)
    return f, FreeShow(port=f.port, password=kw.get("password", ""))


LETTERS = "abcdefghijklmnopqrstuvwxyz"
TOKENS = ["<unk>"] + [" " + c for c in LETTERS] + list(LETTERS) + ["en", "er", ".", "<blk>"]


def sing(text: str, letters_per_second: float = 12.5) -> np.ndarray:
    """What the acoustic model would return for perfectly sung text: one letter every other frame."""
    ids = [TOKENS.index(" " + w[0]) if i == 0 else TOKENS.index(c)
           for w in normalize(text).split() for i, c in enumerate(w)]
    out = np.full((len(ids) * 2, len(TOKENS)), 1e-4)
    out[np.arange(0, len(out), 2), ids] = 1
    out[1::2, -1] = 1
    return np.log(out / out.sum(1, keepdims=True))


class Singer:
    """Feeds a tracker the way the engine does: three new frames per step, thirteen provisional ones."""

    def __init__(self, text_blocks, tail=13):
        self.song = song_from_text("\n\n".join("\n".join(b) for b in text_blocks))
        self.vocabulary = Vocabulary(TOKENS, [s.text for s in self.song.steps])
        self.tracker = Tracker(self.song, self.vocabulary.pieces)
        self.frames = np.zeros((0, len(self.vocabulary.pieces) + 2))
        self.tail, self.done = tail, 0

    def __call__(self, text, lead=0.0):
        self.frames = np.concatenate([self.frames, self.vocabulary(sing(text))])
        while len(self.frames) - self.done >= self.tail + 3:
            part = self.frames[self.done : self.done + 3 + self.tail]
            self.done += 3
            self.tracker.advance((self.done + self.tail) * FRAME, part[:3], part[3:], [1] * 3, [1] * self.tail)
        return self.tracker.estimate(lead)


def random_words(n):
    rng = np.random.default_rng(1)
    return " ".join("".join(rng.choice(list(LETTERS), 5)) for _ in range(n))


# --- Song model ---

@pytest.mark.parametrize("lines", [0, 1, 2, 3])
def test_steps_match_freeshow_clicks(lines):
    """Every click in FreeShow lands exactly on the next step, even with disabled slides."""
    slides = [("A", V1), ("B", CH, {"disabled": True}), ("C", V2 + ["three"]), ("", []), ("D", ["one"])]
    f, fs = fake(slides, lines)
    song = build_song("show1", f.show, "l", lines)
    seen = [fs.output().pos]
    for _ in song.steps[1:]:
        fs.next()
        seen.append(fs.output().pos)
    f.close()
    assert seen == [s.pos for s in song.steps]


def test_line_reveal_steps():
    f, fs = fake([("A", CH, {}, {"lineReveal": True}), ("B", ["end"])], 0)
    song = build_song("show1", f.show, "l", 0)
    f.close()
    assert [s.text for s in song.steps] == ["", CH[0], CH[1], "end"]
    assert song.steps[0].passthrough


def test_children_follow_parent():
    show = make_show([("A", ["parent"]), ("B", ["after"])])
    show["slides"]["k"] = {"group": None, "items": [{"lines": [{"text": [{"value": "child"}]}]}]}
    show["slides"]["s0"]["children"] = ["k"]
    song = build_song("x", show, None, 0)
    assert [s.text for s in song.steps] == ["parent", "child", "after"]
    assert song.steps[1].group == "A"


# --- Tracker ---

def test_normalize():  # many songs are German
    assert normalize("Fröhlich, geht's  {x}!") == "frohlich gehts x"


def test_vocabulary_groups_tokens():
    v = Vocabulary(["<unk>", " Ein", "ein", "ß", ".", "zz", "<blk>"], ["Ein Schloß"])
    assert v.pieces == [" ein", "ein", "ss"]
    p = np.exp(v(np.log(np.array([[0.0, 0.1, 0.2, 0.3, 0.1, 0.2, 0.1]]) + 1e-12)))[0]
    assert p == pytest.approx([0.2, 0.2, 0.1, 0.2, 0.3], abs=1e-6)


def test_switches_at_last_word():
    s = Singer([V1, CH, V2])
    assert s("the morning comes on").step == 0
    assert s("quiet feet").step == 1
    assert s("and wakes the sparrows in the").step == 1
    assert s("street a").step == 2


def test_jumps_back_to_chorus():
    s = Singer([V1, CH, V2])
    d = Decider(s.song)
    s(" ".join(V1 + CH + V2))
    est = s("we carry lanterns through")  # not planned in the arrangement
    assert est.sung_step == 4 and est.confidence > 0.8
    assert d.decide(est, s.tracker, 7, 0.0) == 4


def test_speech_does_not_move():
    s = Singer([V1, CH, V2])
    assert s(random_words(6)).step == 0


def test_survives_misheard_words():
    s = Singer([V1, CH, V2])
    s("the morning " + random_words(2) + " quiet feet and wakes")
    assert s("the sparrows").step == 1


def test_blank_slide_waits_for_pause():
    show = make_show([("A", ["one two three four"]), ("", []), ("B", ["five six seven eight"])])
    s = Singer([["x"]])
    s.song = build_song("x", show, "l", 1)
    s.vocabulary = Vocabulary(TOKENS, [x.text for x in s.song.steps])
    s.tracker, s.frames = Tracker(s.song, s.vocabulary.pieces), np.zeros((0, len(s.vocabulary.pieces) + 2))
    d = Decider(s.song)
    est = s("one two three four")
    now = s.tracker.last_sung
    assert d.decide(est, s.tracker, 0, now + 0.5) is None
    assert d.decide(est, s.tracker, 0, now + 3) == 1  # pause: blank slide
    assert d.decide(est, s.tracker, 1, now + 4) is None  # do not show the text behind it yet
    assert d.decide(s("five six seven"), s.tracker, 1, now + 5) == 2


def test_blank_page_at_the_end_stays():
    s = Singer([["x"]])
    s.song = build_song("x", make_show([("A", V1), ("B", CH), ("", [])]), "l", 0)
    s.vocabulary = Vocabulary(TOKENS, [x.text for x in s.song.steps])
    s.tracker, s.frames = Tracker(s.song, s.vocabulary.pieces), np.zeros((0, len(s.vocabulary.pieces) + 2))
    d = Decider(s.song)
    est = s(" ".join(V1 + CH))
    now = s.tracker.last_sung
    assert d.decide(est, s.tracker, 1, now + 3) == 2
    assert d.decide(est, s.tracker, 2, now + 4) is None  # no flickering
    assert d.decide(s("the morning comes on quiet feet"), s.tracker, 2, now + 20) == 0  # sung again


def test_negative_lead_delays():
    s = Singer([V1])
    d = Decider(s.song)
    est = s("the morning comes on quiet feet")
    assert d.decide(est, s.tracker, 0, 10.0, delay=0.5) is None
    assert d.decide(est, s.tracker, 0, 10.4, delay=0.5) is None
    assert d.decide(est, s.tracker, 0, 10.6, delay=0.5) == 1


def test_learned_transition_changes_prediction(tmp_path):
    song = song_from_text("\n\n".join("\n".join(l) for _, l in SLIDES[:3]))
    h = History(tmp_path / "h.json")
    h.add(song, 5, 6)  # the regular case is not stored
    assert h.transitions(song) == {}
    h.add(song, 7, 4)
    pieces = Vocabulary(TOKENS, [s.text for s in song.steps]).pieces
    t = Tracker(song, pieces, History(tmp_path / "h.json").transitions(song))
    assert t.successor(7)[0] in (None, 4)
    h.add(song, 3, 6)
    assert Tracker(song, pieces, h.transitions(song)).successor(3)[0] == 4  # once is not a pattern yet
    h.add(song, 3, 6)
    t = Tracker(song, pieces, h.transitions(song))
    assert t.successor(3)[0] == 6
    assert t.successor(4) == (5, 1.0)


# --- FreeShow ---

def test_goto_everywhere():
    f, fs = fake()
    song = build_song("show1", f.show, "l", 1)
    cur = 0
    for target in (1, 3, 1, 0, 7, 4, 5, 2, 8):
        fs.goto(song, cur, target)
        out = fs.settle(song, target)
        assert song.find(out.pos) == target
        cur = target
    f.close()


def test_goto_asks_nothing_before_clicking():
    f, fs = fake(delay=0.2)
    song = build_song("show1", f.show, "l", 1)
    t = time.monotonic()
    fs.goto(song, 0, 6)  # different slide, first line: exactly one command
    assert time.monotonic() - t < 0.1 and f.log == ["index_select_slide"]
    f.close()


@pytest.mark.parametrize("lines", [0, 1, 2])
@pytest.mark.parametrize("start", [{"index": 0}, {"index": 0, "line": 2}, {"index": 1}])
def test_measure_lines(lines, start):
    f, fs = fake(lines=lines)
    f.slide = {"id": "show1", "layout": "l", **start}
    assert fs.measure_lines(None) == lines
    assert f.slide["index"] == start["index"]
    f.close()


def test_errors_are_readable():
    f, _ = fake(password="secret")
    with pytest.raises(FreeShowError, match="password"):
        FreeShow(port=f.port).output()
    assert FreeShow(port=f.port, password="secret").output() is not None
    f.close()
    with pytest.raises(FreeShowError, match="cannot be reached"):
        FreeShow(port=f.port).output()


def test_no_show_output():
    f, fs = fake()
    for slide in (None, {"id": "x", "type": "pdf", "page": 1}, {"id": "temp", "index": 0}):
        f.slide = slide
        assert fs.output() is None
    f.close()


# --- Everything together ---

class ScriptedModel:
    """Pretends that the text is being sung. The audio only carries the time (as a ramp)."""

    tokens = TOKENS

    def __init__(self, lines, start=13):
        blank = np.full((start, len(TOKENS)), -12.0)
        blank[:, -1] = 0
        self.frames = np.concatenate([blank, sing(" ".join(lines)), np.tile(blank[:1], (4000, 1))])

    def __call__(self, x):
        end = int(round(float(x[-1]) * 16000 / FRAME_SAMPLES))
        return self.frames[max(0, end - 50) : end + 1][-51:]

    def text(self, logprobs):
        return ""


class RampSource:
    name, alive = "Test", True

    def __init__(self, speed=1.0):
        self.stream = Stream(16000)
        self._stop = threading.Event()
        threading.Thread(target=self._play, daemon=True).start()

    def _play(self):
        n, start = 0, time.monotonic()
        while not self._stop.wait(max(0, start + n / 16000 - time.monotonic())):
            self.stream.write((np.arange(n + 1, n + 321) / 16000).astype(np.float32))
            n += 320

    def close(self):
        self._stop.set()


def run_engine(tmp_path, f, sung, lines=1, auto=True):
    cfg = Config(lines_per_step=lines)
    fs = FreeShow(port=f.port)
    e = Engine(cfg, tmp_path / "c.json", History(tmp_path / "h.json"), ScriptedModel(sung), RampSource(), fs)
    e.set_auto(auto)
    e.start()
    return e


def wait_for(cond, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_engine_drives_freeshow_to_the_end(tmp_path):
    f, _ = fake(delay=0.06)
    e = run_engine(tmp_path, f, V1 + CH + V2)
    visited = []

    def done():
        p = (f.slide["index"], f.slide.get("line") or 0)
        if not visited or visited[-1] != p:
            visited.append(p)
        return p == (3, 0)

    ok = wait_for(done, 40)
    e.stop()
    f.close()
    assert ok, visited
    assert visited == [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0)]


def test_manual_click_wins(tmp_path):
    f, fs = fake(delay=0.06)
    e = run_engine(tmp_path, f, [], auto=True)
    assert wait_for(lambda: e.current == 0, 3)
    f.slide = {"id": "show1", "layout": "l", "index": 1, "line": 0}  # someone clicks in FreeShow
    ok = wait_for(lambda: e.current == 4, 2)
    time.sleep(0.6)
    e.stop()
    f.close()
    assert ok and e.current == 4 and f.log == []


def test_lost_click_is_repeated(tmp_path):
    f, fs = fake(delay=0.02)
    e = run_engine(tmp_path, f, [], auto=False)
    assert wait_for(lambda: e.current == 0, 3)
    original, calls = f._next, []

    def lossy():
        calls.append(1)
        if len(calls) > 1:
            original()

    f._next = lossy
    e.go(1)
    ok = wait_for(lambda: (f.slide.get("line") or 0) == 1, 3)
    time.sleep(0.5)
    e.stop()
    f.close()
    assert ok and len(calls) == 2 and e.current == 1


def test_engine_only_suggests_without_auto(tmp_path):
    f, _ = fake()
    e = run_engine(tmp_path, f, V1, auto=False)
    ok = wait_for(lambda: e.suggestion is not None, 8)
    e.stop()
    f.close()
    assert ok and f.log == []


def test_engine_waits_for_unknown_lines_then_learns(tmp_path):
    f, fs = fake()
    e = run_engine(tmp_path, f, V1, lines=None)
    assert wait_for(lambda: e.song is not None, 3)
    assert e.needs_lines and f.log == []
    f._next()  # someone clicks in FreeShow
    ok = wait_for(lambda: e.cfg.lines_per_step == 1, 3)
    e.stop()
    f.close()
    assert ok and len(e.song.steps) == 9
    assert json.loads((tmp_path / "c.json").read_text())["lines_per_step"] == 1


def test_web_blocks_other_sites(tmp_path):
    f, fs = fake()
    e = Engine(Config(lines_per_step=1), tmp_path / "c.json", History(tmp_path / "h.json"), ScriptedModel([]), RampSource(), fs)
    e._sync()
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = make_server(e, port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}"

    def req(path, body=None, **h):
        r = urllib.request.Request(url + path, data=body, headers={"Content-Type": "application/json", **h})
        return json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r).read())

    assert req("/state")["song"]["name"] == "Test song"
    assert len(req("/steps")) == 9
    req("/auto", b'{"on": true}', Origin=url)
    assert e.auto
    with pytest.raises(urllib.error.HTTPError):
        req("/auto", b'{"on": false}', Origin="http://evil.example")
    assert e.auto
    threading.Thread(target=e._click_loop, daemon=True).start()
    req("/go", b'{"step": 5}')
    assert wait_for(lambda: f.slide.get("line") == 1, 2)
    assert f.slide["index"] == 1 and f.slide["line"] == 1
    srv.shutdown()
    f.close()


# --- SongBeamer ---

SNG = "\r\n".join([
    "#LangCount=1", "#Title=Lanterns", "#VerseOrder=Verse 1,Chorus,Verse 2,Chorus,Copyright", "---",
    "Verse 1", *V1[:2], "---", *V1[2:], "---", "Chorus", *CH, "---", "Verse 2", *V2])
SNG_PAGES = [" ".join(V1[:2]), " ".join(V1[2:]), " ".join(CH), " ".join(V2), " ".join(CH)]
CAPTIONS = ["Verse 1", "", "Chorus", "Verse 2", "Chorus"]


def beamer(tmp_path, text=SNG, captions=CAPTIONS, **kw):
    file = tmp_path / "Lanterns.sng"
    file.write_bytes(b"\xef\xbb\xbf" + text.encode())
    f = FakeSongBeamer(file, list(captions), **kw)
    return f, SongBeamer(port=f.port)


def load(sb):
    out = sb.output()
    return sb.build(out.show_id, sb.show(out.show_id))


def texts(pages):
    return pages and [p.text for p in pages]


def test_osc_messages():
    for args in ((), (7,), ("a",), ("Grüße.sng", 3), ("four", -1, "")):
        assert unpack(pack("/a/bc", *args)) == ("/a/bc", list(args))
        assert len(pack("/a/bc", *args)) % 4 == 0
    assert unpack(b"/x\0\0,f\0\0" + bytes([0x40, 0x40, 0, 0])) == ("/x", [3.0])


def test_sng_pages_and_verse_order():
    s = Sng(SNG)
    assert s.title == "Lanterns"
    assert texts(s.resolve(5)) == SNG_PAGES
    assert [p.marker for p in s.resolve(5)] == ["Verse 1", "Verse 1", "Chorus", "Verse 2", "Chorus"]
    assert texts(s.resolve(6)) == SNG_PAGES + [""]  # with the copyright page from the verse order


def test_sng_separator_at_the_end():
    s = Sng(SNG + "\n---\n")
    assert texts(s.resolve(5)) == SNG_PAGES
    assert texts(s.resolve(6, captions=CAPTIONS + ["Copyright"])) == SNG_PAGES + [""]
    assert texts(s.resolve(6, captions=[*CAPTIONS[:4], "", "Chorus"])) == [*SNG_PAGES[:4], "", SNG_PAGES[4]]


def test_sng_old_encoding():
    assert "Schloß" in decode("---\nEin Schloß".encode("cp1252"))
    assert decode("---\nEin Schloß".encode()) == decode("---\nEin Schloß".encode("utf-8-sig"))


def test_sng_languages_and_formatting():
    s = Sng("#LangCount=2\n---\nChorus 1\n<b>one</b><br>more\neins\n#H a comment\ntwo\nzwei\n--A\nthree\ndrei\n"
            "---\n$$M=My part\n<valign:c>\n##1 four\n##2 vier\n##1 and five\n##0 heading")
    assert texts(s.pages(1, True)) == ["one more two", "three", "four and five"]
    assert texts(s.pages(2, True)) == ["eins zwei", "drei", "vier"]
    assert texts(s.pages(1, False)) == ["one more two three", "four and five"]
    assert s.pages(1, True)[2].marker == "My part"
    assert texts(s.resolve(3)) == texts(s.pages(1, True))
    assert texts(s.resolve(2, shown="2", language=2)) == texts(s.pages(2, False))  # "--A" only counts for all languages


def test_sng_a_lyric_line_is_not_a_marker():
    s = Sng("---\nRefrain from crying\n---\nPart of me\n---\nRefrain 2a\nla")
    assert texts(s.pages(1, True)) == ["Refrain from crying", "Part of me", "la"]


def test_sng_title_page_or_page_at_the_end():
    s = Sng(SNG.replace(",Copyright", ""))
    assert texts(s.resolve(6)) == [""] + SNG_PAGES  # more likely
    assert texts(s.resolve(6, seen={1: "Verse 1"})) == SNG_PAGES + [""]  # but not if page 1 is already the verse


def test_sng_never_guesses():
    s = Sng(SNG)
    assert s.resolve(9) is None
    assert s.resolve(5, seen={1: "Chorus"}) is None


def test_sng_follows_order_from_the_schedule():
    captions = ["Song title", "Chorus", "Verse 1", "", "Chorus", "Chorus"]
    want = ["", " ".join(CH), " ".join(V1[:2]), " ".join(V1[2:]), " ".join(CH), " ".join(CH)]
    assert texts(Sng(SNG).resolve(6, captions=captions)) == want


def test_songbeamer_reads_and_jumps(tmp_path):
    f, sb = beamer(tmp_path)
    song = load(sb)
    assert song.name == "Lanterns" and [s.text for s in song.steps] == SNG_PAGES
    for target in (1, 4, 0):
        sb.goto(song, 0, target)
        assert song.find(sb.settle(song, target).pos) == target
        assert f.page == target + 1
    assert f.log == [("/presentation/page", n) for n in (2, 5, 1)]
    f.close()


def test_songbeamer_survives_lost_packets_and_old_versions(tmp_path):
    f, sb = beamer(tmp_path, version="6.03", drop=2, unknown=["/presentation/pagecaption"])
    assert [s.text for s in load(sb).steps] == SNG_PAGES
    t = time.monotonic()
    sb.output(), sb.output()
    assert time.monotonic() - t < 0.7  # does not wait for the unknown address every time
    f.close()


def test_songbeamer_shows_no_song(tmp_path):
    f, sb = beamer(tmp_path)
    for change in ({"state": 0}, {"state": 1}, {"path": "C:\\Slides\\sermon.pptx"}, {"path": ""}):
        old = {k: getattr(f, k) for k in change}
        f.__dict__.update(change)
        assert sb.output() is None
        f.__dict__.update(old)
    assert sb.output() is not None
    f.close()


def test_songbeamer_errors_are_readable(tmp_path):
    f, sb = beamer(tmp_path)
    f.path = "C:\\Songs\\Elsewhere.sng"
    with pytest.raises(PresenterError, match='"Elsewhere.sng".*songbeamer_folder'):
        load(sb)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "Elsewhere.sng").write_text(SNG, encoding="utf-8")
    assert len(load(SongBeamer(port=f.port, folder=str(tmp_path))).steps) == 5
    f.close()
    with pytest.raises(PresenterError, match="cannot be reached"):
        SongBeamer(port=f.port).output()


def run_beamer(tmp_path, f, sung):
    cfg = Config(program="songbeamer", songbeamer_port=f.port)
    e = Engine(cfg, tmp_path / "c.json", History(tmp_path / "h.json"), ScriptedModel(sung), RampSource())
    e.set_auto(True)
    e.start()
    return e


@pytest.mark.parametrize("version", ["6.16a", "6.17a"])
def test_engine_drives_songbeamer_to_the_end(tmp_path, version):
    f, _ = beamer(tmp_path, version=version)
    e = run_beamer(tmp_path, f, V1 + CH + V2 + CH)
    ok = wait_for(lambda: f.page == 5, 40)
    assert not e.needs_lines
    e.stop()
    f.close()
    assert ok and [n for _, n in f.log] == [2, 3, 4, 5]


def test_songbeamer_corrects_wrong_assumption(tmp_path):
    """The extra page is at the end, not a title page. That shows as soon as a verse marker does not fit."""
    f, _ = beamer(tmp_path, SNG.replace(",Copyright", ""), ["Verse 1", "", "Chorus", "Verse 2", "Chorus", ""], version="6.10")
    f.page = 2
    e = run_beamer(tmp_path, f, [])
    assert wait_for(lambda: e.song is not None, 3) and e.song.steps[0].text == ""
    f.page = 3
    ok = wait_for(lambda: e.song and e.song.steps[0].text == SNG_PAGES[0], 3)
    e.stop()
    f.close()
    assert ok and e.current == 2 and f.log == []


def test_unreadable_song_stops_clicking(tmp_path):
    f, _ = beamer(tmp_path)
    e = run_beamer(tmp_path, f, [])
    assert wait_for(lambda: e.current == 0, 3)
    f.path = "C:\\Songs\\Elsewhere.sng"
    ok = wait_for(lambda: e.song is None, 3)
    e.go(2)
    e.stop()
    f.close()
    assert ok and f.log == [] and "Elsewhere" in e.state()["problems"][0]


def test_switch_program(tmp_path):
    f, _ = beamer(tmp_path)
    free, fs = fake()
    e = Engine(Config(lines_per_step=1, songbeamer_port=f.port), tmp_path / "c.json", History(tmp_path / "h.json"),
               ScriptedModel([]), RampSource(), fs)
    e.start()
    assert wait_for(lambda: e.song and e.song.name == "Test song", 3) and e.state()["sublines"]
    e.set_program("songbeamer")
    ok = wait_for(lambda: e.song and e.song.name == "Lanterns", 4)
    state = e.state()
    e.stop()
    f.close()
    free.close()
    assert ok and state["program"] == "songbeamer" and not state["sublines"] and state["problems"] == []


# --- Audio ---

def test_stream_wakes_reader_and_drops_old():
    st = Stream(10, max_seconds=1)
    threading.Timer(0.05, st.write, (np.ones(3, dtype=np.float32),)).start()
    t = time.monotonic()
    assert len(st.read(2)) == 3 and time.monotonic() - t < 0.5
    for _ in range(10):
        st.write(np.ones(4, dtype=np.float32))
    assert 10 <= len(st.read(0)) <= 14
    assert len(st.read(0)) == 0


@pytest.mark.parametrize("rate", [16000, 44100, 48000])
def test_resampler_is_seamless(rate):
    t = np.arange(rate) / rate
    r = Resampler(rate)
    y = np.concatenate([r(np.sin(2 * np.pi * 440 * t[i : i + 777]).astype(np.float32)) for i in range(0, rate, 777)])
    want = np.sin(2 * np.pi * 440 * np.arange(len(y)) / 16000)
    assert len(y) > 15900 and np.abs(y - want)[100:].max() < 1e-3


def test_channels():
    assert parse_channels("1", 8) == [0]
    assert parse_channels("3+1", 8) == [0, 2]
    assert parse_channels("9", 2) == [0]
    assert parse_channels("nonsense", 2) == [0]


def test_voice_level():
    v = VoiceLevel()
    quiet, loud = np.full(1280, 1e-4), np.full(1280, 0.1)
    for _ in range(50):
        v(quiet)
    for _ in range(20):
        last = v(loud)
    assert last == 1 and v(quiet) == 0
