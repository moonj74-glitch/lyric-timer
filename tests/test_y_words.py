"""Synthetic word spans and generated PCM only."""
import hashlib
import json
import sys
import wave
from types import SimpleNamespace as Obj

import pytest
from lyric_timer import align_ordered, cli, to_lrc


def segment(text, words, start=0, end=10):
    return dict(start=start, end=end, text=text,
                words=[dict(word=w, start=a, end=b) for w, a, b in words])


def test_cross_line_word_order():
    seg = segment("aa bb cc dd", [("aa", 1, 2), ("bb", 7, 8),
                                   ("cc", 3, 4), ("dd", 8, 9)])
    _, rows = align_ordered(["aa bb", "cc dd"], [seg])
    assert rows[1]["flagged"] and rows[1]["timing_basis"] != "word"


@pytest.mark.parametrize("a,b", [(1, 6), (3, 12)])
def test_segment_bounds(a, b):
    seg = segment("aa bb", [("aa", a, 4), ("bb", 5, b)], start=2)
    _, rows = align_ordered(["aa bb"], [seg])
    assert rows[0]["flagged"] and rows[0]["timing_basis"] == "segment_fallback"
    assert (rows[0]["start"], rows[0]["end"]) == (2, 10)


def test_zero_length_word():
    seg = segment("aa bb", [("aa", 1, 1), ("bb", 2, 3)])
    _, rows = align_ordered(["aa bb"], [seg])
    assert rows[0]["flagged"] and rows[0]["score"] < 1


def test_split_contraction():
    text = "We’re café moths!"
    seg = segment("we're cafe moths", [(" We", 2, 3), ("'re", 3, 3.2),
                                       (" cafe", 4, 5), (" moths", 5, 6)])
    pairs, _ = align_ordered([text], [seg])
    assert to_lrc(pairs) == "[00:02.00]" + text + "\n"


def test_hyphen_keeps_measured_start():
    seg = segment("red-blue lantern", [("red-blue", 6, 7), ("lantern", 7, 9)])
    pairs, rows = align_ordered(["Red-blue lantern"], [seg])
    assert pairs == [(6, "Red-blue lantern")] and rows[0]["timing_basis"] == "word"
    _, partial = align_ordered(["blue lantern"], [seg])
    assert partial[0]["timing_basis"] != "word"


def test_chorus_prefix_at_cursor():
    seg = segment("blue kite rising", [("blue", 5, 6), ("kite", 6, 7), ("rising", 7, 8)])
    _, rows = align_ordered(["blue kite", "blue kite rising", "blue kite"], [seg])
    assert [r["start"] for r in rows] == [None, 5, None]
    assert rows[0]["cursor_after"] == 0


@pytest.fixture
def demo(tmp_path, monkeypatch):
    sound = tmp_path / "Café one.wav"
    with wave.open(str(sound), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(32000))
    lyrics = tmp_path / "words.txt"
    lyrics.write_text("A B", encoding="utf-8")
    out = tmp_path / "New draft.lrc"
    monkeypatch.setattr(cli.t, "MODEL", tmp_path)
    args = ["--audio", str(sound), "--lyrics", str(lyrics), "--output", str(out),
            "--words", "--run", "--json"]
    return Obj(args=args, sound=sound, lyrics=lyrics, out=out)


def test_digital_silence(demo, monkeypatch):
    with wave.open(str(demo.sound), "rb") as w:
        samples = w.readframes(w.getnframes())
    monkeypatch.setattr(cli.t, "probe", lambda p: 1, raising=False)
    monkeypatch.setattr(cli.t, "read_audio", lambda *args: samples, raising=False)
    model = Obj(transcribe=lambda *a, **k: ([Obj(start=0, end=1, text="A B")], None))
    monkeypatch.setitem(sys.modules, "faster_whisper", Obj(WhisperModel=lambda *a, **k: model))
    assert cli.transcribe(demo.sound, 1, True) == []


def test_no_transcript_is_not_success(demo, monkeypatch, capsys):
    monkeypatch.setattr(cli, "transcribe", lambda *a, **kw: [])
    assert cli.main(demo.args) != 0
    assert json.loads(capsys.readouterr().out)["timed_lines"] == 0
    assert not demo.out.exists()


@pytest.mark.parametrize("which", ["lyrics", "sound"])
def test_changed_source(demo, monkeypatch, which):
    def transcribe(*a, **kw):
        with getattr(demo, which).open("ab") as f:
            f.write(b"edit")
        return [segment("A B", [("A", 0, .3), ("B", .4, .8)], end=1)]
    monkeypatch.setattr(cli, "transcribe", transcribe)
    with pytest.raises(ValueError, match="changed"):
        cli.main(demo.args)
    assert not demo.out.exists() and not cli.confidence_path(demo.out).exists()


def test_windows_digest(demo, monkeypatch):
    def windows_write(path, data):
        with path.open("x", encoding="utf-8", newline="\r\n") as f:
            f.write(data)
    monkeypatch.setattr(cli.t, "exclusive", windows_write)
    monkeypatch.setattr(cli, "transcribe", lambda *a, **k: [
        segment("A B", [("A", 0, .3), ("B", .4, .8)], end=1)])
    assert cli.main(demo.args) == 0
    report = json.loads(cli.confidence_path(demo.out).read_text(encoding="utf-8"))
    assert report["lrc_sha256"] == hashlib.sha256(demo.out.read_bytes()).hexdigest()


def test_held_note_and_repeated_words_preserve_original():
    line = "Écho, écho — don't fade!"
    seg = segment("echo echo dont fade", [("echo", 1, 2), ("echo", 2, 3),
                                          ("dont", 3, 4), ("fade", 4, 29)], end=29)
    pairs, rows = align_ordered([line], [seg])
    assert to_lrc(pairs) == "[00:01.00]" + line + "\n"
    assert rows[0]["end"] == 29 and not rows[0]["flagged"]


@pytest.mark.parametrize("heard", ["kite blue", "blue", "blue red kite"])
def test_no_fabricated_match(heard):
    seg = segment(heard, [(word, i, i+1) for i, word in enumerate(heard.split())])
    pairs, rows = align_ordered(["blue kite"], [seg])
    assert not pairs and rows[0]["text"] == "blue kite" and rows[0]["stamp"] is None


@pytest.mark.parametrize("sidecar", [True, False])
def test_previous_result_is_not_reused(demo, monkeypatch, sidecar):
    old = cli.confidence_path(demo.out) if sidecar else demo.out
    old.write_bytes(b"old")
    monkeypatch.setattr(cli, "transcribe", lambda *a, **k: pytest.fail("should not start"))
    with pytest.raises(ValueError):
        cli.main(demo.args)
    assert old.read_bytes() == b"old"
