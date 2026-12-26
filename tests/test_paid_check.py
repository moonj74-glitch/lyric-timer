"""Four findings of the December 26, 2026 deep check, first as they were reported. Claude, Opus 5.6 (claude-opus-5-6)."""
import io
import runpy
import sys

import pytest

from lyric_timer import cli
from lyric_timer.align import align_ordered


def seg(start, end, text):
    return {"start": start, "end": end, "text": text}


def test_a_misheard_repeat_does_not_take_the_time_of_the_later_one():
    lines = ["hold me now", "the river runs cold", "hold me now"]
    pairs, rows = align_ordered(lines, [seg(10, 13, "told me now"), seg(14, 18, "the river runs cold"), seg(19, 22, "hold me now")])
    assert rows[0]["status"] == "unmatched" and rows[0]["flagged"] and rows[0]["reasons"] == ["repeat_may_be_a_later_one"]
    assert [r["start"] for r in rows[1:]] == [14.0, 19.0]


def test_two_misheard_lines_do_not_take_the_times_of_their_repeats():
    lines = ["hold me now", "the river runs cold"] * 2
    _, rows = align_ordered(lines, [seg(10, 13, "told me now"), seg(14, 18, "the liver runs cold"), seg(19, 22, "hold me now"),
                                    seg(23, 26, "the river runs cold")])
    assert [r["start"] for r in rows] == [None, None, 19.0, 23.0]


def test_a_last_repeat_given_the_time_the_first_was_refused_is_flagged():
    lines = ["hold me now", "the river runs cold", "hold me now"]
    _, rows = align_ordered(lines, [seg(5, 8, "oh yeah"), seg(10, 13, "hold me now"), seg(14, 18, "the liver runs cold"),
                                    seg(19, 22, "told me now")])
    assert rows[2]["flagged"] and "repeat_may_be_an_earlier_one" in rows[2]["reasons"]


def test_a_repeat_that_was_heard_every_time_still_matches_after_extra_words():
    lines = ["hold me now", "the river runs cold", "hold me now"]
    heard = [seg(5, 8, "oh yeah"), seg(10, 13, "hold me now"), seg(14, 18, "the river runs cold")]
    heard += [seg(20 + i, 21 + i, "ooh") for i in range(9)] + [seg(40, 43, "hold me now")]
    _, rows = align_ordered(lines, heard)
    assert [r["start"] for r in rows[:2]] == [10.0, 14.0]


def test_a_repeat_right_at_the_place_we_are_still_matches():
    _, rows = align_ordered(["hold me now", "hold me now"], [seg(1, 4, "hold me now"), seg(5, 8, "told me now")])
    assert rows[0]["start"] == 1.0 and rows[1]["status"] == "unmatched"


def test_the_same_line_twice_in_a_row_is_timed_but_flagged_when_heard_once():
    _, rows = align_ordered(["hold me now", "hold me now"], [seg(1, 4, "told me now"), seg(5, 8, "hold me now")])
    assert rows[0]["start"] == 5.0 and rows[0]["flagged"] and "repeat_may_be_a_later_one" in rows[0]["reasons"]


@pytest.mark.parametrize("river", ["the river runs cold", "the liver runs cold"])
def test_a_third_repeat_past_other_lines_is_not_taken_for_the_first(river):
    lines = ["hold me now", "hold me now", "the river runs cold", "hold me now"]
    heard = [seg(1, 4, "told me now"), seg(5, 8, "told me now"), seg(10, 13, river), seg(19, 22, "hold me now")]
    _, rows = align_ordered(lines, heard)
    assert [r["start"] for r in rows[:2]] == [None, None] and rows[2]["start"] == (10.0 if "river" in river else None)


def test_a_first_repeat_after_extra_words_keeps_its_time_when_the_later_one_is_misheard():
    lines = ["hold me now", "the river runs cold", "hold me now"]
    heard = [seg(5, 8, "oh yeah"), seg(10, 13, "hold me now"), seg(14, 18, "the river runs cold"), seg(19, 22, "told me now")]
    _, rows = align_ordered(lines, heard)
    assert [r["start"] for r in rows] == [10.0, 14.0, None]
    assert rows[0]["flagged"] and "repeat_may_be_a_later_one" in rows[0]["reasons"]


def test_a_line_that_starts_inside_a_segment_is_flagged():
    _, rows = align_ordered(["walking down the empty street tonight", "I call your name"],
                            [seg(5, 10, "walking down the"), seg(10, 20, "empty street tonight I call your name")])
    assert not rows[0]["flagged"]
    assert rows[1]["flagged"] and "starts_mid_segment" in rows[1]["reasons"] and rows[1]["start"] == 10.0


def test_a_line_with_its_own_word_times_is_not_flagged_for_that():
    words = [{"start": float(i), "end": i + 0.5, "word": w} for i, w in enumerate("one two three four".split())]
    _, rows = align_ordered(["one two", "three four"], [{**seg(0, 4, "one two three four"), "words": words}])
    assert rows[1]["start"] == 2.0 and not rows[1]["flagged"]


@pytest.fixture
def ready(tmp_path, monkeypatch):
    (tmp_path / "song.wav").write_bytes(b"RIFF fake")
    (tmp_path / "song.txt").write_text("line one\nmiłość moja\n", encoding="utf-8")
    monkeypatch.setattr(cli.t, "MODEL", tmp_path)
    monkeypatch.setattr(cli, "transcribe", lambda *a, **k: [seg(1, 2, "line one")])
    return ["--audio", str(tmp_path / "song.wav"), "--lyrics", str(tmp_path / "song.txt"),
            "--output", str(tmp_path / "song.lrc"), "--run"]


def test_a_letter_windows_cannot_print_does_not_stop_a_finished_run(ready, monkeypatch):
    page = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", page)
    assert cli.main(ready) == 0
    page.flush()
    assert b"mi\\u0142o\\u015b\\u0107 moja" in page.buffer.getvalue()


def test_a_second_file_that_cannot_be_written_is_told_in_a_sentence(ready, monkeypatch, capsys):
    real, calls = cli.t.exclusive, []

    def once(path, text):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(path, text)
    monkeypatch.setattr(cli.t, "exclusive", once)
    monkeypatch.setattr(sys, "argv", ["lyric_timer", *ready])
    monkeypatch.delitem(sys.modules, "lyric_timer.__main__", raising=False)
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("lyric_timer", run_name="__main__")
    said = capsys.readouterr().err
    assert stop.value.code == 2 and said.startswith("STOPPED: ") and "song.lrc" in said
    assert calls[0].read_text(encoding="utf-8").startswith("[00:01.00]")


def test_a_match_does_not_use_up_the_start_of_the_next_line():
    lines = ["come back", "come back home", "come back"]
    _, rows = align_ordered(lines, [seg(1, 2, "some black"), seg(3, 4, "come back home"), seg(5, 6, "some black")])
    assert rows[1]["start"] == 3.0


def test_a_longer_line_that_starts_like_a_refused_one_is_not_called_a_repeat():
    lines = ["hold me", "river runs", "hold me now", "hold me"]
    _, rows = align_ordered(lines, [seg(1, 2, "river runs"), seg(3, 4, "hold me now")])
    assert rows[2]["start"] == 3.0 and "repeat_may_be_an_earlier_one" not in rows[2]["reasons"]


def test_the_other_way_to_start_it_tells_a_problem_in_a_sentence(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["lyric_timer", str(tmp_path / "none.txt"), str(tmp_path / "none.json")])
    monkeypatch.delitem(sys.modules, "lyric_timer.__main__", raising=False)
    monkeypatch.delattr(sys.modules["lyric_timer"], "__main__", raising=False)
    monkeypatch.setattr(cli, "main", lambda *a: (_ for _ in ()).throw(RuntimeError("the second file")))
    with pytest.raises(SystemExit) as stop:
        exec(compile(open(cli.__file__, encoding="utf-8").read(), cli.__file__, "exec"), {"__name__": "__main__", "__package__": "lyric_timer"})
    assert stop.value.code == 2 and "STOPPED: the second file" in capsys.readouterr().err
