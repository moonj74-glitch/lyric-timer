"""Vibe's three findings of 2027-01-01, made-up words only."""
import json

from lyric_timer import cli
from lyric_timer.align import to_lrc
from lyric_timer.whole_song import align_song

SHEET = ["walking down the road", "hold on to me", "river running cold"]


def sing(*lines):
    """One segment for every (second, line), a word each half second."""
    return [{"start": at, "end": at + len(line.split()) / 2, "text": line,
             "words": [{"word": w, "start": at + n / 2, "end": at + n / 2 + .4} for n, w in enumerate(line.split())]}
            for at, line in lines]


AS_WRITTEN = [(0., SHEET[0]), (5., SHEET[1]), (10., SHEET[2])]


def test_an_extra_chorus_after_the_last_line_is_told():
    notes = []
    pairs, rows = align_song(SHEET, sing(*AS_WRITTEN, (15., SHEET[1]), (20., SHEET[1])), warnings=notes)
    assert [at for at, _ in pairs] == [0, 5, 10] and not any(r["flagged"] for r in rows)  # the order settles which one
    assert len(notes) == 1 and '"hold on to me" near 00:15.00; "hold on to me" near 00:20.00' in notes[0]


def test_a_song_sung_as_written_gets_no_note():
    notes = []
    align_song(SHEET + SHEET, sing(*AS_WRITTEN, *((at + 20, line) for at, line in AS_WRITTEN)), warnings=notes)
    align_song(SHEET, sing(*AS_WRITTEN, (15., "oh yeah hold me now")), warnings=notes)
    assert notes == []


def test_a_time_in_the_words_does_not_become_a_second_time():
    assert to_lrc([(5., "la [01:00.00] la <00:07.5> [softly]")]) == "[00:05.00]la (01:00.00) la (00:07.5) [softly]\n"


def test_a_line_heard_after_the_end_of_the_song_gets_no_time(tmp_path, monkeypatch, capsys):
    (tmp_path / "song.wav").write_bytes(b"made up")
    (tmp_path / "song.txt").write_text("\n".join(SHEET), encoding="utf-8")
    monkeypatch.setattr(cli.t, "approved", lambda path, exists: tmp_path / path)
    monkeypatch.setattr(cli.t, "MODEL", tmp_path)
    monkeypatch.setattr(cli.t, "probe", lambda path: 14.)
    monkeypatch.setattr(cli, "transcribe", lambda *a, **k: sing(*AS_WRITTEN[:2], (5.5 + 7, SHEET[1]), (100., SHEET[2])))
    assert cli.main(["--audio", "song.wav", "--lyrics", "song.txt", "--output", "song.lrc", "--run"]) == 0
    assert "01:40" not in (tmp_path / "song.lrc").read_text(encoding="utf-8")
    last = json.loads((tmp_path / "song.lrc.confidence.json").read_text(encoding="utf-8"))["lines"][2]
    assert (last["status"], last["start"], last["reasons"]) == ("unmatched", None, ["invalid_timing"])


def test_an_extra_singing_without_a_time_or_before_the_song_stops_nothing():
    segments, notes = sing((0., SHEET[0]), (5., SHEET[1]), (10., SHEET[2]), (15., SHEET[1])), []
    segments[3] = {"start": None, "end": None, "text": SHEET[1]}
    assert len(align_song(SHEET, segments, warnings=notes)[0]) == 3
    segments = [{"start": s["start"] - 20, "end": s["end"] - 20, "text": s["text"]} for s in sing(*AS_WRITTEN, (15., SHEET[1]))]
    assert align_song(SHEET, segments, warnings=notes)[0] == []


def test_a_line_of_the_sheet_without_a_certain_place_is_not_called_an_extra_singing():
    hook, notes = "zub fep zub fep zub fep", []
    sheet = ["walking down the road", hook, "river running cold", hook, "river running cold", hook]
    rows = align_song(sheet, sing((0., sheet[0]), (5., hook), (10., sheet[2]), (15., hook), (19., hook), (23., hook)),
                      warnings=notes)[1]
    assert rows[1]["start"] == 5 and rows[3]["reasons"] == rows[5]["reasons"] == ["more_than_one_place"] and notes == []
