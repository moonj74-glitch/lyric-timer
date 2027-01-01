"""A line that is sung more than once. Made-up words only.
Claude (claude-opus-5-6), 2027-01-01."""
import pytest

from lyric_timer import align_ordered, cli

HOOK = "hold on to me"
ONE, TWO, THREE = "walking down the road", "river running cold", "stars above the town"


def heard(lines, words=True, apart=5.0):
    segments = []
    for i, text in enumerate(lines):
        start = i * apart
        segment = {"start": start, "end": start + max(4.0, 0.4 * len(text.split())), "text": text}
        if words:
            segment["words"] = [{"word": " " + w, "start": start + k * 0.4, "end": start + k * 0.4 + 0.3}
                                for k, w in enumerate(text.split())]
        segments.append(segment)
    return segments


@pytest.mark.parametrize("words", [True, False])
def test_a_hook_sung_four_times_gets_four_times(words):
    _, rows = align_ordered([HOOK] * 4, heard([HOOK] * 4, words))
    assert [r["start"] for r in rows] == [0, 5, 10, 15]
    assert not any(r["flagged"] for r in rows)


@pytest.mark.parametrize("words", [True, False])
def test_a_chorus_between_verses_is_timed_every_time(words):
    song = [ONE, HOOK, TWO, HOOK, THREE, HOOK, HOOK]
    _, rows = align_ordered(song, heard(song, words))
    assert [r["start"] for r in rows] == [0, 5, 10, 15, 20, 25, 30]


def test_four_hooks_inside_one_segment_use_their_own_words():
    text = " ".join([HOOK] * 4)
    _, rows = align_ordered([HOOK] * 4, heard([text]))
    assert [r["start"] for r in rows] == [0, 1.6, 3.2, 4.8]


def test_a_missed_chorus_leaves_only_its_own_line_open():
    song = [ONE, HOOK, TWO, HOOK, THREE, HOOK, HOOK]
    _, rows = align_ordered(song, heard([ONE, HOOK, TWO, THREE, HOOK, HOOK]))
    assert [r["start"] for r in rows] == [0, 5, 10, None, 15, 20, 25]


def test_no_guess_when_nothing_tells_which_repeat_was_missed():
    pairs, rows = align_ordered([HOOK] * 4, heard([HOOK] * 3))
    assert pairs == [] and all(r["reasons"] == ["ambiguous_ordered_span"] for r in rows)


def test_no_guess_when_the_singer_adds_one():
    _, rows = align_ordered([ONE, HOOK, TWO], heard([ONE, HOOK, HOOK, TWO]))
    assert [r["start"] for r in rows] == [0, None, 15]


def test_a_verse_after_a_long_instrumental_is_found_and_flagged():
    segments = heard([ONE] + ["oh"] * 12 + [TWO, THREE])
    _, rows = align_ordered([ONE, TWO, THREE], segments, window=None)
    assert [r["start"] for r in rows] == [0, 65, 70]
    assert [r["flagged"] for r in rows] == [False, True, False]
    assert rows[1]["reasons"] == ["found_after_a_long_gap"]


def test_a_window_he_asks_for_is_kept():
    segments = heard([ONE] + ["oh"] * 12 + [TWO])
    _, rows = align_ordered([ONE, TWO], segments, window=8)
    assert rows[1]["reasons"] == ["outside_window"]


def test_the_command_looks_past_a_long_gap_unless_told_not_to(tmp_path, monkeypatch, capsys):
    import json
    audio, lyrics = tmp_path / "song.wav", tmp_path / "song.txt"
    audio.write_bytes(b"RIFF fake")
    lyrics.write_text(f"{ONE}\n{TWO}\n", encoding="utf-8")
    monkeypatch.setattr(cli.t, "MODEL", tmp_path)
    monkeypatch.setattr(cli, "transcribe",
                        lambda a, t, word_timestamps=False: heard([ONE] + ["oh"] * 12 + [TWO]))
    def run(name, *more):
        assert cli.main(["--audio", str(audio), "--lyrics", str(lyrics),
                         "--output", str(tmp_path / name), "--run", "--json", *more]) == 0
        return json.loads(capsys.readouterr().out)["timed_lines"]
    assert run("a.lrc") == 2
    assert run("b.lrc", "--window", "8") == 1


def test_a_long_song_is_quick():
    import time
    verses = [f"verse {i} has its own line here" for i in range(60)]
    song = [x for v in verses for x in (v, HOOK)]
    began = time.perf_counter()
    _, rows = align_ordered(song, heard(song))
    assert all(r["start"] is not None for r in rows)
    assert time.perf_counter() - began < 5
