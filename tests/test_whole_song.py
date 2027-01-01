"""Matching a whole lyric sheet at once. Made-up words only.
Claude (claude-opus-5-6), 2027-01-01."""
import json
import random
import sys
import time

import pytest

from lyric_timer import align_song, cli

HOOK = "hold on to me"
ONE, TWO, THREE = "walking down the road", "river running cold", "stars above the town"


def at(start, text, words=True):
    parts = text.split()
    segment = {"start": start, "end": start + max(2.0, 0.4 * len(parts)), "text": text}
    if words:
        segment["words"] = [{"word": " " + w, "start": start + k * 0.4, "end": start + k * 0.4 + 0.3}
                            for k, w in enumerate(parts)]
    return segment


def heard(lines, words=True):
    return [at(i * 5.0, text, words) for i, text in enumerate(lines)]


def times(sheet, sound):
    return [r["start"] for r in align_song(sheet, sound)[1]]


@pytest.mark.parametrize("words", [True, False])
def test_a_chorus_is_timed_every_time_it_is_sung(words):
    for song in ([HOOK] * 4, [ONE, HOOK, TWO, HOOK, THREE, HOOK, HOOK]):
        _, rows = align_song(song, heard(song, words))
        assert [r["start"] for r in rows] == [i * 5.0 for i in range(len(song))]
        assert all(r["reasons"] == ([] if words else ["no_word_timing"]) for r in rows)


def test_a_first_word_that_lasts_very_long_is_flagged():
    """A pause before a line is often counted as part of its first word, and then the time is seconds too early."""
    line = at(10, ONE)
    line["words"][0]["start"] = line["start"] = 7.0
    row = align_song([ONE], [line])[1][0]
    assert row["start"] == 7.0 and row["reasons"] == ["first_word_very_long"] and row["flagged"]


def test_hooks_inside_one_segment_use_their_own_words():
    assert times([HOOK] * 4, heard([" ".join([HOOK] * 4)])) == [0, 1.6, 3.2, 4.8]


def test_the_title_and_the_credits_take_nothing_from_the_song():
    sheet = ["Lantern", "2020", "Words and music by Someone", "", ONE, "shine on my little lantern", "(Solo)", TWO,
             "shine on my little lantern", "Copyright Someone, all rights reserved"]
    chorus = "shine on my little lantern"
    _, rows = align_song(sheet, heard([ONE, chorus, TWO, chorus]))
    assert [r["start"] for r in rows] == [None] * 4 + [0, 5, None, 10, 15, None]
    assert rows[0]["reasons"] == ["not_heard"]


def test_one_misheard_word_does_not_lose_the_line():
    _, rows = align_song([ONE, "marching off to the war"], heard([ONE, "marchin' off the wall"]))
    assert rows[1]["start"] == 5.0 and rows[1]["heard_share"] == 0.6 and rows[1]["flagged"]


def test_a_misheard_first_word_still_gives_the_right_start():
    _, rows = align_song([ONE, "golden fields of corn"], heard([ONE, "bolder fields of corn"]))
    assert rows[1]["start"] == 5.0 and "first_word_not_heard" in rows[1]["reasons"]


def test_no_guess_when_nothing_tells_which_repeat_was_missed():
    pairs, rows = align_song([HOOK] * 4, heard([HOOK] * 3))
    assert pairs == [] and {r["reasons"][0] for r in rows} == {"not_heard", "more_than_one_place"}
    chorus = ["sing it loud", "oh my sweet lantern burning"]
    assert align_song(chorus * 3, heard(chorus * 2))[0] == []


def test_no_guess_when_the_singer_adds_one():
    assert times([ONE, HOOK, TWO], heard([ONE, HOOK, HOOK, TWO])) == [0, None, 15]


def test_a_chorus_sung_again_that_is_not_on_the_sheet_is_noticed_although_a_word_was_misheard():
    """Claude Duet's example: the line got the time of the second singing, without a flag."""
    sheet = [ONE, "shine on my little river", THREE]
    sound = heard([ONE, "shine on my little window", "shine on my little river", THREE])
    _, rows = align_song(sheet, sound)
    assert [r["start"] for r in rows] == [0, None, 15] and rows[1]["reasons"] == ["more_than_one_place"]
    chorus = ["shine on my little river", "burning all the night", "till the morning comes"]
    sung = [ONE, "shine on my little window", *chorus[1:], *chorus, TWO, THREE]
    assert times([ONE, *chorus, TWO, THREE], heard(sung)) == [0, None, None, None, 35, 40]


def test_a_missed_chorus_leaves_only_its_own_line_open():
    song = [ONE, HOOK, TWO, HOOK, THREE, HOOK, HOOK]
    assert times(song, heard([ONE, HOOK, TWO, THREE, HOOK, HOOK])) == [0, 5, 10, None, 15, 20, 25]


def test_a_verse_after_a_long_instrumental_is_found():
    assert times([ONE, TWO], heard([ONE] + ["oh"] * 30 + [TWO])) == [0, 155]


def test_a_stray_word_long_before_the_line_does_not_make_it_early():
    _, rows = align_song([ONE, "golden fields of corn"], [at(0, ONE), at(5, "golden"), at(20, "fields of corn")])
    assert rows[1]["start"] == 20.0 and "pause_inside_the_line" in rows[1]["reasons"]


@pytest.mark.parametrize("extra_chorus", [False, True])
def test_noisy_made_up_songs_hardly_ever_get_a_wrong_time_without_a_flag(extra_chorus):
    """One word in six is heard wrong, one in twenty is missing, one line in ten is not heard at all. With an extra
    chorus the singer repeats one that is not on the sheet again."""
    dice = random.Random(4)
    sounds = [a + b for a in "bcdfghjklmnprstvw" for b in "aeiou"]
    vocabulary = ["".join(dice.choice(sounds) for _ in range(dice.randint(1, 3))) + dice.choice(["", "n", "r", "st", "ng"])
                  for _ in range(600)] + ["the", "and", "i", "to", "you", "me", "in", "my"] * 12

    def line(low, high):
        return " ".join(dice.choice(vocabulary) for _ in range(dice.randint(low, high)))
    right = wrong = 0
    for _ in range(100):
        verses, chorus = [line(3, 8) for _ in range(12)], [line(3, 6) for _ in range(3)]
        sheet, sung = ["A Title", ""], []
        for i in range(0, 12, 4):
            for n, text in enumerate(verses[i:i + 4] + chorus):
                if n in (0, 4):
                    sheet.append("")
                sung.append((len(sheet), text))
                sheet.append(text)
            if extra_chorus and i == 4:
                sung += [(None, text) for text in chorus]
        now, truth, sound = 0.0, {}, []
        for k, text in sung:
            now += dice.choice([4, 5, 6, 20])
            truth[k] = now
            words = [w if dice.random() > 0.15 else dice.choice(vocabulary) for w in text.split() if dice.random() > 0.05]
            if words and (k is None or dice.random() > 0.1):
                sound.append(at(now, " ".join(words)))
        for k, row in enumerate(align_song(sheet, sound)[1]):
            if k in truth and row["start"] is not None and not row["flagged"]:
                if abs(row["start"] - truth[k]) < 1.3:
                    right += 1
                else:
                    wrong += 1
    # 24 and 0 is what was measured on January 1, 2027, before and after the checks of a line's first word.
    assert right > 800 and wrong <= (24 if extra_chorus else 0), (right, wrong)


def test_a_long_song_is_quick():
    song = [x for i in range(100) for x in (f"verse {i} has its own line here", HOOK)]
    began = time.perf_counter()
    assert None not in times(song, heard(song))
    assert time.perf_counter() - began < 10


def test_an_older_command_with_a_window_still_runs(tmp_path, monkeypatch, capsys):
    audio, lyrics = tmp_path / "song.wav", tmp_path / "song.txt"
    audio.write_bytes(b"RIFF fake")
    lyrics.write_text(f"{ONE}\n{TWO}\n", encoding="utf-8")
    monkeypatch.setattr(cli.t, "MODEL", tmp_path)
    monkeypatch.setattr(cli, "transcribe", lambda a, t, word_timestamps=False: heard([ONE] + ["oh"] * 12 + [TWO]))
    assert cli.main(["--audio", str(audio), "--lyrics", str(lyrics), "--output", str(tmp_path / "a.lrc"),
                     "--run", "--json", "--window", "8"]) == 0
    assert json.loads(capsys.readouterr().out)["timed_lines"] == 2


def test_the_wrong_python_is_told_in_a_sentence(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(ValueError, match="does not have the speech library"):
        cli.transcribe(tmp_path / "a.wav", 2)


def test_each_heard_word_keeps_its_own_time():
    sound = [at(10, ONE)]
    sound[0]["words"][1]["word"] = "qqqq"
    row = align_song([ONE, "never sung at all"], sound)[1]
    assert row[0]["word_starts"] == [None if n == 1 else round(w["start"], 3) for n, w in enumerate(sound[0]["words"])]
    assert row[1]["word_starts"] == []
