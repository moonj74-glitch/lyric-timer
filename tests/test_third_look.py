"""Claude (claude-opus-5-6), 2027-01-01. Five faults found by Perplexity Computer in b44adb4 and rebuilt here from
its list, because its own tests never left its cloud. Made-up words and made-up times only."""
import json

import pytest

from lyric_timer import cli
from lyric_timer.whole_song import align_song
from tests.test_attack_round_two import row


def sheet(lines, *parts):
    segments = []
    for start, text in parts:
        words = [{"word": w, "start": start + i / 4, "end": start + i / 4 + 0.2} for i, w in enumerate(text.split())]
        segments.append({"text": text, "start": start, "end": words[-1]["end"], "words": words})
    return align_song(lines, segments)[1]


def test_spoken_intro_and_a_sung_line_with_joined_words():
    r = row(["zub fep bimmo"], (0, "zub fep bimmo"), (30, "zubfep bimmo"))
    assert r["flagged"] or r["start"] == 30, r
    r = row(["zub fep bimmo"], (0, "zub fep bimmo"), (30, "zubfepbimmo"))
    assert r["flagged"] or r["start"] == 30, r


def test_other_free_words_are_not_the_line_again():
    r = row(["zub fep bimmo"], (0, "zub fep bimmo"), (30, "karnu welt"))
    assert r["start"] == 0 and not r["flagged"], r


@pytest.mark.parametrize("sung", ["karn jat nol", "karn jat wogga", "karn", ""])
def test_changed_last_line_does_not_take_the_end_of_the_line_before(sung):
    rows = sheet(["zub feppo bimmo", "feppo bimmo wogga"], (0, "zub feppo bimmo"), *([(20, sung)] if sung else []))
    assert rows[1]["flagged"] or rows[1]["start"] >= 20, rows[1]


def test_changed_first_line_does_not_take_the_start_of_the_next_line():
    rows = sheet(["zub feppo bimmo", "feppo bimmo wogga"], (0, "karn jat nol"), (20, "feppo bimmo wogga"))
    assert rows[0]["flagged"] and rows[1]["start"] == 20, rows


def test_ad_lib_between_the_first_word_and_its_echo():
    r = row(["zub fep bimmo"], (0, "zub"), (1, "karn"), (2, "zub fep bimmo"))
    assert r["flagged"] or r["start"] == 0, r
    r = row(["zub fep bimmo"], (0, "zub"), (0.5, "karn welt"), (2, "zub fep bimmo"))
    assert r["flagged"] or r["start"] == 0, r


def test_plain_ad_libs_before_a_line_change_nothing():
    r = row(["zub fep bimmo"], (0, "karn welt"), (2, "zub fep bimmo"))
    assert r["start"] == 2 and not r["flagged"], r


def test_an_older_line_added_to_a_new_lyric_file(tmp_path):
    path = tmp_path / "song.txt"
    path.write_bytes("Café déjà vu\r\nnaïve, “so it goes”\r\n".encode("utf-8") + "Señor, it’s late…\r\n".encode("cp1252"))
    assert cli.read_lyrics(path) == ["Café déjà vu", "naïve, “so it goes”", "Señor, it’s late…"]
    path.write_bytes("Café déjà vu\r\nSeñor, it’s late…\r\n".encode("cp1252"))
    assert cli.read_lyrics(path) == ["Café déjà vu", "Señor, it’s late…"]


np = pytest.importorskip("numpy")


def voice(seconds, seed=1):
    """Made-up 'singing': tones that change every half second, with rests."""
    rng, rate, out = np.random.default_rng(seed), 16000, []
    for _ in range(int(seconds * 2)):
        x = np.arange(rate // 2) / rate
        out.append(np.sin(2 * np.pi * rng.uniform(150, 600) * x) * np.hanning(len(x)) * (rng.random() > .3))
    return np.concatenate(out).astype(np.float32) * .3


def band(seconds, seed=2):
    return np.random.default_rng(seed).normal(0, .1, int(seconds * 16000)).astype(np.float32)


def run(tmp_path, monkeypatch, song, stem):
    sounds = {"song.wav": song, "stem.wav": stem}
    for name in sounds:
        (tmp_path / name).write_bytes(b"made up")
    (tmp_path / "song.txt").write_text("zub fep bimmo\nkarn jat nolle\n", encoding="utf-8")
    monkeypatch.setattr(cli.t, "approved", lambda path, exists: tmp_path / path)
    monkeypatch.setattr(cli.t, "MODEL", tmp_path)
    monkeypatch.setattr(cli.t, "probe", lambda path: len(sounds[path.name]) / 16000)
    monkeypatch.setattr(cli.t, "read_audio", lambda path, start, seconds: sounds[path.name])
    words = [(1, "zub"), (1.5, "fep"), (2, "bimmo"), (5, "karn"), (5.5, "jat"), (6, "nolle")]
    monkeypatch.setattr(cli, "transcribe", lambda *a, **k: [
        {"start": s, "end": e, "text": " ".join(w for _, w in part),
         "words": [{"word": w, "start": float(at), "end": at + .4} for at, w in part]}
        for s, e, part in ((1., 2.4, words[:3]), (5., 6.4, words[3:]))])
    assert cli.main(["--audio", "song.wav", "--stem", "stem.wav", "--lyrics", "song.txt", "--output", "song.lrc", "--run"]) == 0
    saved = json.loads((tmp_path / "song.lrc.confidence.json").read_text(encoding="utf-8"))
    return saved["lines"][:2], saved["transcript_warnings"]


def test_a_stem_without_the_intro_gets_the_times_of_the_song(tmp_path, monkeypatch):
    stem, song = voice(20), band(40)
    song[12 * 16000:32 * 16000] += stem
    lines, warnings = run(tmp_path, monkeypatch, song, stem)
    assert [round(r["start"], 2) for r in lines] == [13, 17] and not any(r["flagged"] for r in lines)
    assert any("12.00 s into the song" in w for w in warnings)


def test_a_stem_that_only_ends_earlier_changes_nothing(tmp_path, monkeypatch):
    stem, song = voice(20), band(40)
    song[:20 * 16000] += stem
    lines, warnings = run(tmp_path, monkeypatch, song, stem)
    assert [r["start"] for r in lines] == [1, 5] and not any(r["flagged"] for r in lines) and not warnings


def test_a_shorter_stem_that_fits_nowhere_marks_every_line(tmp_path, monkeypatch):
    lines, warnings = run(tmp_path, monkeypatch, band(40), voice(20))
    assert all(r["flagged"] and "stem_and_song_differ_in_length" in r["reasons"] for r in lines) and warnings


def test_a_silent_song_or_stem_has_no_offset():
    from lyric_timer.stem import offset
    assert offset(np.zeros(16000, np.float32), voice(1)) is None
