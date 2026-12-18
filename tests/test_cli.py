import json

import pytest

from lyric_timer import cli


@pytest.fixture
def inputs(tmp_path):
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF fake")
    lyrics = tmp_path / "song.txt"
    lyrics.write_text("line one\nline two\n", encoding="utf-8")
    return audio, lyrics, tmp_path / "song.lrc"


def test_preview_is_json_and_writes_nothing(inputs, capsys):
    audio, lyrics, out = inputs
    assert cli.main(["--audio", str(audio), "--lyrics", str(lyrics), "--output", str(out)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "preview" and report["api_calls"] == 0 and report["lyric_lines"] == 2
    assert not out.exists()


def test_run_json_lists_timed_lines(inputs, capsys, monkeypatch, tmp_path):
    audio, lyrics, out = inputs
    monkeypatch.setattr(cli.t, "MODEL", tmp_path)  # any existing dir passes the model check
    monkeypatch.setattr(cli, "transcribe",
                        lambda a, t, word_timestamps=False: [{"start": 0.0, "end": 2.0, "text": "line one"},
                                                            {"start": 2.0, "end": 4.0, "text": "line two"}])
    rc = cli.main(["--audio", str(audio), "--lyrics", str(lyrics), "--output", str(out),
                   "--run", "--json"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "run" and report["timed_lines"] == 2 and report["api_calls"] == 0
    assert [l["text"] for l in report["lines"]] == ["line one", "line two"]
    assert all(l["stamp"] for l in report["lines"])
    assert out.exists() and out.read_text(encoding="utf-8").count("[") == 2
