"""CLI regressions. Author: Vibe Computer Code."""
import json
from pathlib import Path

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
    assert not out.exists() and not cli.confidence_path(out).exists()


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
    sidecar = cli.confidence_path(out)
    assert sidecar.exists() and report["confidence_sidecar"] == str(sidecar)
    saved = json.loads(sidecar.read_text(encoding="utf-8"))
    assert saved["schema"] == "lyric-timer/confidence-v1"
    assert saved["summary"]["timed_lines"] == 2 and len(saved["lines"]) == 2


def test_run_writes_matched_lrc_and_complete_sidecar(inputs, capsys, monkeypatch, tmp_path):
    audio, lyrics, out = inputs
    lyrics.write_text("line one\nmissing line\nline two\n", encoding="utf-8")
    monkeypatch.setattr(cli.t, "MODEL", tmp_path)
    monkeypatch.setattr(cli, "transcribe",
                        lambda a, t, word_timestamps=False: [
                            {"start": 0.0, "end": 2.0, "text": "line one"},
                            {"start": 2.0, "end": 4.0, "text": "line two"}])
    rc = cli.main(["--audio", str(audio), "--lyrics", str(lyrics), "--output", str(out),
                   "--run", "--json"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["timed_lines"] == 2 and report["unmatched_lines"] == 1
    assert report["unmatched_line_indices"] == [1]
    assert report["lines"][1]["stamp"] is None and report["lines"][1]["start"] is None
    assert out.read_text(encoding="utf-8").count("[") == 2
    saved = json.loads(cli.confidence_path(out).read_text(encoding="utf-8"))
    assert len(saved["lines"]) == 3
    assert saved["lines"][1]["status"] == "unmatched"
    assert saved["lines"][1]["stamp"] is None


def test_non_json_print_handles_unmatched_without_formatting_none(inputs, capsys, monkeypatch, tmp_path):
    audio, lyrics, out = inputs
    lyrics.write_text("missing line\n", encoding="utf-8")
    monkeypatch.setattr(cli.t, "MODEL", tmp_path)
    monkeypatch.setattr(cli, "transcribe",
                        lambda a, t, word_timestamps=False: [{"start": 0, "end": 1, "text": "different"}])
    assert cli.main(["--audio", str(audio), "--lyrics", str(lyrics),
                     "--output", str(out), "--run", "--no-words"]) == 0
    printed = capsys.readouterr().out
    assert "unmatched: not_heard" in printed
    assert out.read_text(encoding="utf-8") == ""
    assert cli.confidence_path(out).exists()


def test_json_stdout_is_ascii_for_windows_redirection(inputs, capsys, monkeypatch, tmp_path):
    audio, lyrics, out = inputs
    lyrics.write_text("café\n", encoding="utf-8")
    monkeypatch.setattr(cli.t, "MODEL", tmp_path)
    monkeypatch.setattr(cli, "transcribe",
                        lambda a, t, word_timestamps=False: [{"start": 0, "end": 1, "text": "cafe"}])
    assert cli.main(["--audio", str(audio), "--lyrics", str(lyrics),
                     "--output", str(out), "--run", "--json"]) == 0
    raw = capsys.readouterr().out
    assert all(ord(char) < 128 for char in raw)
    assert json.loads(raw)["lines"][0]["text"] == "café"


def test_existing_sidecar_blocks_run_before_transcription(inputs, monkeypatch, tmp_path):
    audio, lyrics, out = inputs
    sidecar = cli.confidence_path(out)
    sidecar.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(cli.t, "MODEL", tmp_path)
    monkeypatch.setattr(cli, "transcribe",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not run")))
    with pytest.raises(ValueError, match="Output already exists"):
        cli.main(["--audio", str(audio), "--lyrics", str(lyrics),
                  "--output", str(out), "--run"])
    assert not out.exists() and sidecar.read_text(encoding="utf-8") == "keep"


def test_sidecar_publication_failure_preserves_new_lrc_and_reports_it(inputs, monkeypatch, tmp_path):
    audio, lyrics, out = inputs
    monkeypatch.setattr(cli.t, "MODEL", tmp_path)
    monkeypatch.setattr(cli, "transcribe",
                        lambda a, t, word_timestamps=False: [{"start": 0, "end": 2, "text": "line one line two"}])
    real_exclusive = cli.t.exclusive
    def fail_sidecar(path, data):
        if Path(path) == cli.confidence_path(out):
            raise OSError("synthetic sidecar failure")
        return real_exclusive(path, data)
    monkeypatch.setattr(cli.t, "exclusive", fail_sidecar)
    with pytest.raises(RuntimeError, match="new LRC remains"):
        cli.main(["--audio", str(audio), "--lyrics", str(lyrics),
                  "--output", str(out), "--run"])
    assert out.exists() and not cli.confidence_path(out).exists()


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "utf-16"])
def test_lyrics_saved_by_older_programs_are_read(tmp_path, encoding):
    path = tmp_path / "song.txt"
    path.write_text("I don\u2019t know\nCaf\u00e9 light\n", encoding=encoding)
    assert cli.read_lyrics(path) == ["I don\u2019t know", "Caf\u00e9 light"]


def test_the_preview_reads_an_older_lyrics_file(inputs, capsys):
    audio, lyrics, out = inputs
    lyrics.write_text("I don\u2019t know\nline two\n", encoding="cp1252")
    assert cli.main(["--audio", str(audio), "--lyrics", str(lyrics), "--output", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["lyric_lines"] == 2


@pytest.mark.parametrize("more, asked", [([], True), (["--words"], True), (["--no-words"], False)])
def test_every_word_is_timed_unless_told_not_to(inputs, monkeypatch, tmp_path, more, asked):
    """Without word timing, real songs came out wrong by up to 19 seconds (Claude Code PC seat, 2027-01-01)."""
    audio, lyrics, out = inputs
    seen = []
    monkeypatch.setattr(cli.t, "MODEL", tmp_path)
    monkeypatch.setattr(cli, "transcribe", lambda a, t, word_timestamps=False: seen.append(word_timestamps) or [])
    cli.main(["--audio", str(audio), "--lyrics", str(lyrics), "--output", str(out), "--run", *more])
    assert seen == [asked]
