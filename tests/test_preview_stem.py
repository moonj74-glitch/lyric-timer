import pytest
from lyric_timer import cli


def test_preview_checks_stem(tmp_path, monkeypatch):
    def check(path, exists):
        if str(path).endswith("missing.wav") and exists:
            raise ValueError("missing stem")
        return tmp_path / path
    monkeypatch.setattr(cli.t, "approved", check)
    monkeypatch.setattr(cli, "read_lyrics", lambda path: ["aa bb"])
    with pytest.raises(ValueError, match="missing stem"):
        cli.main(["--audio", "a.wav", "--lyrics", "a.txt", "--output", "a.lrc",
                  "--stem", "missing.wav"])
