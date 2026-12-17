"""lyric-timer: turn a song's audio + plain lyrics into an approximate timed .lrc.

Fully local: reuses the Faster Whisper model already installed for
local-tape-transcriber. Preview is the default (writes nothing); --run writes
the .lrc next to a NEW output path you choose. Never touches OneDrive, never
calls any API.

    py -m lyric_timer --audio 'C:\\...\\Song.wav' --lyrics 'C:\\...\\Song.txt' --output 'C:\\...\\Song.lrc' [--run]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "local-tape-transcriber"))
import transcriber as t  # approved-path rules, audio reading, model location

from .align import align, lrc_stamp, to_lrc

APP = Path(__file__).resolve().parents[1]


def transcribe(audio: Path, threads: int) -> list[dict]:
    from faster_whisper import WhisperModel
    model = WhisperModel(str(t.MODEL), device="cpu", compute_type="int8",
                         cpu_threads=threads, num_workers=1, local_files_only=True)
    signal = t.read_audio(audio, 0, t.probe(audio))
    parts, _ = model.transcribe(signal, language="en", beam_size=5,
                                vad_filter=False, condition_on_previous_text=False)
    return [{"start": float(s.start), "end": float(s.end), "text": s.text} for s in parts]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="lyric-timer", description=__doc__)
    p.add_argument("--audio", required=True)
    p.add_argument("--lyrics", required=True)
    p.add_argument("--output", required=True, help="new .lrc path; must not exist")
    p.add_argument("--threads", type=int, default=2, choices=[1, 2, 3, 4])
    p.add_argument("--run", action="store_true")
    p.add_argument("--json", action="store_true", help="emit one machine-readable JSON object (with the timed lines after --run)")
    a = p.parse_args(argv)

    audio = t.approved(a.audio, exists=True)
    lyrics = t.approved(a.lyrics, exists=True)
    output = t.approved(a.output, exists=False)
    if output.suffix.lower() != ".lrc":
        t.fail("Output must be a .lrc file")

    lines = lyrics.read_text(encoding="utf-8-sig").splitlines()
    if not a.run:
        print(json.dumps({"mode": "preview", "audio": str(audio), "output": str(output),
                          "lyric_lines": len([l for l in lines if l.strip()]),
                          "note": "No model run in preview; add --run to transcribe and write the .lrc.",
                          "api_calls": 0}, indent=2))
        return 0
    if not t.MODEL.is_dir():
        t.fail("Local speech model is missing (expected under local-tape-transcriber/models).")
    segments = transcribe(audio, a.threads)
    pairs = align(lines, segments)
    t.exclusive(output, to_lrc(pairs))
    if a.json:
        print(json.dumps({"mode": "run", "output": str(output), "timed_lines": len(pairs),
                          "lines": [{"start": round(s, 3), "stamp": lrc_stamp(s), "text": ln}
                                    for s, ln in pairs],
                          "api_calls": 0, "local_only": True,
                          "note": "Timings are approximate; review against the audio before use."}))
    else:
        print(f"Wrote {output} ({len(pairs)} timed lines, approximate). api_calls=0, local only.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
