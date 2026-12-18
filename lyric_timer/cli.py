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

from .align import align_verbose, lrc_stamp, to_lrc

APP = Path(__file__).resolve().parents[1]


def transcribe(audio: Path, threads: int, word_timestamps: bool = False) -> list[dict]:
    from faster_whisper import WhisperModel
    model = WhisperModel(str(t.MODEL), device="cpu", compute_type="int8",
                         cpu_threads=threads, num_workers=1, local_files_only=True)
    signal = t.read_audio(audio, 0, t.probe(audio))
    parts, _ = model.transcribe(signal, language="en", beam_size=5,
                                vad_filter=False, condition_on_previous_text=False,
                                word_timestamps=word_timestamps)
    segs = []
    for s in parts:
        seg = {"start": float(s.start), "end": float(s.end), "text": s.text}
        if word_timestamps and getattr(s, "words", None):
            seg["words"] = [{"start": float(w.start), "end": float(w.end), "word": w.word}
                            for w in s.words]
        segs.append(seg)
    return segs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="lyric-timer", description=__doc__)
    p.add_argument("--audio", required=True)
    p.add_argument("--lyrics", required=True)
    p.add_argument("--output", required=True, help="new .lrc path; must not exist")
    p.add_argument("--threads", type=int, default=2, choices=[1, 2, 3, 4])
    p.add_argument("--run", action="store_true")
    p.add_argument("--json", action="store_true", help="emit one machine-readable JSON object (with the timed lines after --run)")
    p.add_argument("--stem", help="transcribe this vocal-stem file instead of the full mix")
    p.add_argument("--words", action="store_true", help="use Whisper word-level timestamps for finer line starts (slower)")
    p.add_argument("--window", type=int, default=8, help="matching window: segments ahead of the cursor (default 8)")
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
    source = t.approved(a.stem, exists=True) if a.stem else audio
    segments = transcribe(source, a.threads, word_timestamps=a.words)
    pairs, report = align_verbose(lines, segments, window=a.window)
    t.exclusive(output, to_lrc(pairs))
    doubtful = [r for r in report if r["flagged"]]
    if a.json:
        print(json.dumps({"mode": "run", "output": str(output), "timed_lines": len(pairs),
                          "source": str(source), "word_timestamps": a.words,
                          "lines": [{"start": r["start"], "stamp": lrc_stamp(r["start"]),
                                     "text": r["line"], "score": r["score"],
                                     "doubtful": r["flagged"]} for r in report],
                          "doubtful_lines": [r["line"] for r in doubtful],
                          "api_calls": 0, "local_only": True,
                          "note": "Timings are approximate; doubtful lines are named, not silently fixed. Review against the audio before use."}))
    else:
        print(f"Wrote {output} ({len(pairs)} timed lines, approximate). api_calls=0, local only.")
        if doubtful:
            print(f"Doubtful lines ({len(doubtful)}) — listen and fix by hand:")
            for r in doubtful:
                print(f"  [{lrc_stamp(r['start'])}] (score {r['score']}) {r['line']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
