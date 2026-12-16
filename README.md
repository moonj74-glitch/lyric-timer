# Lyric Timer

Turns a song's audio + plain-lyrics file into an **approximate timed `.lrc`**, fully
local and free — it reuses the Faster Whisper `small.en` model already installed for
`local-tape-transcriber`. No API key, no network, no cost.

The `.lrc` feeds Shot List Maker (which already reads `.lrc` for exact timing) and can
supply approximate SRT captions for the animator.

## Use

```
py -m lyric_timer --audio 'C:\...\Song.wav' --lyrics 'C:\...\Song.txt' --output 'C:\...\Song.lrc'          # preview, writes nothing
py -m lyric_timer --audio 'C:\...\Song.wav' --lyrics 'C:\...\Song.txt' --output 'C:\...\Song.lrc' --run    # transcribe + write
```

Paths must be absolute local paths on `C:\` outside OneDrive; the output must not exist.
Timings are approximate (no word-level timestamps): each lyric line is placed at the best
matching transcript segment. Review against the audio before using for sync-critical work.

## Tests

```
py -m unittest discover -s tests
```

Pure alignment tests only — no model or audio needed.
