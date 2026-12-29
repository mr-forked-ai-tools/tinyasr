# tinyasr-stream

Steve's ears on tinyasr, for when the graphics card has no room for Whisper.
It hears the microphone through SDL2 and prints each phrase in
whisper-stream's lines, so Steve reads it as he reads whisper-stream:

```
[Start speaking]
### Transcription 0 START | t0 = 560 ms | t1 = 3600 ms
[00:00:00.000 --> 00:00:03.040]  It has been served as the capital of Avanti Kingdom.
### Transcription 0 END
```

One transcription per pause: finished sentences are held until nothing more
is being said.

```sh
tinyasr-stream -m en-es-it-pt.tzf -vm silero_vad.onnx [-c <mic>] [-t <threads>] [-l <lang>] [-hints "a|b"]
tinyasr-stream -m .. -vm .. -f clip.wav      # one 16 kHz mono clip's words, heard as live
tinyasr-stream -m .. -vm .. --play clip.wav  # a clip's lines, as if heard live
```

- `-c`: the microphone's number; every run lists them first, as
  `Capture device #N: 'name'`, before it loads the model.
- `-t`: threads, 2 by default.
- `-hints`: words to lean toward, split by `|` (Steve passes his name and
  orders).

Build and install with `SDL2_DLL=<path>/SDL2.dll sh steve/build.sh` on
Windows, `sh steve/build.sh` elsewhere. It puts the program in
`~/.local/lib/tinyasr` and the models in `~/.local/share/tinyasr`.

GPL-3.0-or-later, like tinyasr.
