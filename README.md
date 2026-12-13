# speaker-eq

A measured PipeWire EQ for the Framework Laptop 13 speakers (80 dB version), plus a script to measure and EQ any speaker with your phone.

![Before and after](fw13-before-after.png)

## Framework Laptop 13

```bash
cp fw13-speaker-eq.conf ~/.config/pipewire/pipewire.conf.d/
systemctl --user restart pipewire pipewire-pulse wireplumber
```

Keep your normal speaker output selected. The EQ is added automatically.

- Needs PipeWire 1.0+ and WirePlumber 0.5+.
- Made on an AMD model. If `pactl list short sinks` shows a different speaker name, put it in `filter.smart.target` in the config.
- The headphone jack uses the same output, so it gets the EQ too.
- To remove the EQ, delete the file and run the restart command again.

## Any speaker

You need `uv`, `ffmpeg` and a phone that records lossless audio (iPhone: Voice Memos → Lossless, Enhance Recording off).

1. `./speaker_eq.py sinks` lists your outputs. Pick your speaker's name.
2. Start recording on the phone at your listening spot, then run `./speaker_eq.py play --sink NAME`.
3. Copy the recording over, then run `./speaker_eq.py fit recording.m4a --name myspeaker --sink NAME`.
4. Check the graph it saves, then run `./speaker_eq.py apply`.

Run `./speaker_eq.py fit -h` to see the options (bass, tilt, max boost).

These curves come from one laptop and one phone. For the best result, measure your own.
