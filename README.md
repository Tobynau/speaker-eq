# Framework Laptop 13 speaker EQ

PipeWire EQ for the Framework Laptop 13 (80 dB speakers). Based on [Philonmetal's preset](https://community.frame.work/t/speakers-sound-quality/1078/66) and re-tuned from measurements.

*Measured with an iPhone 17 Pro (lossless Voice Memos) at roughly head position.*

![Before and after](fw13-before-after.png)

## Install

```bash
cp fw13-speaker-eq.conf ~/.config/pipewire/pipewire.conf.d/
systemctl --user restart pipewire pipewire-pulse wireplumber
```

For a flat (neutral) tune, copy `fw13-speaker-eq-flat.conf` instead. Use only one of the two.

Needs PipeWire 1.0+ and WirePlumber 0.5+. To remove it, delete the file and run the restart command again.
