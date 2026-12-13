#!/usr/bin/env -S uv run -q --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy", "matplotlib"]
# ///
"""
speaker_eq.py - measure any speaker with a phone mic and build a PipeWire EQ for it.

Workflow (works for laptop speakers, Bluetooth speakers, soundbars, anything PipeWire can play to):

  1. ./speaker_eq.py sinks                       list output devices and their node names
  2. ./speaker_eq.py remove NAME                 (only if an EQ from this tool is already on that device)
  3. ./speaker_eq.py play --sink SINK            start the phone recording FIRST, then run this
                                                 (plays 3 log sweeps, ~35 s; quiet by default, see --level)
  4. copy the phone recording to this computer (any format ffmpeg reads: m4a/ALAC, wav, caf...)
  5. ./speaker_eq.py fit REC --name NAME --sink SINK
                                                 measures, fits, writes the PipeWire config + a graph PNG
  6. ./speaker_eq.py apply                       restart PipeWire so the EQ goes live

Phone settings (iPhone Voice Memos): Settings > Apps > Voice Memos > Audio Quality = Lossless;
turn off Enhance Recording / Voice Isolation. Hold the phone where your head is, mic towards the speaker.

The EQ is installed as a WirePlumber "smart filter": apps keep choosing the real device, and the
EQ is inserted in front of it automatically. Needs PipeWire >= 1.0 and WirePlumber >= 0.5.
Requires: uv (runs this with numpy/scipy/matplotlib), ffmpeg, pw-play.
"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, wave
from pathlib import Path

import numpy as np

FS = 48000
F1, F2, SWEEP_S = 20.0, 20000.0, 8.0
LEAD_S, GAP_S, REPEATS = 2.0, 3.0, 3   # 3 s gaps leave room for Bluetooth delay + room decay
CONF_DIR = Path.home() / ".config/pipewire/pipewire.conf.d"
PREFIX = "speaker-eq-"


# ---------------------------------------------------------------- sweep
def sweep():
    t = np.arange(int(SWEEP_S * FS)) / FS
    L = SWEEP_S / np.log(F2 / F1)
    s = np.sin(2 * np.pi * F1 * L * (np.exp(t / L) - 1))
    n = int(0.05 * FS)
    w = np.ones_like(s); w[:n] = np.hanning(2 * n)[:n]; w[-n:] = np.hanning(2 * n)[n:]
    return s * w


def write_wav(path, x, ch=2):
    pcm = (np.clip(np.stack([x] * ch, 1), -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(ch); f.setsampwidth(2); f.setframerate(FS); f.writeframes(pcm.tobytes())


def cmd_play(a):
    lvl = 10 ** (a.level / 20)
    s = sweep() * lvl
    sig = np.concatenate([np.zeros(int(LEAD_S * FS))] + [np.concatenate([s, np.zeros(int(GAP_S * FS))])] * REPEATS)
    tmp = Path(tempfile.mkdtemp()) / "sweep.wav"
    write_wav(tmp, sig)
    if a.save:
        shutil.copy(tmp, a.save); print("saved", a.save)
    if a.no_play:
        return
    print(f"Playing 3 sweeps at {a.level} dBFS on {a.sink or 'the default output'} (~{len(sig)/FS:.0f} s).")
    print("Too loud? Ctrl+C and lower the device volume or use --level -24.")
    cmd = ["pw-play"] + (["--target", a.sink] if a.sink else []) + [str(tmp)]
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------- measurement
def read_audio(path):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-ar", str(FS),
                        "-c:a", "pcm_s32le", str(out)], check=True)
        with wave.open(str(out)) as w:
            n = w.getnchannels()
            x = np.frombuffer(w.readframes(w.getnframes()), "<i4").reshape(-1, n) / 2**31
    return x


def smooth(f, y, frac=6):
    out = np.empty_like(y)
    lo, hi = 2 ** (-1 / (2 * frac)), 2 ** (1 / (2 * frac))
    for i, fc in enumerate(f):
        if fc <= 0:
            out[i] = y[i]; continue
        k = (f >= fc * lo) & (f <= fc * hi)
        out[i] = np.sqrt(np.mean(y[k] ** 2))
    return out


def measure(path, window_ms):
    """Deconvolve the recorded sweeps (Farina). Returns freq grid and smoothed magnitude in dB."""
    x = read_audio(path)
    s = sweep()
    t = np.arange(len(s)) / FS
    inv = s[::-1] * np.exp(-t / (SWEEP_S / np.log(F2 / F1)))
    N = 1 << int(np.ceil(np.log2(len(x) + len(inv))))
    NF = 1 << 16
    f = np.fft.rfftfreq(NF, 1 / FS)
    # reference: the sweep's own response through the inverse filter (removes its spectral tilt)
    h0 = np.fft.irfft(np.fft.rfft(s, N) * np.fft.rfft(inv, N), N)
    p0 = int(np.argmax(np.abs(h0)))
    pre, post = int(0.003 * FS), int(window_ms / 1000 * FS)
    win = np.ones(pre + post); win[pre:] = np.hanning(2 * post)[post:]
    H0 = np.abs(np.fft.rfft(h0[p0 - pre:p0 + post] * win, NF))
    mags, spreads = [], []
    sep = int((SWEEP_S + GAP_S) * FS * 0.8)
    for ch in range(x.shape[1]):
        h = np.fft.irfft(np.fft.rfft(x[:, ch], N) * np.fft.rfft(inv, N), N)
        a = np.abs(h).copy(); peaks = []
        for _ in range(REPEATS):
            i = int(np.argmax(a)); peaks.append(i); a[max(0, i - sep):i + sep] = 0
        lv = []
        for p in sorted(peaks):
            if p - pre < 0 or p + post > len(h):
                continue
            lv.append(20 * np.log10(np.abs(h[p]) + 1e-12))
            mags.append(np.abs(np.fft.rfft(h[p - pre:p + post] * win, NF)) / (H0 + 1e-12))
        if lv:
            spreads.append(max(lv) - min(lv))
    if len(mags) < 2:
        sys.exit("Could not find the sweeps in the recording. Was it recorded while `play` ran?")
    spread = max(spreads)
    if spread > 4:
        print(f"warning: sweep levels differ by {spread:.1f} dB between repeats (noise or movement?)")
    peak = np.abs(x).max()
    if peak > 0.98:
        print("warning: the recording clipped - re-record with the speaker quieter")
    m = np.sqrt(np.mean(np.square(mags), 0))
    db = 20 * np.log10(smooth(f, m) + 1e-12)
    db[(f < 25) | (f > 18000)] = np.nan   # sweep fades in/out at the ends: no valid data there
    return f, db


# ---------------------------------------------------------------- biquads (RBJ cookbook, as PipeWire's builtins)
def _resp(b, a, f):
    z = np.exp(-1j * 2 * np.pi * f / FS)
    return 20 * np.log10(np.abs((b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)) + 1e-12)


def peq(fr, g, q, f):
    A = 10 ** (g / 40); w = 2 * np.pi * fr / FS; al = np.sin(w) / (2 * q)
    return _resp([1 + al * A, -2 * np.cos(w), 1 - al * A], [1 + al / A, -2 * np.cos(w), 1 - al / A], f)


def hpf(fr, q, f):
    w = 2 * np.pi * fr / FS; al = np.sin(w) / (2 * q); c = np.cos(w)
    return _resp([(1 + c) / 2, -(1 + c), (1 + c) / 2], [1 + al, -2 * c, 1 - al], f)


def shelf(kind, fr, g, f, q=0.707):
    A = 10 ** (g / 40); w = 2 * np.pi * fr / FS; c = np.cos(w); al = np.sin(w) / (2 * q); sA = 2 * np.sqrt(A) * al
    if kind == "high":
        b = [A * ((A + 1) + (A - 1) * c + sA), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sA)]
        a = [(A + 1) - (A - 1) * c + sA, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sA]
    else:
        b = [A * ((A + 1) - (A - 1) * c + sA), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - sA)]
        a = [(A + 1) + (A - 1) * c + sA, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - sA]
    return _resp(b, a, f)


# ---------------------------------------------------------------- target + fit
def target(f, bass_db, tilt):
    """Flat 1 kHz reference, gentle downward tilt above 1 kHz (dB/octave), optional bass shelf below ~120 Hz."""
    t = np.where(f > 1000, -tilt * np.log2(np.maximum(f, 1) / 1000), 0.0)
    if bass_db:
        t = t + bass_db / (1 + (np.maximum(f, 1) / 120) ** 2)
    return t


def usable_range(f, db, ref):
    """Where the speaker is within 10 dB of its midband level (don't EQ outside that)."""
    ok = (db - ref) > -10
    mid = np.argmin(np.abs(f - 1000))
    lo = mid
    while lo > 0 and (ok[lo - 1] or f[lo - 1] > 0.9 * f[lo]):  # tolerate tiny gaps
        if not ok[lo - 1] and not ok[max(lo - 20, 0)]:
            break
        lo -= 1
    hi = mid
    while hi < len(f) - 1 and ok[hi + 1]:
        hi += 1
    return max(f[lo], 30.0), min(f[hi], 18000.0)


def fit(f, db, a):
    from scipy.optimize import least_squares
    k = (f > 300) & (f < 3000)
    ref = np.nanmean(db[k])
    raw = db - ref
    flo, fhi = usable_range(f, raw, 0.0)
    flo = max(flo, a.hp * 1.3 if a.hp else 0, a.fmin)
    fhi = min(fhi, a.fmax)
    band = (f >= flo) & (f <= fhi)
    F = np.geomspace(flo, fhi, 400)
    R = np.interp(F, f, raw)
    T = target(F, a.bass, a.tilt)
    HP = [(a.hp, 0.707)] * 2 if a.hp else []
    base = R + sum(hpf(fr, q, F) for fr, q in HP)
    n = a.filters
    # initial guesses: biggest deviations first
    err = base - T; cand = []
    e = err.copy()
    for _ in range(n):
        i = int(np.argmax(np.abs(e))); cand.append(F[i])
        e[np.abs(np.log2(F / F[i])) < 0.35] = 0
    p0, lo, hi = [], [], []
    for fc in cand:
        g0 = float(np.clip(-np.interp(fc, F, err), -a.max_cut, a.max_boost))
        p0 += [fc, g0, 1.5]; lo += [flo, -a.max_cut, 0.5]; hi += [fhi, a.max_boost, a.max_q]
    p0 += [min(5000, fhi / 2), 0.0]; lo += [min(2000, fhi / 4), -6]; hi += [max(min(10000, fhi), min(2000, fhi / 4) + 1), a.max_boost]
    p0 = list(np.clip(p0, lo, hi))

    def eq(p, ff):
        y = sum(hpf(fr, q, ff) for fr, q in HP) if HP else np.zeros_like(ff)
        for i in range(n):
            y = y + peq(p[3 * i], p[3 * i + 1], p[3 * i + 2], ff)
        return y + shelf("high", p[3 * n], p[3 * n + 1], ff)

    def resid(p):
        e = eq(p, F)
        gains = np.array([p[3 * i + 1] for i in range(n)] + [p[3 * n + 1]])
        return np.concatenate([(R + e - T), 3 * np.maximum(0, e - a.max_boost), 0.6 * gains])

    r = least_squares(resid, p0, bounds=(lo, hi))
    p = r.x
    filters = [dict(type="peaking", freq=float(p[3 * i]), gain=float(p[3 * i + 1]), q=float(p[3 * i + 2]))
               for i in range(n) if abs(p[3 * i + 1]) >= 0.5]
    filters.sort(key=lambda d: d["freq"])
    if abs(p[3 * n + 1]) >= 0.5:
        filters.append(dict(type="highshelf", freq=float(p[3 * n]), gain=float(p[3 * n + 1]), q=0.707))
    hp_list = [dict(type="highpass", freq=float(fr), q=q) for fr, q in HP]

    G = np.geomspace(20, 20000, 600)
    def eq_of(fl, ff):
        y = np.zeros_like(ff)
        for d in fl:
            if d["type"] == "peaking": y += peq(d["freq"], d["gain"], d["q"], ff)
            elif d["type"] == "highshelf": y += shelf("high", d["freq"], d["gain"], ff)
            elif d["type"] == "highpass": y += hpf(d["freq"], d["q"], ff)
        return y
    eqG = eq_of(hp_list + filters, G)
    pre = -(max(0.0, eqG.max()) + 0.5)
    kF = (F > max(flo, 200)) & (F < min(fhi, 8000))
    before = np.sqrt(np.mean((R - T)[kF] ** 2)); after = np.sqrt(np.mean((R + eq_of(hp_list + filters, F) - T)[kF] ** 2))
    return dict(filters=hp_list + filters, preamp_db=round(pre, 1), range=(flo, fhi),
                G=G, rawG=np.interp(G, f, raw), eqG=eqG, targetG=target(G, a.bass, a.tilt),
                rms_before=before, rms_after=after)


# ---------------------------------------------------------------- outputs
def pw_conf(name, sink, filters, preamp_db, note):
    nodes = [f'{{ type = builtin name = pre label = mixer control = {{ "Gain 1" = {10 ** (preamp_db / 20):.4f} }} }}']
    label = {"peaking": "bq_peaking", "highshelf": "bq_highshelf", "highpass": "bq_highpass"}
    for i, d in enumerate(filters):
        g = d.get("gain", 0.0)
        nodes.append(f'{{ type = builtin name = f{i} label = {label[d["type"]]} control = '
                     f'{{ "Freq" = {d["freq"]:.1f} "Q" = {d["q"]:.3f} "Gain" = {g:.2f} }} }}')
    names = ["pre"] + [f"f{i}" for i in range(len(filters))]
    links = [f'{{ output = "{x}:Out" input = "{y}:In" }}' for x, y in zip(names, names[1:])]
    ind = "\n                "
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
    return f"""# Speaker EQ "{name}" - generated by speaker_eq.py
# {note}
# Smart filter: apps pick the real device; this EQ is inserted in front of it automatically.
context.modules = [
{{   name = libpipewire-module-filter-chain
    args = {{
        node.description = "{name} EQ (automatic - do not select)"
        media.name       = "{name} EQ (automatic - do not select)"
        filter.graph = {{
            nodes = [{ind}{ind.join(nodes)}
            ]
            links = [{ind}{ind.join(links)}
            ]
            inputs  = [ "pre:In 1" ]
            outputs = [ "{names[-1]}:Out" ]
        }}
        audio.channels = 2
        audio.position = [ FL FR ]
        capture.props = {{
            node.name   = "effect_input.speaker_eq_{safe}"
            media.class = Audio/Sink
            filter.smart = true
            filter.smart.name = "speaker-eq-{safe}"
            filter.smart.target = {{ node.name = "{sink}" }}
        }}
        playback.props = {{
            node.name     = "effect_output.speaker_eq_{safe}"
            node.passive  = true
        }}
    }}
}}
]
"""


def plot(path, res, name):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    G, raw, eq, T = res["G"], res["rawG"], res["eqG"], res["targetG"]
    flo, fhi = res["range"]
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=130)
    k = (G >= flo) & (G <= fhi)
    ax.fill_between(G[k], T[k] - 3, T[k] + 3, color="#00b894", alpha=0.15, lw=0, label="Target band ±3 dB")
    ax.semilogx(G, raw, ":", color="#888780", lw=2, label="Measured, no EQ")
    ax.semilogx(G, raw + eq, color="#257de0", lw=2.2, label="Predicted with EQ")
    ax.semilogx(G, eq + res["preamp_db"], "--", color="#f47230", lw=1.4, label=f"EQ curve (incl. {res['preamp_db']} dB preamp)")
    ax.set_xlim(20, 20000); ax.set_ylim(-30, 15)
    ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000])
    ax.set_xticklabels(["20", "50", "100", "200", "500", "1k", "2k", "5k", "10k", "20k"])
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("dB (0 = 300 Hz-3 kHz average)")
    ax.grid(True, which="major", color="#e7e7e7"); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_title(f"{name}: phone-mic measurement, 1/6-octave smoothed", fontsize=11, loc="left")
    ax.legend(loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ---------------------------------------------------------------- commands
def cmd_sinks(a):
    out = subprocess.run(["pactl", "-f", "json", "list", "sinks"], capture_output=True, text=True, check=True).stdout
    for s in json.loads(out):
        kind = "EQ filter" if s["name"].startswith("effect_input.") else "device"
        print(f'{s["name"]:70s} {kind:9s} {s["description"]}')
    print("\nUse the device's name (first column) with --sink. Bluetooth devices start with bluez_output.")


def cmd_fit(a):
    f, db = measure(a.recording, a.window)
    res = fit(f, db, a)
    flo, fhi = res["range"]
    print(f"usable range: {flo:.0f} Hz - {fhi:.0f} Hz")
    print(f"deviation from target (rms): {res['rms_before']:.1f} dB -> {res['rms_after']:.1f} dB")
    print(f"preamp: {res['preamp_db']} dB")
    for d in res["filters"]:
        g = f'{d["gain"]:+5.1f} dB' if "gain" in d else "        "
        print(f'  {d["type"]:9s} {d["freq"]:7.0f} Hz {g}  Q {d["q"]:.2f}')
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", a.name)
    outdir = Path(a.out) if a.out else CONF_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    conf = outdir / f"{PREFIX}{safe}.conf"
    note = (f"measured {__import__('datetime').date.today()}; range {flo:.0f}-{fhi:.0f} Hz; tilt {a.tilt} dB/oct; "
            f"bass {a.bass:+} dB; max boost {a.max_boost} dB; Q<={a.max_q}")
    if conf.exists():
        shutil.copy(conf, conf.with_suffix(".conf.bak")) if outdir != CONF_DIR else \
            shutil.copy(conf, CONF_DIR.parent / (conf.name + ".bak"))
    conf.write_text(pw_conf(a.name, a.sink, res["filters"], res["preamp_db"], note))
    png = Path(a.plot or f"{PREFIX}{safe}.png")
    plot(png, res, a.name)
    print(f"\nwrote {conf}\nwrote {png}")
    if outdir == CONF_DIR:
        print("Run `speaker_eq.py apply` to make it live.")


def cmd_apply(a):
    subprocess.run(["systemctl", "--user", "restart", "pipewire", "pipewire-pulse", "wireplumber"], check=True)
    print("PipeWire restarted. Keep using the real device as output; the EQ is inserted automatically.")


def cmd_remove(a):
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", a.name)
    conf = CONF_DIR / f"{PREFIX}{safe}.conf"
    if not conf.exists():
        sys.exit(f"no EQ named {a.name} ({conf} not found)")
    shutil.move(conf, CONF_DIR.parent / (conf.name + ".removed"))
    print(f"moved {conf.name} out of pipewire.conf.d (kept as ~/.config/pipewire/{conf.name}.removed)")
    print("Run `speaker_eq.py apply` to take it out of the audio path.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("sinks", help="list output devices").set_defaults(fn=cmd_sinks)
    p = sp.add_parser("play", help="play the measurement sweeps")
    p.add_argument("--sink", help="device node name (default: current default output)")
    p.add_argument("--level", type=float, default=-18, help="sweep level in dBFS (default -18; quieter = more negative)")
    p.add_argument("--save", help="also save the sweep WAV here (to play it from another device)")
    p.add_argument("--no-play", action="store_true")
    p.set_defaults(fn=cmd_play)
    p = sp.add_parser("fit", help="analyse a recording and write the EQ")
    p.add_argument("recording")
    p.add_argument("--name", required=True, help="short name for this speaker, e.g. theatre")
    p.add_argument("--sink", required=True, help="device node name the EQ attaches to (see `sinks`)")
    p.add_argument("--filters", type=int, default=8, help="number of peaking filters (default 8)")
    p.add_argument("--max-boost", type=float, default=6.0, help="max boost in dB (default 6)")
    p.add_argument("--max-cut", type=float, default=12.0, help="max cut in dB (default 12)")
    p.add_argument("--max-q", type=float, default=3.0, help="narrowest filter allowed (default Q 3)")
    p.add_argument("--hp", type=float, default=0, help="protective high-pass in Hz (0 = none; ~150 for laptops)")
    p.add_argument("--bass", type=float, default=0, help="extra bass shelf below ~120 Hz in the target, dB (e.g. 4 for a sub/theatre)")
    p.add_argument("--tilt", type=float, default=0.8, help="treble tilt above 1 kHz in dB/octave (default 0.8)")
    p.add_argument("--fmin", type=float, default=20, help="don't EQ below this (Hz)")
    p.add_argument("--fmax", type=float, default=14000, help="don't EQ above this (Hz); phone mics get unreliable up top")
    p.add_argument("--window", type=float, default=200, help="analysis window ms (default 200; longer = more room bass)")
    p.add_argument("--out", help="write the config here instead of ~/.config/pipewire/pipewire.conf.d")
    p.add_argument("--plot", help="graph PNG path (default ./speaker-eq-NAME.png)")
    p.set_defaults(fn=cmd_fit)
    sp.add_parser("apply", help="restart PipeWire to load EQ changes").set_defaults(fn=cmd_apply)
    p = sp.add_parser("remove", help="take an EQ made by this tool out")
    p.add_argument("name"); p.set_defaults(fn=cmd_remove)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
