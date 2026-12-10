#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sound.py -- the complete sound engine for the 65 s cel-animated short
            (the vain conjurer, the Ace of Stars, and the world that folds).

    python3 sound.py events.json out.wav

Writes a 48 kHz / 24-bit / stereo WAV, exactly 65.0 s long, built from
nothing but numpy + scipy:

  * a through-composed, Mickey-Mousing score in D Hijaz (D Eb F# G A Bb C)
    at 120 BPM (1 bar = 2.0 s): Karplus-Strong oud (double course) and
    pizzicato, darbuka (doum / tek / ka), riq jingles, ney lead with breath,
    vibrato and portamento, saw drone and string pads, celesta / glockenspiel,
    slide whistles, woodblock, a Shepard-tone endless staircase and a pair of
    grumbling bassoon "heads";
  * an event-driven cartoon SFX layer read from events.json (re-read on
    every run, so regenerate it freely);
  * mixing: per-bus EQ, sidechain ducking of the music under dense SFX,
    two home-made FDN reverbs (room + hall), glue compression, loudness
    normalisation to about -15 LUFS and a true-peak limiter (<= -1.5 dBTP).

events.json is a list of
    {"t": s, "type": str, "gain": 0..1, "pan": -1..1, "pitch": semitones,
     "dur": s (optional)}
Types: card_flick riffle whoosh pop tiptoe step stomp thud splat clap boing
       slide_up slide_down sparkle swish zip tick glint pfft thwack flipwood
       blizzard snake loop hat_fall boom.  ('step' pitch 0 = D4; rising pitches
       climb a xylophone scale.)  The score's off-grid accents (the 1.45 catch,
       the 20.32 slam / 20.95 ting / 21.25 grab, the 13.78 slap, 14.0 blizzard,
       the coaster's thwacks, loop and leaps, the 61.55 snap ...) lock to the
       matching events, see CUE_SPEC.
"""
import sys
import os
import json
import math
import time
import shutil
import subprocess
import zlib

import numpy as np
from scipy import signal
import soundfile as sf

SR = 48000
DUR = 65.0
NS = int(round(SR * DUR))
BEAT = 0.5
BAR = 2.0
TWO_PI = 2.0 * np.pi
TARGET_LUFS = -15.0
CEIL_DBTP = -1.5           # limiter ceiling; leaves margin under -1.0 dBTP (ffmpeg reads ~0.15 dB higher)

RNG = np.random.default_rng(0xCE1A)


# =========================================================================
#  basics
# =========================================================================
def tt(n):
    return np.arange(n, dtype=np.float64) / SR


def mtof(m):
    return 440.0 * 2.0 ** ((np.asarray(m, dtype=np.float64) - 69.0) / 12.0)


_NN = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


def nm(s):
    """'Eb4' -> 63 ; ints pass through."""
    if not isinstance(s, str):
        return s
    v = _NN[s[0]]
    i = 1
    while i < len(s) and s[i] in 'b#':
        v += -1 if s[i] == 'b' else 1
        i += 1
    return 12 * (int(s[i:]) + 1) + v


HJ = (0, 1, 4, 5, 7, 8, 10)          # D Hijaz: D Eb F# G A Bb C


def hj(d, root=62):
    """scale degree d (0 = D4) -> midi"""
    return root + 12 * (d // 7) + HJ[d % 7]


def hum(t, ms=5.0):
    """humanised onset, +-ms milliseconds"""
    if ms <= 0:
        return t
    return t + float(np.clip(RNG.normal(0.0, ms / 2.5), -ms, ms)) / 1000.0


def hv(v, amt=0.08):
    """humanised velocity"""
    return float(v * np.clip(1.0 + RNG.normal(0.0, amt), 0.72, 1.28))


def peak_norm(x, p=1.0):
    m = float(np.max(np.abs(x))) if x.size else 0.0
    return x * (p / m) if m > 0 else x


def fade(x, a_ms=0.0, r_ms=6.0):
    x = np.array(x, dtype=np.float64, copy=True)
    n = x.shape[-1]
    if a_ms > 0:
        k = min(n, max(1, int(a_ms * SR / 1000)))
        x[..., :k] *= np.linspace(0.0, 1.0, k)
    if r_ms > 0:
        k = min(n, max(1, int(r_ms * SR / 1000)))
        x[..., n - k:] *= np.linspace(1.0, 0.0, k)
    return x


def damp_end(x, length, rel=0.04):
    """mute a ringing note at `length` seconds with a short release"""
    n = x.shape[-1]
    i = int(length * SR)
    if i >= n:
        return x
    j = min(n, i + max(1, int(rel * SR)))
    y = x[..., :j].copy()
    y[..., i:j] *= np.linspace(1.0, 0.0, j - i)
    return y


def keys(t, pts):
    """piecewise-linear automation from [(time, value), ...]"""
    return np.interp(t, [p[0] for p in pts], [p[1] for p in pts])


# ------------------------------------------------------------------ filters
_SOS = {}


def _sos(btype, f, order):
    if np.isscalar(f):
        key = (btype, round(float(f), 1), order)
    else:
        key = (btype, round(float(f[0]), 1), round(float(f[1]), 1), order)
    s = _SOS.get(key)
    if s is None:
        nyq = SR / 2
        if np.isscalar(f):
            w = float(np.clip(f, 5.0, nyq * 0.98))
        else:
            lo = float(np.clip(f[0], 5.0, nyq * 0.9))
            hi = float(np.clip(f[1], lo * 1.05, nyq * 0.98))
            w = (lo, hi)
        s = signal.butter(order, w, btype=btype, fs=SR, output='sos')
        _SOS[key] = s
    return s


def lp(x, f, order=2):
    return signal.sosfilt(_sos('lowpass', f, order), x, axis=-1)


def hp(x, f, order=2):
    return signal.sosfilt(_sos('highpass', f, order), x, axis=-1)


def bp(x, lo, hi, order=2):
    return signal.sosfilt(_sos('bandpass', (lo, hi), order), x, axis=-1)


def reson(x, f, q):
    """RBJ constant-0dB-peak band-pass (a resonant body / formant)"""
    w = TWO_PI * f / SR
    al = math.sin(w) / (2 * q)
    b = np.array([al, 0.0, -al])
    a = np.array([1 + al, -2 * math.cos(w), 1 - al])
    return signal.lfilter(b / a[0], a / a[0], x, axis=-1)


def peq(x, f, gain_db, q=1.0):
    A = 10 ** (gain_db / 40.0)
    w = TWO_PI * f / SR
    al = math.sin(w) / (2 * q)
    b = np.array([1 + al * A, -2 * math.cos(w), 1 - al * A])
    a = np.array([1 + al / A, -2 * math.cos(w), 1 - al / A])
    return signal.lfilter(b / a[0], a / a[0], x, axis=-1)


def onepole(x, tau):
    a = math.exp(-1.0 / max(1.0, tau * SR))
    return signal.lfilter([1 - a], [1, -a], x, axis=-1)


def saw(freq, phase0=0.0):
    """band-limited (polyBLEP) sawtooth for a per-sample frequency array"""
    freq = np.asarray(freq, dtype=np.float64)
    dt = np.clip(freq / SR, 1e-7, 0.45)
    ph = (phase0 + np.cumsum(dt)) % 1.0
    y = 2.0 * ph - 1.0
    m = ph < dt
    x = ph[m] / dt[m]
    y[m] -= x + x - x * x - 1.0
    m = ph > 1.0 - dt
    x = (ph[m] - 1.0) / dt[m]
    y[m] -= x * x + x + x + 1.0
    return y


def band_noise(n, fc_fn, bw=0.8, rng=None):
    """noise with a moving gaussian (log-frequency) band: STFT synthesis.
    fc_fn(t_seconds_array) -> centre frequency per frame."""
    rng = rng or RNG
    nfft, hop = 1024, 256
    nfr = n // hop + 5
    tf = np.clip((np.arange(nfr) * hop - nfft / 2) / SR, 0, n / SR)
    fc = np.clip(fc_fn(tf), 30, 20000)
    fr = np.fft.rfftfreq(nfft, 1.0 / SR)
    fr[0] = 1.0
    mag = np.exp(-0.5 * (np.log2(fr[None, :] / fc[:, None]) / bw) ** 2)
    ph = rng.uniform(0, TWO_PI, mag.shape)
    frames = np.fft.irfft(mag * np.exp(1j * ph), n=nfft, axis=1) * np.hanning(nfft)[None, :]
    out = np.zeros(nfr * hop + nfft * 2)
    for j in range(nfft // hop):
        fj = frames[j::nfft // hop].reshape(-1)
        out[j * hop:j * hop + fj.size] += fj
    out = out[nfft // 2:nfft // 2 + n]
    r = np.sqrt(np.mean(out ** 2)) + 1e-12
    return out / r * 0.3


# =========================================================================
#  bus
# =========================================================================
class Bus:
    def __init__(self, name, gain=1.0, room=0.0, hall=0.0, n=None):
        self.name, self.gain, self.room, self.hall = name, gain, room, hall
        self.n = NS if n is None else int(n)
        self.buf = np.zeros((2, self.n), dtype=np.float32 if n is None else np.float64)

    def add(self, sig, t, gain=1.0, pan=0.0):
        if sig is None or gain == 0:
            return
        sig = np.asarray(sig, dtype=np.float64)
        pan = float(np.clip(pan, -1.0, 1.0))
        if sig.ndim == 1:
            th = (pan + 1.0) * np.pi / 4.0
            l, r = sig * (math.cos(th) * math.sqrt(2)), sig * (math.sin(th) * math.sqrt(2))
        else:
            l, r = sig[0] * min(1.0, 1.0 - pan), sig[1] * min(1.0, 1.0 + pan)
        i0 = int(round(t * SR))
        n = l.shape[0]
        j0, j1 = max(0, i0), min(self.n, i0 + n)
        if j1 <= j0:
            return
        self.buf[0, j0:j1] += l[j0 - i0:j1 - i0] * gain
        self.buf[1, j0:j1] += r[j0 - i0:j1 - i0] * gain


# =========================================================================
#  instruments
# =========================================================================
# ---------------------------------------------------- Karplus-Strong core
_KS = {}


def ks_raw(f0, dur, bright, t60, pick, var):
    """Block-vectorised Karplus-Strong string.  The loop filter is a 3-tap
    symmetric low-pass (brightness) convolved with a 2-tap fractional delay
    (tuning); its shortest lag is N-1, so blocks of N-1 samples can be
    computed at once.  Cached (a few random variants per key)."""
    key = (round(float(f0), 2), round(float(dur), 2), round(float(bright), 2),
           round(float(t60), 2), round(float(pick), 2), int(var))
    y = _KS.get(key)
    if y is not None:
        return y
    rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
    n = max(16, int(dur * SR))
    P = SR / f0
    b = 0.012 + 0.238 * (1.0 - bright) ** 1.3
    w0 = TWO_PI * f0 / SR
    Pe = P
    for _ in range(4):                    # tune: loop phase delay at f0 == one period
        Ni = int(Pe)
        a = Pe - Ni
        c = np.array([b * (1 - a), b * a + (1 - 2 * b) * (1 - a), (1 - 2 * b) * a + b * (1 - a), b * a])
        Hrel = np.sum(c * np.exp(-1j * w0 * np.arange(-1, 3)))
        Pe += P - (Ni - np.angle(Hrel) / w0)
    c *= 10.0 ** (-3.0 / (t60 * f0))
    ex = rng.uniform(-1, 1, Ni)
    p = 0.9 * (1.0 - bright) ** 1.2
    ex = signal.lfilter([1 - p], [1, -p], ex)
    d = max(1, int(pick * Ni))
    ex2 = ex.copy()
    ex2[d:] -= ex[:-d]                      # pluck-position comb
    ex2 -= ex2.mean()
    ex2 /= np.max(np.abs(ex2)) + 1e-12
    off = Ni + 2
    y = np.zeros(off + n)
    m = min(Ni, n)
    y[off:off + m] = ex2[:m]
    B = Ni - 1
    c0, c1, c2, c3 = c
    for s in range(off, off + n, B):
        e = min(s + B, off + n)
        y[s:e] += (c0 * y[s - Ni + 1:e - Ni + 1] + c1 * y[s - Ni:e - Ni]
                   + c2 * y[s - Ni - 1:e - Ni - 1] + c3 * y[s - Ni - 2:e - Ni - 2])
    y = signal.lfilter([1, -1], [1, -0.995], y[off:])
    y /= np.max(np.abs(y)) + 1e-12
    _KS[key] = y
    return y


def oud_note(m, vel=0.8, length=1.5, bright=0.62, var=None):
    """double-course oud pluck with plectrum (risha) click; stereo"""
    f = float(mtof(m))
    t60 = float(np.clip(2.6 - (m - 45) * 0.05, 0.55, 2.8))
    ring = round(min(length + 0.06, t60 * 1.1) * 10) / 10 + 0.05
    br = round(float(np.clip(bright * (0.8 + 0.3 * vel), 0.05, 0.97)) * 20) / 20
    v = int(RNG.integers(3)) if var is None else var
    s1 = ks_raw(f * 1.00127, ring, br, t60, 0.12, v)
    s2 = ks_raw(f * 0.99873, ring, br, t60, 0.16, (v + 1) % 3)
    n = len(s1)
    dl = 40 + int(RNG.integers(0, 50))
    st = np.zeros((2, n + dl))
    st[0, :n] += 0.75 * s1
    st[1, :n] += 0.45 * s1
    st[0, dl:] += 0.45 * s2
    st[1, dl:] += 0.75 * s2
    k = int(0.004 * SR)
    clk = bp(RNG.standard_normal(k), 1500, 7000) * np.exp(-np.arange(k) / (0.0007 * SR))
    st[:, :k] += clk * 0.5 * (0.5 + vel)
    st = damp_end(st, length, 0.045)
    return st * (0.6 * vel)


def pizz_note(m, vel=0.8, length=0.6, bright=0.33):
    """string-section pizzicato: two detuned KS strings + finger thump"""
    f = float(mtof(m))
    t60 = 0.6 if m < 50 else (0.42 if m < 62 else 0.3)
    v = int(RNG.integers(3))
    a = ks_raw(f * 1.0023, 0.7, bright, t60, 0.3, v)
    b = ks_raw(f * 0.9977, 0.7, bright, t60, 0.22, (v + 2) % 3)
    n = len(a)
    dl = int(RNG.integers(60, 300))
    st = np.zeros((2, n + dl))
    st[0, :n] += 0.7 * a
    st[1, :n] += 0.4 * a
    st[0, dl:] += 0.4 * b
    st[1, dl:] += 0.7 * b
    tb = tt(n)
    st[:, :n] += np.sin(TWO_PI * f * tb) * np.exp(-tb / 0.05) * 0.35
    st = damp_end(st, length, 0.05)
    return fade(st, 0.4, 0) * (0.6 * vel)


# ------------------------------------------------------- celesta / glock
_BELL = {}


def bell(m, vel=0.7, kind='cel'):
    var = int(RNG.integers(2))
    key = (round(float(m), 2), kind, var)
    x = _BELL.get(key)
    if x is None:
        rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
        f = float(mtof(m))
        if kind == 'cel':
            parts = ((1.0, 1.0, 1.0), (2.0, 0.2, 0.45), (3.0, 0.07, 0.28), (4.07, 0.09, 0.17), (5.43, 0.035, 0.1))
            dec, click = 1.5 * (523.0 / f) ** 0.45, 0.12
        else:   # glockenspiel: free-free bar partials
            parts = ((1.0, 1.0, 1.0), (2.76, 0.42, 0.35), (5.40, 0.2, 0.16), (8.93, 0.09, 0.08))
            dec, click = 2.0 * (1046.0 / f) ** 0.4, 0.25
        dur = float(min(2.4, dec * 3.2)) + 0.05
        n = int(dur * SR)
        t = tt(n)
        x = np.zeros(n)
        for r, a, dm in parts:
            if f * r > 18000:
                continue
            x += a * np.sin(TWO_PI * f * r * t + rng.uniform(0, TWO_PI)) * np.exp(-t / (dec * dm))
        k = int(0.004 * SR)
        x[:k] += hp(rng.standard_normal(k), 4000) * np.exp(-np.arange(k) / (0.0006 * SR)) * click
        x = peak_norm(fade(x, 1.2, 30))
        _BELL[key] = x
    return x * vel


# ------------------------------------------------------------- darbuka
def _doum(rng, pitch=1.0, dec=0.30):
    n = int(0.8 * SR)
    t = tt(n)
    f0 = 92.0 * pitch * rng.uniform(0.97, 1.03)
    fi = f0 * (1 + 0.55 * np.exp(-t / 0.011)) * (1 - 0.05 * (1 - np.exp(-t / 0.2)))
    ph = TWO_PI * np.cumsum(fi) / SR
    x = np.sin(ph) * np.exp(-t / dec)
    for r, a, d in ((1.59, 0.30, 0.10), (2.14, 0.16, 0.06), (2.65, 0.09, 0.045), (3.16, 0.05, 0.03)):
        x += a * np.sin(r * ph + rng.uniform(0, TWO_PI)) * np.exp(-t / d)
    w = rng.standard_normal(n)
    x += bp(w, 250, 1400) * np.exp(-t / 0.016) * 1.1
    x += hp(w, 2500) * np.exp(-t / 0.0016) * 0.35
    x = np.tanh(1.5 * x) / np.tanh(1.5)
    return peak_norm(fade(x, 0.5, 40))


def _tek(rng, soft=False):
    n = int(0.35 * SR)
    t = tt(n)
    w = rng.standard_normal(n)
    crack = bp(w, 1600, 9500) * np.exp(-t / (0.008 if soft else 0.006))
    fb = 480.0 * rng.uniform(0.96, 1.04)
    modes = np.zeros(n)
    for r, a, d in ((1.0, .5, .055), (1.59, .45, .045), (2.14, .38, .04), (2.30, .3, .035),
                    (2.65, .26, .03), (2.92, .2, .026), (3.16, .16, .022), (3.5, .12, .02)):
        modes += a * np.sin(TWO_PI * fb * r * t + rng.uniform(0, TWO_PI)) * np.exp(-t / d)
    ring = np.zeros(n)
    for f in (2950, 4430, 6870):           # aluminium shell ring
        ring += np.sin(TWO_PI * f * rng.uniform(.98, 1.02) * t) * np.exp(-t / 0.14)
    if soft:
        x = lp(crack, 3800) * 1.3 + modes * 0.35 + ring * 0.006
    else:
        x = crack * 1.6 + modes * 0.5 + ring * 0.012
    return peak_norm(fade(x, 0.2, 30))


# ----------------------------------------------------------------- riq
def _jingle_ir(rng):
    n = int(0.32 * SR)
    t = tt(n)
    x = np.zeros(n)
    for f in rng.uniform(3600, 12500, 18):
        x += (f / 4000.0) ** -0.5 * np.sin(TWO_PI * f * t + rng.uniform(0, TWO_PI)) \
            * np.exp(-t / rng.uniform(0.025, 0.16))
    x += hp(rng.standard_normal(n), 6500) * np.exp(-t / 0.008) * 1.5
    return peak_norm(x)


def _riq(rng, kind):
    ir = JIR[int(rng.integers(len(JIR)))]
    dur = {'tap': 0.05, 'hit': 0.08, 'crash': 0.55}[kind]
    n = int((dur + 0.35) * SR)
    imp = np.zeros(n)
    k = {'tap': 3, 'hit': 6, 'crash': 8}[kind]
    tms = np.concatenate([[0.0], np.cumsum(rng.exponential(0.006, k - 1))])
    amps = 0.72 ** np.arange(k) * rng.uniform(0.6, 1.0, k)
    amps[0] = 1.0
    np.add.at(imp, np.minimum(n - 1, (tms * SR).astype(int)), amps)
    if kind == 'crash':
        ts = rng.uniform(0.01, dur, 90)
        np.add.at(imp, (ts * SR).astype(int), 0.5 * np.exp(-ts / 0.18) * rng.uniform(0.3, 1, 90))
    x = signal.fftconvolve(imp, ir)[:n]
    if kind != 'tap':
        t = tt(n)
        x += 0.5 * (np.sin(TWO_PI * 340 * t) * np.exp(-t / 0.035)
                    + 0.6 * bp(rng.standard_normal(n), 300, 2000) * np.exp(-t / 0.01))
    return peak_norm(fade(x, 0.1, 40))


def riq_shake(dur, v0=0.2, v1=1.0, rate=150.0):
    n = int((dur + 0.35) * SR)
    cnt = max(1, int(RNG.poisson(rate * dur)))
    ts = np.sort(RNG.uniform(0, dur, cnt))
    env = v0 + (v1 - v0) * (ts / dur) ** 1.5
    imp = np.zeros(n)
    np.add.at(imp, (ts * SR).astype(int), env * RNG.uniform(0.3, 1.0, cnt))
    x = signal.fftconvolve(imp, JIR[int(RNG.integers(len(JIR)))])[:n]
    return fade(x, 0, 60) * 0.35


# ----------------------------------------------------------------- ney
S = {'slur': True}


def ney_phrase(notes, breath=0.25, bright=0.5, vib=0.22, vib_rate=5.3, glide=0.035,
               scream=0.0, tail=0.35):
    """One breath of ney: continuous phase, portamento between notes,
    delayed vibrato, tuned breath noise, chiff on tongued attacks.
    notes: (t, dur, midi, vel, opts) with t relative to the phrase."""
    notes = sorted(notes, key=lambda z: z[0])
    t_end = max(z[0] + z[1] for z in notes) + tail
    n = int(t_end * SR)
    t = tt(n)
    pitch = np.full(n, float(notes[0][2]))
    amp = np.zeros(n)
    vibe = np.zeros(n)
    offs = np.zeros(n)
    chiffs = []
    for (t0, d, m, v, o) in notes:
        i0 = int(t0 * SR)
        if i0 >= n:
            continue
        slur = o.get('slur', False)
        pitch[i0:] = m
        att = o.get('att', 0.016 if slur else 0.04)
        rel = o.get('rel', 0.075)
        L = min(n - i0, int((d + rel) * SR))
        if L <= 0:
            continue
        ts = np.arange(L) / SR
        e = np.minimum(1.0, ts / att)
        if d > 0.4:
            e = e * (1.0 + 0.12 * np.clip((ts - 0.1) / d, 0, 1))
        e = e * np.clip((d + rel - ts) / rel, 0.0, 1.0)
        amp[i0:i0 + L] = np.maximum(amp[i0:i0 + L], e * v)
        if d > 0.2:
            vibe[i0:i0 + L] = np.maximum(vibe[i0:i0 + L], np.clip((ts - 0.09) / 0.28, 0.0, 1.0))
        if 'scoop' in o:
            offs[i0:i0 + L] += o['scoop'] * np.exp(-ts / o.get('scoop_tau', 0.06))
        if 'trill' in o:
            Ld = min(L, int(d * SR))
            offs[i0:i0 + Ld] += o['trill'] * (np.floor(ts[:Ld] * 2 * o.get('trill_rate', 11.0)) % 2)
        if not slur:
            chiffs.append((i0, v))
    p0 = pitch[0]
    ps = onepole(pitch - p0, glide) + p0
    vr = vib_rate * (1 + 0.05 * np.sin(TWO_PI * 0.31 * t))
    vph = TWO_PI * np.cumsum(vr) / SR + RNG.uniform(0, TWO_PI)
    pm = ps + onepole(offs, 0.012) + vib * vibe * np.sin(vph)
    ph = TWO_PI * np.cumsum(mtof(pm)) / SR
    a = onepole(amp, 0.004)
    hb = bright * (0.5 + 0.5 * a)
    tone = np.sin(ph) + hb * (0.32 * np.sin(2 * ph) + 0.17 * np.sin(3 * ph)
                              + 0.08 * np.sin(4 * ph) + 0.04 * np.sin(5 * ph))
    if scream > 0:
        tone = tone + scream * a * (0.3 * np.sin(3 * ph + 0.5) + 0.2 * np.sin(4 * ph) + 0.14 * np.sin(5 * ph)
                                    + 0.09 * np.sin(6 * ph) + 0.05 * np.sin(7 * ph))
        tone = np.tanh((1 + scream) * tone) / np.tanh(1 + scream)
    w = RNG.standard_normal(n)
    br = bp(w, 900, 6500) * (0.55 + 0.45 * np.sin(ph)) + 0.4 * hp(w, 5000)
    y = a * (0.85 * tone + breath * 1.6 * br)
    for i0, v in chiffs:
        L = min(n - i0, int(0.05 * SR))
        ts = np.arange(L) / SR
        y[i0:i0 + L] += bp(RNG.standard_normal(L), 1200, 5000) * np.exp(-ts / 0.015) * 0.35 * v
    return fade(y, 0, 20)


# --------------------------------------------------------- pads / drone
def pad_sig(notes, dur, amp, bright=((0, 0.3), (1, 0.3)), bend=None, vib=0.08, trem=0.0,
            detune=(-9, 0, 8), lo=500, hi=4500):
    n = int(dur * SR)
    t = tt(n)
    A = keys(t, amp)
    Bv = keys(t, bright)
    bd = keys(t, bend) if bend else 0.0
    out = np.zeros((2, n))
    for i, m in enumerate(notes):
        mm = nm(m) + bd + vib * np.sin(TWO_PI * (5.0 + 0.37 * i) * t + i)
        f = mtof(mm)
        for j, c in enumerate(detune):
            out[(i + j) % 2] += saw(f * 2 ** (c / 1200.0), RNG.uniform())
    y = lp(out, lo) * (1 - Bv) + lp(out, hi) * Bv
    if trem:
        y *= 1 - 0.4 * (0.5 + 0.5 * np.sin(TWO_PI * trem * t))
    return y * A / math.sqrt(len(notes) * len(detune))


# ------------------------------------------------------------ misc voices
def woodblock(pitch=1.0, vel=0.8):
    n = int(0.16 * SR)
    t = tt(n)
    x = np.zeros(n)
    for f, a, d in ((1080, 1.0, 0.032), (2580, 0.42, 0.018), (4100, 0.15, 0.008)):
        x += a * np.sin(TWO_PI * f * pitch * t) * np.exp(-t / d)
    k = int(0.002 * SR)
    x[:k] += hp(RNG.standard_normal(k), 3000) * 0.3 * np.linspace(1, 0, k)
    return fade(x, 0.3, 10) * vel


def slide_whistle(f0, f1, dur, shape='io', wob=0.012, breath=0.06):
    n = int((dur + 0.06) * SR)
    t = tt(n)
    u = np.clip(t / dur, 0, 1)
    w = {'io': u * u * (3 - 2 * u), 'in': u ** 2, 'out': 1 - (1 - u) ** 2}.get(shape, u)
    f = f0 * (f1 / f0) ** w * (1 + wob * np.sin(TWO_PI * 6.5 * t))
    ph = TWO_PI * np.cumsum(f) / SR
    x = np.sin(ph) + 0.10 * np.sin(2 * ph) + 0.035 * np.sin(3 * ph)
    x += breath * hp(RNG.standard_normal(n), 2500) * (0.6 + 0.4 * np.sin(ph))
    env = np.minimum(1, t / 0.02) * np.clip((dur + 0.05 - t) / 0.05, 0, 1)
    return x * env


def fall_whistle(f0, f1, dur):
    """bomb-drop whistle: pure tone, slow then faster fall, crescendo"""
    n = int((dur + 0.03) * SR)
    t = tt(n)
    u = np.clip(t / dur, 0, 1)
    f = f0 * (f1 / f0) ** (u ** 1.6) * (1 + 0.006 * np.sin(TWO_PI * 5.5 * t))
    ph = TWO_PI * np.cumsum(f) / SR
    x = np.sin(ph) + 0.05 * np.sin(2 * ph)
    env = np.minimum(1, t / 0.08) * (0.55 + 0.45 * u) * np.clip((dur + 0.02 - t) / 0.03, 0, 1)
    return x * env


def boom_sig(f0=58, f1=31, dec=0.9):
    n = int(min(4.0, dec * 4) * SR)
    t = tt(n)
    f = f1 + (f0 - f1) * np.exp(-t / 0.18)
    ph = TWO_PI * np.cumsum(f) / SR
    x = np.sin(ph) * np.exp(-t / dec)
    x += lp(RNG.standard_normal(n), 180) * np.exp(-t / 0.06) * 3.0
    x = np.tanh(1.3 * x) / np.tanh(1.3)
    return fade(x, 2, 80)


def boop_sig():
    n = int(0.25 * SR)
    t = tt(n)
    f = 470 + 260 * (1 - np.exp(-t / 0.025))
    ph = TWO_PI * np.cumsum(f) / SR
    return fade(np.sin(ph) * np.exp(-t / 0.07), 3, 20)


def pfft_sig(p=1.0):
    """deflating 'pfft': a breathy lip-puff with a falling band"""
    n = int(0.32 * SR)
    t = tt(n)
    x = band_noise(n, lambda s: 2600 * p * np.exp(-s / 0.12) + 500 * p, 0.9)
    lip = np.sin(TWO_PI * np.cumsum(170 * p * (1 + 0.6 * np.exp(-t / 0.03))) / SR) \
        * np.exp(-t / 0.03) * 0.25
    env = np.minimum(1, t / 0.006) * np.exp(-t / 0.09)
    return fade((x * 2.2 + lip) * env, 0, 20)


def riser_sig(dur, f0=350, f1=7000):
    n = int(dur * SR)
    fc = lambda s: f0 * (f1 / f0) ** np.clip(s / dur, 0, 1) ** 1.3
    env = (tt(n) / dur) ** 2
    return np.vstack([band_noise(n, fc, 0.7), band_noise(n, fc, 0.7)]) * env


def fall_whoosh_sig(dur):
    n = int(dur * SR)
    u = tt(n) / dur
    fc = lambda s: 3200 * (250 / 3200) ** np.clip(s / dur, 0, 1)
    env = np.sin(np.pi * np.clip(u, 0, 1)) ** 0.8
    return np.vstack([band_noise(n, fc, 0.8), band_noise(n, fc, 0.8)]) * env


def bassoon(sylls, formants=(460, 1150), growl=0.0, nasal=0.0, drive=1.6):
    """reedy low voice speaking 'syllables' (t, dur, m0, m1, vel) with pitch
    inflections -- one of the two arguing heads"""
    t_end = max(s + d for s, d, *_ in sylls) + 0.15
    n = int(t_end * SR)
    t = tt(n)
    pitch = np.full(n, float(sylls[0][2]))
    amp = np.zeros(n)
    for s, d, m0, m1, v in sorted(sylls):
        i0 = int(s * SR)
        i1 = min(n, int((s + d) * SR))
        L = max(1, i1 - i0)
        u = np.linspace(0, 1, L)
        pitch[i0:i0 + L] = m0 + (m1 - m0) * u ** 0.8
        pitch[i0 + L:] = m1
        j1 = min(n, i0 + L + int(0.045 * SR))
        e = np.ones(j1 - i0)
        k = min(len(e), int(0.025 * SR))
        e[:k] = np.linspace(0, 1, k)
        e[:L] *= 1 + 0.3 * np.exp(-u * 6)
        if j1 > i0 + L:
            e[L:] *= np.linspace(1, 0, j1 - i0 - L)
        amp[i0:j1] = np.maximum(amp[i0:j1], e * v)
    pitch = onepole(pitch - pitch[0], 0.012) + pitch[0] + 0.12 * np.sin(TWO_PI * 5.5 * t)
    src = saw(mtof(pitch), RNG.uniform())
    y = reson(src, formants[0], 3.0) + 0.55 * reson(src, formants[1], 4.5) + 0.35 * lp(src, 700)
    if nasal:
        y = y + nasal * reson(src, 2300, 6)
    if growl:
        y = y * (1 + growl * np.sin(TWO_PI * 33 * t))
    a = onepole(amp, 0.003)
    return fade(np.tanh(drive * y * a) / np.tanh(drive), 0, 15)


def shepard_step(pc, dur, vel=0.8, center=520.0, sigma=1.15, octaves=9):
    """one Shepard tone: octave-spaced partials of pitch class `pc` (semitones
    above D) under a fixed bell-shaped (log-frequency) spectral envelope, with
    a soft footstep 'tock' on the attack.  Stepping pc upward forever sounds
    like a scale that never stops climbing."""
    n = int((dur + 0.12) * SR)
    t = tt(n)
    base = float(mtof(26 + pc))            # D1-based layer stack
    x = np.zeros(n)
    lc = math.log2(center)
    for k in range(octaves):
        f = base * 2 ** k
        if f > 16000:
            break
        w = math.exp(-0.5 * ((math.log2(f) - lc) / sigma) ** 2)
        if w < 0.004:
            continue
        x += w * (np.sin(TWO_PI * f * t + k) + 0.18 * np.sin(TWO_PI * 2 * f * t))
    env = np.minimum(1, t / 0.008) * (0.55 + 0.45 * np.exp(-t / 0.07)) \
        * np.clip((dur + 0.1 - t) / 0.1, 0, 1)
    x = x * env
    tock = np.sin(TWO_PI * 210 * t) * np.exp(-t / 0.018) + 0.4 * bp(RNG.standard_normal(n), 600, 2500) * np.exp(-t / 0.006)
    return fade(x * 0.5 + tock * 0.35, 0.5, 15) * vel


def shepard_gliss(rise, tail=0.35, semis=12.0, center=650.0, sigma=1.0, octaves=10, base_m=26):
    """Shepard-Risset glissando: octave-spaced partials all gliding up `semis`
    semitones over `rise` seconds under a fixed log-frequency bell, so it climbs
    and climbs yet lands where it began (Escher, in sound).  Stereo, crescendo
    into the top, then a short ring-out at the arrival."""
    n = int((rise + tail) * SR)
    t = tt(n)
    sh = semis * np.clip(t / rise, 0, 1) ** 1.15
    env = np.where(t < rise, 0.25 + 0.75 * np.clip(t / rise, 0, 1) ** 1.2, np.exp(-(t - rise) / (0.3 * tail)))
    lc = math.log2(center)
    out = np.zeros((2, n))
    for k in range(octaves):
        m = base_m + 12 * k + sh
        f = mtof(m)
        if f[0] > 16000:
            break
        w = np.exp(-0.5 * ((np.log2(f) - lc) / sigma) ** 2)
        if w.max() < 0.004:
            continue
        for c, d in ((0, -5.0), (1, 5.0)):
            ph = TWO_PI * np.cumsum(f * 2 ** (d / 1200.0)) / SR
            out[c] += w * np.sin(ph + k + c)
    return fade(out * env, 5, 20)


# --------------------------------------------------- papery click texture
def _click_kernels(rng):
    ks = []
    for i in range(8):
        n = int(0.008 * SR)
        t = tt(n)
        x = bp(rng.standard_normal(n), 900 + 300 * i, 4500 + 800 * i) * np.exp(-t / (0.0016 - 0.00012 * i))
        x += np.sin(TWO_PI * rng.uniform(250, 500) * t) * np.exp(-t / 0.003) * 0.25
        ks.append(peak_norm(fade(x, 0.05, 1)))
    return ks


def riffle_sig(dur, rate_fn, amp_fn, bright_fn, spread=0.7, flutter=0.25):
    """Poisson cloud of tiny paper clicks (a deck being riffled).  rate/amp/
    bright are functions of u in [0, 1]."""
    n = int(dur * SR)
    g = np.linspace(0, 1, 2001)
    cum = np.concatenate([[0], np.cumsum((rate_fn(g[1:]) + rate_fn(g[:-1])) / 2 * np.diff(g) * dur)])
    cnt = int(RNG.poisson(max(cum[-1], 1.0)))
    u = np.interp(RNG.uniform(0, cum[-1], cnt), cum, g)
    amps = amp_fn(u) * RNG.uniform(0.35, 1.0, cnt)
    br = bright_fn(u)
    kid = np.clip((br * 8 + RNG.normal(0, 1.4, cnt)).astype(int), 0, 7)
    pan = RNG.uniform(-spread, spread, cnt)
    idx = np.minimum(n - 1, (u * dur * SR).astype(int))
    out = np.zeros((2, n + 512))
    for k in range(8):
        sel = kid == k
        if not np.any(sel):
            continue
        th = (pan[sel] + 1) * np.pi / 4
        for ch, gg in ((0, np.cos(th)), (1, np.sin(th))):
            imp = np.zeros(n)
            np.add.at(imp, idx[sel], amps[sel] * gg * 1.41)
            out[ch, :n + CLICKK[k].size - 1] += signal.fftconvolve(imp, CLICKK[k])
    out = out[:, :n]
    if flutter:
        envf = amp_fn(tt(n) / dur)
        body = np.vstack([bp(RNG.standard_normal(n), 700, 3500), bp(RNG.standard_normal(n), 700, 3500)])
        out += body * envf * flutter
    return fade(out, 1, 10)


# ------------------------------------------------------- punch toolkit
def timpani(m=38, vel=1.0, dec=1.3):
    """pitched kettle drum: tuned membrane modes + mallet + air thump"""
    f = float(mtof(m))
    n = int(min(3.0, dec * 2.5) * SR)
    t = tt(n)
    fi = 1 + 0.04 * np.exp(-t / 0.03)
    ph = TWO_PI * np.cumsum(f * fi) / SR
    x = np.zeros(n)
    for r, a, d in ((1.0, 1.0, dec), (1.504, 0.55, dec * 0.6), (1.742, 0.3, dec * 0.45),
                    (2.0, 0.35, dec * 0.5), (2.245, 0.18, dec * 0.3), (2.494, 0.15, dec * 0.3)):
        x += a * np.sin(r * ph + RNG.uniform(0, TWO_PI)) * np.exp(-t / d)
    x += 0.7 * np.sin(0.62 * ph) * np.exp(-t / 0.12)
    x += bp(RNG.standard_normal(n), 200, 3000) * np.exp(-t / 0.012) * 1.4
    x = np.tanh(1.4 * x) / np.tanh(1.4)
    return peak_norm(fade(x, 0.8, 60)) * vel


def _cymbal(rng, dec=1.8):
    """crash cymbal: HP noise wash + metallic resonances, decorrelated L/R"""
    n = int(dec * 2.2 * SR)
    t = tt(n)
    out = np.zeros((2, n))
    for ch in range(2):
        w = rng.standard_normal(n)
        x = hp(w, 3500) * np.exp(-t / dec)
        for f in rng.uniform(2500, 11000, 10):
            x += reson(w, f, 30) * np.exp(-t / (dec * rng.uniform(0.4, 0.9))) * 1.5
        x += bp(w, 400, 3000) * np.exp(-t / 0.05) * 0.8
        out[ch] = x
    return peak_norm(fade(hp(out, 300), 0.5, 200))


def xylo(m, vel=0.8, dur=0.6):
    """xylophone bar (fundamental + tuned twelfth) with resonator tube"""
    f = float(mtof(m))
    n = int(dur * SR)
    t = tt(n)
    x = np.sin(TWO_PI * f * t) * np.exp(-t / 0.22) + 0.3 * np.sin(TWO_PI * f * t + 0.5) * np.exp(-t / 0.35)
    if 3 * f < 18000:
        x += 0.35 * np.sin(TWO_PI * 3.0 * f * t) * np.exp(-t / 0.06)
    if 6.1 * f < 18000:
        x += 0.12 * np.sin(TWO_PI * 6.1 * f * t) * np.exp(-t / 0.02)
    k = int(0.003 * SR)
    x[:k] += lp(RNG.standard_normal(k), 5000) * np.linspace(1, 0, k) * 0.4
    return peak_norm(fade(x, 0.3, 20)) * vel


_IR = {}


def room_ir(t60=0.35, lpf=1200, seed=0):
    """synthetic stereo room impulse (decorrelated decaying noise), unit energy"""
    key = (round(t60, 3), round(lpf), seed)
    if key not in _IR:
        rng = np.random.default_rng(seed + 11)
        n = int(t60 * 1.2 * SR)
        t = tt(n)
        ir = np.vstack([lp(rng.standard_normal(n), lpf), lp(rng.standard_normal(n), lpf)]) * 10 ** (-3 * t / t60)
        ir[:, :int(0.004 * SR)] = 0.0
        _IR[key] = ir / np.sqrt((ir ** 2).sum(axis=1, keepdims=True))
    return _IR[key]


def roomify(x, t60=0.35, lpf=1200, wet=0.5, seed=0):
    """mono -> stereo with a short room boom around it"""
    ir = room_ir(t60, lpf, seed)
    out = np.zeros((2, len(x) + ir.shape[1] - 1))
    out[:, :len(x)] += x
    for ch in range(2):
        out[ch] += signal.fftconvolve(x, ir[ch]) * wet
    return fade(out, 0, 30)


def sub_drop(f0=110, f1=48, dur=0.7, dec=0.35):
    """falling sine sub tail (stays above 45 Hz)"""
    n = int(dur * SR)
    t = tt(n)
    f = f1 + (f0 - f1) * np.exp(-t / (dur * 0.25))
    return fade(np.sin(TWO_PI * np.cumsum(f) / SR) * np.exp(-t / dec) * np.minimum(1, t / 0.004), 0, 60)


def pan_motion(x, pan_curve):
    th = (np.clip(pan_curve, -1, 1) + 1) * np.pi / 4
    return np.vstack([x * np.cos(th), x * np.sin(th)]) * math.sqrt(2)


def mono_to_wide(x, ms=0.011, amt=0.35):
    """mono-compatible width: mid + delayed/filtered side"""
    d = max(1, int(ms * SR))
    side = np.zeros_like(x)
    side[d:] = x[:-d]
    side = hp(side, 300) * amt
    return np.vstack([x + side, x - side])


def rev_swell(dur=0.2):
    """reversed cymbal + rising air: the 'suck' into a big hit (ends at its end)"""
    n = max(16, int(dur * SR))
    c = CYM[0][:, int(0.01 * SR):int(0.01 * SR) + n][:, ::-1].copy()
    u = np.linspace(0, 1, c.shape[1])
    air = band_noise(c.shape[1], lambda s: 500 * 12 ** np.clip(s / dur, 0, 1), 0.7)
    out = c * u ** 1.5 + air * u ** 2.5 * 1.5
    return fade(out, 5, 0)


class AllTo(dict):
    """a bus map that routes every instrument into one local bus"""
    def __init__(self, bus):
        super().__init__()
        self.bus = bus

    def __getitem__(self, k):
        return self.bus


def orch_hit(B, t, size=1.0, chord=None, shift=0, ring=1.6, cym=True, top=True):
    """the cartoon orchestral HIT: low oud strum + timpani + low doum + sub boom +
    contrabass pizz + crash cymbal / riq + glock on top"""
    chord = chord or ['D2', 'A2', 'D3', 'A3', 'D4', 'F#4', 'A4', 'D5']
    strum(B, t, [nm(m) + shift for m in chord], 1.0, 0.006, ring, 0.85)
    B['perc'].add(timpani(38 + shift, 1.0), t, gain=0.85 * size)
    P_dr(B, t, 'L', min(1.3, 1.0 * size), h=0)
    P_boom(B, t, 0.85 * size, 72, 46, 0.5 + 0.3 * size)
    P_pz(B, t, nm('D2') + shift, 1.0, ring, h=0)
    P_pz(B, t, nm('D3') + shift, 0.9, ring, h=0)
    if cym:
        B['riq'].add(CYM[int(RNG.integers(len(CYM)))], t, gain=0.9 * size)
        P_riq(B, t, 'crash', 0.85 * size, h=0)
    if top:
        P_cel(B, t, nm('D7') + shift, 0.45 * size, kind='glock', h=0)


def P_xy(B, t, m, v=0.7, pan=0.3, h=2.0):
    B['cel'].add(xylo(nm(m), hv(v, 0.06)), hum(t, h), pan=pan)


# =========================================================================
#  sample banks (synthesised once per run)
# =========================================================================
def build_banks():
    global DOUM, DOUM_LOW, TEK, KA, JIR, RIQ, CLICKK, CYM
    rng = np.random.default_rng(777)
    DOUM = [_doum(rng) for _ in range(6)]
    DOUM_LOW = [_doum(rng, 0.8, 0.45) for _ in range(3)]
    TEK = [_tek(rng) for _ in range(8)]
    KA = [_tek(rng, soft=True) for _ in range(8)]
    JIR = [_jingle_ir(rng) for _ in range(4)]
    RIQ = {k: [_riq(rng, k) for _ in range(5)] for k in ('tap', 'hit', 'crash')}
    CLICKK = _click_kernels(rng)
    CYM = [_cymbal(rng, d) for d in (1.8, 2.2, 1.6)]


# =========================================================================
#  score helpers
# =========================================================================
def P_oud(B, t, m, v=0.8, length=1.2, bright=0.62, pan=-0.22, h=5.0):
    B['oud'].add(oud_note(nm(m), hv(v), length, bright), hum(t, h), pan=pan)


def P_pz(B, t, m, v=0.8, length=0.6, pan=-0.38, h=5.0, bright=0.33):
    B['pizz'].add(pizz_note(nm(m), hv(v), length, bright), hum(t, h), pan=pan)


def P_cel(B, t, m, v=0.6, pan=0.3, kind='cel', h=3.0):
    B['cel'].add(bell(nm(m), hv(v, 0.06), kind), hum(t, h), pan=pan)


def cel_echo(B, t, m, v, pan):
    """celesta note with a ping-pong echo"""
    P_cel(B, t, m, v, pan, h=2)
    B['cel'].add(bell(nm(m), v * 0.45), t + 0.1875, pan=-pan * 0.9)
    B['cel'].add(bell(nm(m), v * 0.2), t + 0.375, pan=pan * 0.8)


def P_dr(B, t, k, v=0.8, pan=None, h=4.0):
    bank = {'D': DOUM, 'L': DOUM_LOW, 'T': TEK, 'K': KA}[k]
    x = bank[int(RNG.integers(len(bank)))]
    if pan is None:
        pan = {'D': 0.0, 'L': 0.0, 'T': 0.1, 'K': -0.06}[k]
    B['perc'].add(x, hum(t, h), gain=hv(v, 0.07), pan=pan)


def P_riq(B, t, kind='tap', v=0.6, pan=0.4, h=4.0):
    bank = RIQ[kind]
    B['riq'].add(bank[int(RNG.integers(len(bank)))], hum(t, h), gain=hv(v), pan=pan)


def P_shake(B, t, dur, v0, v1, rate=150.0, pan=0.4):
    B['riq'].add(riq_shake(dur, v0, v1, rate), t, pan=pan)


def P_wb(B, t, pitch=1.0, v=0.8, pan=0.0):
    B['fx'].add(woodblock(pitch, hv(v)), hum(t, 2), pan=pan)


def P_boom(B, t, v=1.0, f0=58, f1=31, dec=0.9):
    # keep the sub above ~38 Hz: felt, not wasted headroom
    B['low'].add(boom_sig(max(f0, 64), max(f1, 46), dec), t, gain=v)


def strum(B, t, notes, vel=0.9, spread=0.014, length=2.0, bright=0.7, pan=-0.22, up=False):
    seqn = list(notes)[::-1] if up else list(notes)
    tk = hum(t, 2)
    L = len(seqn)
    for k, m in enumerate(seqn):
        v = hv(vel * (0.82 + 0.18 * k / max(1, L - 1)), 0.05)
        B['oud'].add(oud_note(nm(m), v, length, bright), tk, pan=pan + 0.3 * (k / L - 0.5))
        tk += spread * RNG.uniform(0.75, 1.25)


def roll(B, t0, t1, v0, v1, g0=0.125, g1=0.0625):
    """tek/ka roll, accelerating from gap g0 to g1, crescendo v0 -> v1"""
    t, k = t0, 0
    while t < t1 - 1e-6:
        u = (t - t0) / (t1 - t0)
        P_dr(B, t, 'T' if k % 2 == 0 else 'K', v0 + (v1 - v0) * u ** 1.3, h=2)
        t += g0 * (g1 / g0) ** u
        k += 1


def ney(B, notes, t0=0.0, unit=BEAT, pan=0.18, gain=1.0, **kw):
    """place a ney phrase. notes: (start, dur, note, vel[, opts]) in `unit`s from t0"""
    ev = []
    for z in notes:
        s, d, m = z[0], z[1], nm(z[2])
        v = z[3] if len(z) > 3 else 0.8
        o = z[4] if len(z) > 4 else {}
        ev.append((hum(t0 + s * unit, 4), d * unit, m, hv(v, 0.05), o))
    start = min(e[0] for e in ev) - 0.01
    sig = ney_phrase([(e[0] - start,) + e[1:] for e in ev], **kw)
    B['ney'].add(sig, start, gain=gain, pan=pan)


# =========================================================================
#  THE SCORE
# =========================================================================
THEME1 = [(0.0, .5, 'D5', .8), (.5, .25, 'C5', .7, S), (.75, .25, 'Bb4', .7, S), (1.0, 1.0, 'A4', .8, S),
          (2.0, .5, 'Bb4', .75), (2.5, .25, 'A4', .7, S), (2.75, .25, 'G4', .7, S), (3.0, .5, 'F#4', .75, S),
          (3.5, .5, 'G4', .75, S), (4.0, 1.5, 'A4', .85), (5.5, .25, 'G4', .7, S), (5.75, .25, 'F#4', .7, S),
          (6.0, 1.0, 'Eb4', .8, {'slur': True, 'scoop': -1.0}), (7.0, .75, 'D4', .7, S)]
THEME2 = [(0.0, .25, 'D4', .7), (.25, .25, 'F#4', .75, S), (.5, .25, 'A4', .8, S), (.75, 1.25, 'D5', .95, S),
          (2.0, .5, 'Eb5', .85), (2.5, .5, 'D5', .8, S), (3.0, .5, 'C5', .8), (3.5, .5, 'Bb4', .8, S),
          (4.0, .25, 'C5', .85), (4.25, .25, 'Bb4', .8, S), (4.5, .25, 'A4', .8, S), (4.75, .25, 'G4', .8, S),
          (5.0, .25, 'F#4', .8, S), (5.25, .25, 'G4', .8, S), (5.5, .25, 'A4', .8, S), (5.75, .25, 'Bb4', .8, S),
          (6.0, 1.25, 'A4', .85, S), (7.5, .25, 'Bb4', .75), (7.75, .25, 'C5', .8, S)]
OST_A = [(0, 'D3', 1.0), (1, 'D3', .5), (3, 'Eb3', .7), (4, 'F#3', .9), (5, 'Eb3', .6), (6, 'D3', .75), (7, 'A2', .6)]
OST_B = [(0, 'D3', 1.0), (1, 'D3', .5), (3, 'Eb3', .7), (4, 'F#3', .9), (5, 'G3', .65), (6, 'A3', .8), (7, 'G3', .6)]

FULL = ['D3', 'A3', 'D4', 'F#4', 'A4', 'D5']


def sec_intro(B):
    """0-4: close on one big card tumbling through a follow-spot (sparse, suspended:
    drone, a lone ney line, dust-mote celesta on the flutters 0.25/0.62/1.0, an oud
    accelerando) -> 1.45 the CATCH (strummed hit, camera pulls out) -> 1.78-2.95 the
    card levitates and spins faster and faster: a rising magical shimmer, the
    puppeteer's pizz plucks -> 2.95 it drops into his hand -> 3.0 flip, 3.2 wink,
    3.4 it multiplies into a fan -> pickup into the groove."""
    ct = cue('catch', 1.45)
    lv, dr = cue('levitate', 1.78), cue('drop', 2.95)
    wk, fan = cue('wink', 3.2), cue('fan', 3.4)
    ney(B, [(0.10, 0.36, 'D5', 0.5, {'scoop': -1.2, 'att': 0.12}), (0.46, 0.10, 'Eb5', 0.55, S),
            (0.56, 0.09, 'D5', 0.55, S), (0.65, 0.09, 'C5', 0.55, S), (0.74, 0.10, 'Bb4', 0.57, S),
            (0.84, 0.42, 'A4', 0.53, S)], unit=1.0, breath=0.32, bright=0.4, vib=0.25)
    # the tumbling card catches the light: a dust mote glints on each flutter
    for t, m, pan in ((0.25, 'A6', 0.35), (0.62, 'Eb7', -0.3), (1.0, 'F#6', 0.15)):
        P_cel(B, t, m, 0.16, pan=pan, h=0)
        B['cel'].add(bell(nm(m), 0.06), t + 0.19, pan=-pan)
    B['pad'].add(pad_sig(['D4', 'A4', 'D5'], ct + 0.05, amp=[(0, 0), (0.6, 0.12), (ct - 0.1, 0.2), (ct + 0.05, 0.0)],
                         bright=[(0, 0.15), (1, 0.45)], trem=5.0, vib=0.05), 0.0)
    arp = ['D3', 'F#3', 'A3', 'D4', 'Eb4', 'F#4', 'A4', 'Bb4', 'C5']
    gaps = [0.065, 0.06, 0.055, 0.05, 0.047, 0.044, 0.042, 0.04]
    t = ct - sum(gaps) - 0.045
    for k, m in enumerate(arp):
        P_oud(B, t, m, 0.45 + 0.4 * k / 8, length=0.6, bright=0.7, pan=-0.3 + 0.06 * k, h=2)
        if k < len(gaps):
            t += gaps[k]
    # 1.45 -- the CATCH
    strum(B, ct, FULL, vel=1.0, spread=0.011, length=2.2, bright=0.78)
    P_dr(B, ct, 'D', 0.95, h=0)
    P_riq(B, ct, 'hit', 0.8, h=0)
    P_pz(B, ct, 'D2', 0.9, h=0)
    P_cel(B, ct + 0.02, 'D6', 0.4, pan=0.4)
    # 1.78-2.95 levitating, spinning ever faster: rising shimmer + puppeteer plucks
    sd = dr - lv
    B['pad'].add(pad_sig(['A5', 'D6', 'F#6', 'A6'], sd + 0.1, amp=[(0, 0), (0.3, 0.12), (sd - 0.1, 0.32), (sd + 0.1, 0.0)],
                         bright=[(0, 0.4), (1, 0.95)], bend=[(0, -2.0), (sd, 0.0)], trem=9.0, vib=0.1), lv)
    figs = ['D6', 'A5', 'F#6', 'D6', 'A6', 'F#6', 'D7', 'A6', 'F#7', 'D7']
    t, k = lv, 0
    while t < dr - 0.1:
        u = (t - lv) / sd
        P_cel(B, t, nm(figs[k % len(figs)]) + 12 * (u > 0.66), 0.12 + 0.2 * u,
              pan=0.6 * math.sin(TWO_PI * k / 5.0), h=1)
        t += 0.12 * (0.045 / 0.12) ** u
        k += 1
    B['fx'].add(riser_sig(sd, 900, 9000), lv, gain=0.1)
    ney(B, [(1.95, .1, 'F#4', .45), (2.05, .1, 'G4', .45, S), (2.15, .1, 'F#4', .45, S),
            (2.25, .4, 'Eb4', .5, S), (2.65, .25, 'D4', .45, S)], unit=1.0, breath=0.35, bright=0.35)
    for t, m in ((2.0, 'D3'), (2.25, 'A3'), (2.5, 'A2'), (2.75, 'Eb3')):
        P_pz(B, t, m, 0.5, 0.2)
    # 2.95 it drops back into his hand
    for k, m in enumerate(['A6', 'F#6', 'D6', 'A5']):
        P_cel(B, dr - 0.1 + 0.025 * k, m, 0.3, pan=0.3 - 0.15 * k, h=0)
    P_pz(B, dr, 'D3', 0.6, 0.2, h=0)
    P_dr(B, dr, 'K', 0.45, h=0)
    # 3.0 flip; 3.2 the wink; 3.4 it multiplies into a fan
    for k, m in enumerate(['A5', 'D6', 'F#6', 'A6']):
        P_cel(B, 3.0 + 0.035 * k, m, 0.5 - 0.06 * k, pan=-0.3 + 0.2 * k, h=1)
    P_riq(B, 3.0, 'tap', 0.3)
    P_cel(B, wk, 'D7', 0.38, pan=0.5, kind='glock', h=0)
    for k, m in enumerate(['D5', 'F#5', 'A5', 'D6', 'F#6']):
        P_pz(B, fan + 0.03 * k, m, 0.4 + 0.05 * k, 0.15, pan=-0.4 + 0.2 * k, h=0)
    # 3.5-4.0 pickup into the groove
    roll(B, 3.5, 3.98, 0.3, 0.75)
    P_shake(B, 3.5, 0.5, 0.1, 0.6)
    P_oud(B, 3.75, 'A3', 0.6, 0.25)
    P_oud(B, 3.875, 'C4', 0.65, 0.25)


SNAKE = [(0.0, .5, 'D5', .9, {'scoop': -1.0}), (.5, .25, 'Eb5', .85, S), (.75, .25, 'D5', .85, S),
         (1.0, .25, 'C5', .85, S), (1.25, .25, 'D5', .85, S), (1.5, .5, 'Eb5', .9, {'slur': True, 'trill': -1}),
         (2.0, .25, 'F#5', .9), (2.25, .25, 'G5', .9, S), (2.5, .25, 'F#5', .9, S), (2.75, .25, 'Eb5', .9, S)]


def sec_flourish(B):
    """4-16: maqsum groove, oud ostinato, ney theme; 8.0 wheel, 10.0 spiral,
    11.95 the helix unwinds, 12.0-13.78 snake-charmer line under the whipping
    ribbon, 13.78 SLAP, 14.0 the card BLIZZARD (one of the biggest hits), cards
    stream home 14.9-15.6, tap 15.75"""
    slap = cue('slap', 13.78)
    blz = cue('blizzard', 14.0)
    for b in range(5):
        t0 = 4.0 + 2.0 * b
        hits = [(0, 'D', 1.0), (1, 'T', .8), (3, 'T', .85), (4, 'D', .9), (6, 'T', .85)]
        if b >= 1:
            hits += [(2, 'K', .35), (5, 'K', .35), (7, 'K', .4)]
        if b >= 2:
            hits += [(1.5, 'K', .28), (3.5, 'K', .3), (6.5, 'K', .3)]
        if b % 2 == 1:
            hits = [h for h in hits if h[0] < 6] + [(6, 'T', .85), (6.5, 'K', .55), (7, 'T', .8), (7.5, 'K', .6)]
        if b == 4:      # the snake bar: darbuka slithers in 16th ghost notes
            hits += [(p + 0.5, 'K', .3) for p in (0, 2, 4)]
        for pos, k, v in hits:
            if t0 + pos * 0.25 < slap - 0.02:
                P_dr(B, t0 + pos * 0.25, k, v * (0.85 + 0.05 * b))
        for pos in range(8):
            t = t0 + pos * .25
            if t >= slap - 0.02:
                continue
            if b < 2:
                if pos in (0, 1, 3, 4, 6):
                    P_riq(B, t, 'hit' if pos in (0, 4) else 'tap', 0.45 if pos in (0, 4) else 0.3)
            else:
                P_riq(B, t, 'hit' if pos in (0, 4) else 'tap', .5 if pos in (0, 4) else .28)
                if b >= 4:
                    P_riq(B, t + .125, 'tap', .18)
        for pos, m, v in (OST_A if b % 2 == 0 else OST_B):
            t = t0 + pos * .25
            if t >= slap - 0.02:
                continue
            P_oud(B, t, m, 0.62 * v, length=0.3 if pos in (1, 5, 7) else 0.45, bright=0.6)
            if b >= 2:
                P_oud(B, t, nm(m) + 12, 0.36 * v, 0.28, 0.65, pan=-0.05)
        if b >= 1:
            P_pz(B, t0, 'D2', 0.7)
            P_pz(B, t0 + 1.0, 'D2' if b % 2 == 0 else 'A2', 0.55)
    # ney: theme, answer, then the snake-charmer line under the ribbon
    ney(B, THEME1, t0=4.0)
    ney(B, THEME2, t0=8.0, bright=0.55)
    snake = SNAKE + [(3.0, max(0.1, (slap - 13.5) / BEAT), 'A5', 1.0, {'scoop': -3.0, 'rel': 0.02})]
    ney(B, snake, t0=12.0, bright=0.7, breath=0.24, vib=0.28)
    for z in SNAKE:
        P_oud(B, 12.0 + z[0] * BEAT, nm(z[2]) - 12, 0.42, z[1] * BEAT * 0.9, 0.7, pan=-0.35, h=3)
        if z[1] >= .5:
            P_cel(B, 12.0 + z[0] * BEAT, nm(z[2]) + 12, 0.3, pan=0.45)
    P_shake(B, 12.1, slap - 12.2, 0.12, 0.45, rate=110)
    # 8.0 cards fan into a wheel
    strum(B, 8.0, FULL, 0.95, 0.012, 1.4, 0.75)
    P_dr(B, 8.0, 'L', 1.0, h=0)
    B['perc'].add(timpani(38, 0.8), 8.0, gain=0.6)
    B['riq'].add(CYM[0], 8.0, gain=0.5, pan=0.3)
    P_riq(B, 8.0, 'crash', 0.75, h=0)
    for k, m in enumerate(['D5', 'F#5', 'A5', 'D6', 'F#6', 'A6']):
        P_cel(B, 8.0 + 0.032 * k, m, 0.55, pan=-0.6 + 0.24 * k, h=1)
    # 10.0 cards spiral round his body
    strum(B, 10.0, ['D4', 'F#4', 'A4', 'D5'], 0.8, 0.02, 0.9, 0.7, up=True)
    P_shake(B, 9.5, 0.55, 0.05, 0.7)
    for k, m in enumerate(['A5', 'Bb5', 'A5', 'G5', 'F#5', 'G5', 'A5', 'C6', 'D6']):
        P_cel(B, 10.0 + 0.1 * k, m, 0.42, pan=0.7 * math.sin(k * 0.9), h=2)
    # 11.95 the helix unwinds into the ribbon
    hx = cue('helix', 11.95)
    strum(B, hx, ['D3', 'A3', 'D4', 'F#4', 'A4'], 0.85, 0.012, 0.8, 0.7, up=True)
    for k, m in enumerate(['D7', 'A6', 'F#6', 'D6', 'A5', 'D6', 'F#6']):
        P_cel(B, hx + 0.035 * k, m, 0.3, pan=0.7 * math.cos(k * 1.1), h=1)
    P_dr(B, 12.0, 'L', 0.8, h=0)
    # 13.8 SLAP -- hands clap the ribbon shut; the band chokes; air is sucked in
    P_dr(B, slap, 'T', 1.0, h=0)
    P_dr(B, slap, 'D', 0.7, h=0)
    P_wb(B, slap, 1.4, 1.0)
    strum(B, slap, ['D4', 'A4', 'D5'], 1.0, 0.003, 0.06, 0.9)
    P_riq(B, slap, 'hit', 0.8, h=0)
    if blz - slap > 0.08:
        B['fx'].add(rev_swell(blz - slap - 0.03), slap + 0.03, gain=0.6)
    # 14.0 THE BLIZZARD -- 52 cards explode: one of the biggest hits in the film
    orch_hit(B, blz, 1.35, chord=['D2', 'A2', 'D3', 'A3', 'D4', 'F#4', 'A4', 'D5', 'F#5'], ring=2.2)
    B['riq'].add(CYM[1], blz, gain=0.85, pan=-0.65)
    B['riq'].add(CYM[2], blz + 0.004, gain=0.85, pan=0.65)
    P_dr(B, blz, 'D', 1.0, h=0)
    ney(B, [(0.0, 0.5, 'D6', 1.0, {'scoop': -5.0, 'scoop_tau': 0.05}), (0.5, 0.4, 'A5', 0.7, S)],
        t0=blz, unit=1.0, scream=0.6, bright=0.95, gain=0.9)
    for k in range(18):           # the deck sprays across the stereo field
        P_cel(B, blz + 0.35 * (k / 18) ** 1.5, hj(int(RNG.integers(7, 22))), 0.5 - 0.015 * k,
              pan=float(RNG.uniform(-0.9, 0.9)), kind='glock' if k % 3 == 0 else 'cel', h=0)
    home = cue('stream', 14.9)
    t = blz + 0.35
    while t < home:               # cards tumbling past the lens
        P_cel(B, t, hj(int(RNG.integers(9, 21))), 0.22, pan=float(RNG.uniform(-.8, .8)), h=2)
        t += float(RNG.uniform(0.05, 0.11))
    P_shake(B, blz + 0.1, 1.3, 0.6, 0.15, rate=160)
    B['pad'].add(pad_sig(['D4', 'A4', 'D5', 'F#5'], 1.4, amp=[(0, 0), (0.1, 0.35), (1.0, 0.25), (1.4, 0)],
                         bright=[(0, 0.8), (1.4, 0.4)], trem=7.0), blz + 0.15)
    # ~15.0-15.6 they rain back into the deck in his hand
    casc = ['D7', 'C7', 'Bb6', 'A6', 'G6', 'F#6', 'Eb6', 'D6', 'C6', 'Bb5', 'A5', 'G5']
    step = max(0.03, (15.6 - home) / len(casc))
    for k, m in enumerate(casc):  # they stream home into the deck
        t = home + step * k
        P_cel(B, t, m, 0.48 - 0.012 * k, pan=0.6 - 0.1 * k, h=1)
        P_oud(B, t, nm(m) - 24, 0.5 + 0.02 * k, 0.25, 0.7, pan=-0.3, h=1)
    for t, k, v in ((home, 'K', .35), (15.2, 'K', .4), (15.4, 'T', .5), (15.5, 'K', .45)):
        P_dr(B, t, k, v)
    P_cel(B, 15.6, 'F#5', 0.45)
    P_oud(B, 15.6, 'F#3', 0.6, 0.15)
    P_shake(B, 15.3, 0.45, 0.05, 0.4)
    # 15.75 the tap
    P_wb(B, 15.75, 1.25, 0.9)
    P_pz(B, 15.75, 'D4', 0.9, 0.3, h=0)
    P_dr(B, 15.75, 'T', 0.9, h=0)
    P_oud(B, 15.75, 'D3', 0.85, 0.25, h=0)
    P_cel(B, 15.75, 'D5', 0.5, h=0)


def sec_rebel(B):
    """16-24: stop-time; pizz/woodblock on the card's every move.  20.0 wind-up ->
    20.32 SLAM, the band stops dead -> 20.8 one suspicious note -> 20.95 TING (ta-da)
    -> 21.05 eye-pop double take -> 21.25 the grab on nothing, band back in ->
    21.8 down the nose, 22.4 'whee' off the tip -> 23-24 held tension"""
    for t, m, wp, pan in ((16.3, 'A4', 1.0, -0.2), (17.4, 'C5', 1.12, 0.1), (18.5, 'Eb5', 1.26, 0.25)):
        P_pz(B, t, m, 0.85, 0.35, h=0)
        P_wb(B, t, wp, 0.8, pan=pan)
    B['fx'].add(slide_whistle(650, 1650, 0.55, 'out'), 18.52, gain=0.26, pan=0.25)
    # 19.2 eyes open -- two tiny blinks
    P_cel(B, 19.2, 'A6', 0.32, pan=0.15, h=0)
    P_cel(B, 19.34, 'A6', 0.26, pan=0.2, h=0)
    # 20.0-20.22 the hand winds up high, the Ace panics: a quick tension rise
    sl = cue('slam', 20.32)
    ting, eye, gb = cue('ting', 20.95), cue('eyepop', 21.05), cue('grab', 21.25)
    wu = sl - 0.32
    for k in range(8):                       # oud tremolo ratchets up chromatically
        P_oud(B, wu + 0.028 * k, nm('A3') + k, 0.3 + 0.06 * k, 0.1, 0.75, pan=-0.2, h=1)
    roll(B, wu, sl - 0.11, 0.12, 0.55, 0.045, 0.022)
    ney(B, [(wu + 0.02, 0.19, 'Eb6', 0.6, {'trill': -1, 'scoop': -2.0, 'scoop_tau': 0.04})],
        unit=1.0, bright=0.6, breath=0.35, vib=0.1)
    B['pad'].add(pad_sig(['D4', 'Eb4', 'A4'], 0.3, amp=[(0, 0), (0.2, 0.4), (0.28, 0.45), (0.3, 0.0)],
                         bright=[(0, 0.3), (1, 0.9)], trem=14.0), wu)
    for k, m in enumerate(['D5', 'A4', 'F#4', 'Eb4', 'D4']):   # ...and comes down
        P_pz(B, sl - 0.1 + 0.018 * k, m, 0.55 + 0.05 * k, 0.1, pan=0.2 - 0.1 * k, h=0)
    # 20.32 SLAM on the deck -- then the band stops dead (see choke_curve)
    strum(B, sl, ['D2', 'A2', 'D3', 'Eb3', 'A3', 'D4'], 1.0, 0.004, 0.22, 0.9)
    P_dr(B, sl, 'L', 1.2, h=0)
    P_dr(B, sl, 'T', 1.0, h=0)
    P_dr(B, sl, 'D', 0.9, h=0)
    B['perc'].add(timpani(38, 1.0, 0.35), sl, gain=0.8)
    P_boom(B, sl, 0.9, 80, 48, 0.3)
    P_pz(B, sl, 'D2', 1.0, 0.2, h=0)
    P_pz(B, sl, 'Eb3', 0.9, 0.2, h=0)
    P_riq(B, sl, 'crash', 0.9, h=0)
    P_wb(B, sl, 0.8, 1.0)
    # 20.33-20.95 smug held beat; he peeks under his hand: one suspicious note
    B['fx'].add(pizz_note(nm('Eb3'), 0.3, 0.3, 0.25), 20.8, gain=0.9, pan=-0.1)
    # 20.95 TING -- the Ace was edge-on on the back of his hand: ta-da!
    P_cel(B, ting, 'A6', 0.55, pan=0.3, kind='glock', h=0)
    for k, m in enumerate(['D6', 'F#6', 'A6', 'D7']):
        P_cel(B, ting + 0.022 * k, m, 0.42 + 0.04 * k, pan=-0.2 + 0.15 * k, h=0)
    P_riq(B, ting, 'tap', 0.35, h=0)
    # 21.05 his eye-pop double take
    P_xy(B, eye, 'D5', 0.6, pan=-0.2, h=0)
    P_xy(B, eye + 0.07, 'A5', 0.65, pan=0.1, h=0)
    # 21.25 his fist closes on nothing; the Ace somersaults onto his forehead. Band back in.
    strum(B, gb, ['D3', 'A3', 'D4', 'F#4', 'A4'], 0.9, 0.006, 0.35, 0.8)
    P_dr(B, gb, 'D', 0.9, h=0)
    P_dr(B, gb, 'T', 0.7, h=0)
    P_riq(B, gb, 'hit', 0.6, h=0)
    P_pz(B, gb, 'D2', 0.85, 0.3, h=0)
    for k, m in enumerate(['D6', 'F#6', 'A6', 'D7', 'A6', 'F#6']):
        P_cel(B, gb + 0.04 + 0.045 * k, m, 0.3, pan=-0.3 + 0.12 * k, h=1)
    nose, nj = cue('nose', 21.8), cue('nosejump', 22.4)
    riffn = ['D4', 'F#4', 'A4', 'F#4', 'Eb4', 'D4']
    t, k = gb + 0.25, 0
    while t < 22.95:
        P_oud(B, t, riffn[k % 6], 0.34, 0.2, 0.6, pan=-0.25, h=3)
        if k % 2 == 0:
            P_dr(B, t, 'D' if k % 4 == 0 else 'T', 0.45, h=3)
            P_pz(B, t, 'D2' if k % 4 == 0 else 'A2', 0.45, 0.25)
        else:
            P_dr(B, t, 'K', 0.25, h=3)
        t += 0.25
        k += 1
    # 21.8 slides down his nose; 22.4 launches off the tip: 'whee'
    B['fx'].add(slide_whistle(1900, 430, max(0.2, nj - nose - 0.05), 'io'), nose, gain=0.26, pan=0.1)
    P_pz(B, nj - 0.05, 'D3', 0.6, 0.3)
    B['fx'].add(slide_whistle(520, 2150, 0.38, 'in'), nj, gain=0.26, pan=0.2)
    for k, m in enumerate(['D5', 'F#5', 'A5', 'D6', 'F#6', 'A6']):
        P_cel(B, nj + 0.05 + 0.045 * k, m, 0.3 + 0.03 * k, pan=-0.2 + 0.1 * k, h=1)
    # 23-24 held tension: minor-second tremolo, ka shiver, heartbeat
    B['pad'].add(pad_sig(['D4', 'Eb4', 'D5'], 1.0, amp=[(0, 0), (0.15, 0.3), (0.97, 0.75), (1.0, 0)],
                         bright=[(0, 0.2), (1, 0.6)], trem=11.0), 23.0)
    t = 23.0
    while t < 23.97:
        P_dr(B, t, 'K', 0.08 + 0.25 * (t - 23.0), h=2)
        t += 0.0625
    P_pz(B, 23.0, 'D2', 0.5)
    P_pz(B, 23.5, 'D2', 0.6)


def sec_world(B):
    """24-28: tick, the world unrolls (gliss + shimmer), BIG landing at 26, chase launch at 27"""
    P_wb(B, 24.3, 1.7, 0.75)
    P_cel(B, 24.3, 'D7', 0.45, kind='glock', h=0)
    degs = list(range(-14, 15))                       # D2 .. D6 harp/oud glissando
    for k, d in enumerate(degs):
        u = k / (len(degs) - 1)
        t = 24.35 + 1.58 * (1 - (1 - u) ** 1.5)
        P_oud(B, t, hj(d), 0.35 + 0.45 * u, length=1.5, bright=0.8, pan=-0.6 + 1.2 * u, h=2)
    t, k = 24.45, 0
    while t < 25.95:
        u = (t - 24.45) / 1.5
        P_cel(B, t, hj(7 + int(u * 13) + (2 if k % 2 else 0)), 0.18 + 0.3 * u, pan=0.5 if k % 2 else -0.1, h=2)
        t += 0.07
        k += 1
    P_shake(B, 24.4, 1.6, 0.05, 0.9, rate=180)
    B['fx'].add(riser_sig(1.7), 24.3, gain=0.35)
    # 26.0 BIG low hit -- he lands
    orch_hit(B, 26.0, 1.25, chord=['D2', 'A2', 'D3', 'A3', 'D4', 'F#4', 'A4'], ring=2.0)
    P_dr(B, 26.005, 'D', 0.8, h=0)
    roll(B, 26.5, 26.98, 0.25, 0.8)
    P_oud(B, 26.75, 'A3', .7, .2)
    P_oud(B, 26.875, 'C4', .75, .2)


RIFF_UP = [0, None, None, 1, None, None, 2, None]     # 3+3+2, None = pedal
RIFF_DN = [3, None, None, 2, None, None, 1, None]
MALFUF = [('D', 1.0), ('K', .4), ('K', .35), ('T', .85), ('K', .42), ('K', .35), ('T', .8), ('K', .45)]
MFILL = [('T', .7), ('K', .5), ('T', .8), ('T', .9)]


def riff(B, t0, t1, shift, vel=0.8, double=False):
    """pedal-tone oud riff in 16ths, transposed by Hijaz scale degrees"""
    t, k = t0, 0
    while t < t1 - 1e-6:
        d = (RIFF_UP if (k // 8) % 2 == 0 else RIFF_DN)[k % 8]
        if d is None:
            P_oud(B, t, hj(shift - 7), 0.42 * vel / 0.8, 0.12, 0.66, pan=-0.25, h=3)
        else:
            P_oud(B, t, hj(d + shift), vel, 0.2, 0.7, pan=-0.25, h=3)
            if double:
                P_oud(B, t, hj(d + shift) + 12, 0.45, 0.16, 0.75, pan=-0.05, h=3)
        t += 0.125
        k += 1


def malfuf(B, t0, t1, beatdoum=False, fill_every=4):
    """driving 16th-note malfuf (3+3+2) with riq, fills every few cycles"""
    t, k = t0, 0
    while t < t1 - 1e-6:
        pos, cyc = k % 8, k // 8
        kind, v = MFILL[pos - 4] if (cyc % fill_every == fill_every - 1 and pos >= 4) else MALFUF[pos]
        P_dr(B, t, kind, v)
        if beatdoum and pos == 4:
            P_dr(B, t, 'D', 0.6)
        P_riq(B, t, 'hit' if kind == 'D' else 'tap', .42 if kind in 'DT' else .2, pan=0.42)
        t += 0.125
        k += 1


def sec_chase(B):
    """27-36: the roller-coaster up a staircase of giant cards that builds itself.
    27-28 lift hill (chain clacks, revving) | 28.0 LAUNCH, steps flip in at 6/s |
    29-32.75 climb: rising bass ladder + riff sequence; each card throw (~thwack-0.35),
    the Ace's hop (thwack-0.1) and THWACK stab (30.0 / 30.8 / 31.6) | 32.75 into the
    loop-the-loop: weightless shimmer, hat tumbles 33.75 | build from 34.0, SLAM at
    the loop exit (34.35), hat lands 34.5, down the far side | leaps 35.15 / 35.55,
    splash into the card pool 35.72 | cut to the tunnel 36.0.
    All off-grid accents lock to the matching events when they are present."""
    th = [cue('thwack1', 30.0), cue('thwack2', 30.8), cue('thwack3', 31.6)]
    ls = cue('loop', 32.75)
    le = cue('loop_end', ls + 1.6)
    hat = cue('hat', 33.75)
    hat_land = cue('hatland', 34.5)
    lp1, lp2, spl = cue('leap1', 35.15), cue('leap2', 35.55), cue('splash', 35.72)
    # --- 27-28 the lift hill: chain clacks and a revving pedal
    for k in range(8):
        t = 27.0 + 0.125 * k
        P_oud(B, t, 'D3', 0.3 + 0.06 * k, 0.1, 0.6, h=2)
        if k % 2 == 0:
            P_wb(B, t, 0.9 + 0.09 * k, 0.4 + 0.05 * k, pan=-0.3 if k % 4 else 0.3)
        P_dr(B, t, 'D' if k % 4 == 0 else ('T' if k % 2 == 0 else 'K'), 0.35 + 0.07 * k)
    P_pz(B, 27.0, 'D2', 0.7)
    P_pz(B, 27.5, 'D2', 0.75)
    P_shake(B, 27.0, 1.0, 0.05, 0.7)
    B['fx'].add(riser_sig(0.9, 300, 6000), 27.1, gain=0.3)
    # --- 28.0 LAUNCH
    orch_hit(B, 28.0, 1.1)
    for k in range(6):                       # steps flipping into place (6/s)
        t = 28.0 + k / 6.0
        P_xy(B, t, hj(7 + k), 0.6 + 0.05 * k, pan=-0.5 + 0.2 * k, h=1)
        P_pz(B, t, hj(k), 0.45 + 0.05 * k, 0.15, pan=0.3, h=1)
    g_end = ls - 0.01
    malfuf(B, 28.0, 30.0)
    malfuf(B, 30.0, g_end, beatdoum=True)
    riff(B, 28.0, 30.0, 0)
    riff(B, 30.0, 31.0, 1, double=True)
    riff(B, 31.0, 32.0, 2, double=True)
    riff(B, 32.0, g_end, 3, double=True)
    for k in range(8):                       # bass ladder: climbs D2 -> D3, one rung a beat
        if 29.0 + 0.5 * k < g_end:
            P_pz(B, 29.0 + 0.5 * k, hj(k - 14), 0.9, 0.4, pan=-0.1)
    # throw -> hop -> THWACK (chords climb D -> Eb -> D/F#)
    chords = [['D3', 'A3', 'D4', 'F#4', 'A4'], ['Eb3', 'G3', 'Bb3', 'Eb4', 'G4'], ['F#3', 'A3', 'D4', 'F#4', 'A4', 'D5']]
    for i, ts in enumerate(th):
        P_riq(B, ts - 0.35, 'hit', 0.5, h=0)                       # the throw
        P_pz(B, ts - 0.35, hj(4 + i), 0.5, 0.12, pan=-0.4, h=0)
        P_xy(B, ts - 0.10, hj(9 + 2 * i), 0.55, pan=0.4, h=0)       # the Ace hops
        P_xy(B, ts - 0.05, hj(11 + 2 * i), 0.62, pan=0.5, h=0)
        strum(B, ts, chords[i], 1.0, 0.005, 0.22, 0.88)            # THWACK
        P_dr(B, ts, 'L', 0.95, h=0)
        P_dr(B, ts, 'T', 0.8, h=0)
        P_riq(B, ts, 'crash', 0.6, h=0)
        P_boom(B, ts, 0.45, 80, 50, 0.25)
        P_cel(B, ts, hj(14 + 2 * i), 0.4, kind='glock', h=0)
    # the loop builds itself fast: a riser into the swoop
    B['fx'].add(riser_sig(max(0.3, ls - 31.6), 400, 8000), 31.6, gain=0.28)
    # screaming ney: a rising sequence, the climb of the coaster
    ney(B, [(28.0, .5, 'A5', 1.0, {'scoop': -7.0, 'scoop_tau': 0.09}), (28.5, .167, 'Bb5', .9, S),
            (28.667, .167, 'A5', .9, S), (28.833, .167, 'G5', .9, S),
            (29.0, .25, 'F#5', .9), (29.25, .25, 'G5', .9, S), (29.5, .5, 'A5', .95, S),
            (30.0, .25, 'G5', .9), (30.25, .25, 'A5', .9, S), (30.5, .5, 'Bb5', .95, S),
            (31.0, .25, 'A5', .9), (31.25, .25, 'Bb5', .9, S), (31.5, .5, 'C6', .95, S),
            (32.0, .25, 'Bb5', .9), (32.25, .25, 'C6', .9, S), (32.5, ls - 32.5, 'D6', 1.0, S),
            (ls, 1.15, 'D6', .5, {'slur': True, 'scoop': -12.0, 'scoop_tau': 0.12})],
        unit=1.0, glide=0.022, scream=0.55, bright=0.95, breath=0.3, vib=0.3, vib_rate=6.2, gain=0.78)
    # --- into the loop-the-loop: everything swoops up, then lets go
    strum(B, ls, ['D3', 'A3', 'D4', 'F#4', 'A4', 'D5'], 0.9, 0.01, 0.6, 0.8, up=True)
    P_dr(B, ls, 'L', 0.9, h=0)
    P_riq(B, ls, 'crash', 0.5, h=0)
    for k in range(15):
        P_oud(B, ls + 0.02 * k, hj(k), 0.45 + 0.02 * k, 0.2, 0.8, pan=-0.4 + 0.05 * k, h=1)
        P_cel(B, ls + 0.02 + 0.02 * k, hj(k + 7), 0.28, pan=0.4 - 0.05 * k, h=1)
    P_shake(B, ls, 0.5, 0.6, 0.1)
    # --- weightless: a suspended shimmer, no bass, no drums
    w0, w1 = ls + 0.2, 34.0
    B['pad'].add(pad_sig(['D5', 'A5', 'D6'], w1 - w0 + 0.1, amp=[(0, 0), (0.2, 0.35), (w1 - w0 - 0.2, 0.3), (w1 - w0 + 0.1, 0.0)],
                         bright=[(0, 0.9), (1, 0.7)], trem=6.0, vib=0.12), w0)
    k, t = 0, w0
    while t < hat - 0.05:
        cel_echo(B, t, ['A6', 'D7', 'F#6', 'A6', 'D6', 'F#6', 'A6'][k % 7], 0.2, 0.6 * math.sin(k * 1.3))
        t += 0.12
        k += 1
    P_shake(B, w0, w1 - w0, 0.12, 0.05, rate=70)
    for k, m in enumerate(['A6', 'F#6', 'D6', 'A5', 'F#5']):      # the hat tumbles off
        P_cel(B, hat + 0.09 * k, m, 0.3 - 0.03 * k, pan=0.3 - 0.15 * k, h=1)
    # --- build from 34.0, SLAM as the loop completes
    roll(B, 34.0, le - 0.02, 0.2, 0.9, 0.0625, 0.03)
    B['fx'].add(rev_swell(le - 34.0), 34.0, gain=0.55)
    P_shake(B, 34.0, le - 34.0, 0.1, 0.8)
    orch_hit(B, le, 1.15)
    P_cel(B, hat_land, 'D6', 0.45, h=0)                            # hat lands back on his head
    P_wb(B, hat_land, 1.5, 0.5, pan=0.1)
    malfuf(B, le, lp1, beatdoum=True)
    riff(B, le, le + 0.5, 4, double=True)
    riff(B, le + 0.5, lp1, 2, double=True)
    k = 0
    while le + 0.15 + 0.2 * k < lp1:                              # ladder runs back down
        P_pz(B, le + 0.15 + 0.2 * k, hj(7 - k - 14), 0.85, 0.25, pan=-0.1)
        k += 1
    ney(B, [(le, lp1 - le - 0.3, 'D6', 1.0, {'scoop': -2.0}), (lp1 - 0.3, .15, 'C6', .9, S), (lp1 - 0.15, .15, 'Bb5', .9, S),
            (lp1, 0.35, 'D6', 1.0, {'slur': True, 'scoop': -7.0, 'scoop_tau': 0.06}),
            (lp2, spl - lp2 + 0.25, 'D4', .75, {'slur': True, 'scoop': 20.0, 'scoop_tau': 0.1})],
        unit=1.0, glide=0.022, scream=0.5, bright=0.95, breath=0.3, vib=0.3, vib_rate=6.2, gain=0.78)
    # --- 35.15 the Ace leaps
    strum(B, lp1, ['D4', 'A4', 'D5'], 0.95, 0.004, 0.12, 0.85)
    P_dr(B, lp1, 'T', 0.9, h=0)
    P_dr(B, lp1, 'D', 0.8, h=0)
    P_riq(B, lp1, 'hit', 0.7, h=0)
    for k, d in enumerate([9, 11, 13, 14]):
        P_xy(B, lp1 + 0.05 * k, hj(d), 0.5 + 0.05 * k, pan=-0.2 + 0.15 * k, h=0)
    for k in range(6):
        if lp1 + 0.22 + 0.03 * k < lp2:
            P_pz(B, lp1 + 0.22 + 0.03 * k, nm('D6') - 2 * k, 0.5 - 0.03 * k, 0.1, pan=0.4 - 0.05 * k, h=1)
    # --- 35.55 the conjurer leaps after it
    strum(B, lp2, ['D2', 'A2', 'D3'], 1.0, 0.005, 0.15, 0.7)
    P_dr(B, lp2, 'L', 0.9, h=0)
    P_boom(B, lp2, 0.4, 80, 48, 0.25)
    for k in range(8):
        if lp2 + 0.02 * k < spl:
            P_oud(B, lp2 + 0.02 * k, hj(7 - k), 0.55, 0.1, 0.7, pan=-0.2, h=1)
    # --- 35.72 splash into the card pool, falling into the tunnel
    strum(B, spl, ['D2', 'A2', 'D3', 'A3', 'D4'], 1.0, 0.005, 0.3, 0.8)
    P_dr(B, spl, 'L', 1.0, h=0)
    B['perc'].add(timpani(38, 0.9), spl, gain=0.6)
    B['riq'].add(CYM[2], spl, gain=0.6, pan=0.2)
    P_riq(B, spl, 'crash', 0.6, h=0)
    for k in range(6):
        P_cel(B, spl + 0.04 * k, hj(14 - 2 * k), 0.3, pan=float(RNG.uniform(-.6, .6)), h=1)
    B['fx'].add(fall_whoosh_sig(36.0 - spl + 0.05), spl, gain=0.4)


def sec_tunnel(B):
    """36-42: weightless; booms each bar, chromatic descents, swirling celesta, bending drone"""
    for tb, v in ((36.0, 1.0), (38.0, 0.85), (40.0, 0.9)):
        P_boom(B, tb, v, 50, 28, 1.5)
        P_dr(B, tb, 'L', 0.55 * v, h=0)
        P_pz(B, tb, 'D2', 0.6 * v, 1.0, h=0)
    P_boom(B, 41.0, 0.5, 46, 28, 1.0)
    for ts, top in ((36.25, 'D7'), (38.25, 'Bb6'), (40.25, 'F#6')):
        for k in range(12):
            cel_echo(B, ts + 0.07 * k, nm(top) - k, 0.42 - 0.012 * k, -0.7 + 1.4 * k / 11)
    for ts, top in ((37.0, 'D5'), (39.0, 'Bb4'), (41.0, 'F#4')):
        for k in range(13):
            P_pz(B, ts + 0.06 * k, nm(top) - k, 0.55 - 0.015 * k, 0.2, pan=0.5 - 0.08 * k)
    swirl = ['D6', 'A5', 'F#5', 'Eb5', 'F#5', 'A5', 'Bb5', 'A5']
    t, k = 36.0, 0
    while t < 41.9:
        P_cel(B, t, swirl[k % 8], 0.2 + 0.05 * math.sin(k * 0.4), pan=0.75 * math.sin(TWO_PI * (t - 36) / 1.6), h=3)
        t += 0.125
        k += 1
    ney(B, [(36.4, 1.4, 'A5', .7, {'scoop': -2}), (37.8, 1.0, 'F#5', .65, S), (38.8, 1.4, 'Eb5', .7, S),
            (40.2, 0.8, 'D5', .65, S), (41.0, 0.9, 'Eb5', .6, S)],
        unit=1.0, glide=0.12, vib=0.32, vib_rate=4.6, breath=0.32, gain=0.9)
    P_shake(B, 37.5, 0.8, 0.05, 0.3)
    P_shake(B, 39.5, 0.8, 0.05, 0.3)


def sec_stairs(B):
    """42-48: the endless impossible (Penrose) staircase.  A Shepard-tone scale
    climbs one Hijaz step per footstep, forever, under a spinning oud/pizz
    ostinato.  46.8: 'pfft' -- the Conjurer cuts across the loop and drops into
    the void: a quick falling whistle 46.8-48.0 into the landing.
    44.2-45.4 the reveal (it's a closed loop): Shepard-Risset glissando, drone
    lift, and at 45.4 the whole figure steps up a semitone into Eb."""
    rv0, lift = 44.2, 45.4
    step = 0.25
    t, k = 42.0, 0
    while t < 46.62:                      # Shepard footsteps
        pc = HJ[k % 7] + (t >= lift - 0.01)   # next Hijaz step; octave partials make C -> D a step UP again
        B['fx'].add(shepard_step(pc, step, hv(0.3 + 0.14 * min(1, (t - 42) / 3), 0.05)), hum(t, 3),
                    pan=0.25 * math.sin(k * 0.7))
        t += step
        k += 1
    # spinning ostinato: a circular 6-note figure in 16ths, density rising
    cyc = ['D4', 'F#4', 'A4', 'Bb4', 'A4', 'F#4']
    t, i = 42.0, 0
    while t < 46.75:
        u = (t - 42.0) / 4.75 + 0.25 * np.clip((t - rv0) / (lift - rv0), 0, 1)
        m = nm(cyc[i % 6]) + (t >= lift - 0.01)
        P_oud(B, t, m, 0.5 + 0.25 * u, 0.22, 0.65, pan=-0.45 * math.cos(TWO_PI * i / 6), h=3)
        if i % 2 == 1:
            P_pz(B, t, nm(m) + 12, 0.38 + 0.25 * u, 0.2, pan=0.45 * math.cos(TWO_PI * i / 6), h=3)
        if i % 8 == 0:
            P_dr(B, t, 'D', 0.55 + 0.3 * u)
            P_riq(B, t, 'hit', 0.3 + 0.2 * u)
        elif i % 4 == 2:
            P_dr(B, t, 'T', 0.45 + 0.3 * u)
        elif i % 2 == 1:
            P_dr(B, t, 'K', 0.2 + 0.15 * u)
        if i % 6 == 0:
            P_cel(B, t, nm(m) + 24, 0.18 + 0.12 * u, pan=0.5 * math.sin(i))
        t += 0.125
        i += 1
    # 44.2-45.4 the camera pulls out: the climb is a closed loop.  A Shepard-Risset
    # glissando climbs a full octave (and lands where it began), the drone lifts a
    # semitone (render_drone) and at 45.4 everything steps up into Eb: the 'Escher' lift.
    B['pad'].add(shepard_gliss(lift - rv0, 0.45), rv0, gain=1.5)
    B['fx'].add(rev_swell(0.6), lift - 0.6, gain=0.4)
    roll(B, lift - 0.5, lift - 0.01, 0.15, 0.6, 0.0625, 0.03)
    strum(B, lift, ['Eb3', 'Bb3', 'Eb4', 'G4', 'Bb4', 'Eb5'], 0.85, 0.01, 0.9, 0.8, up=True)
    P_dr(B, lift, 'D', 0.9, h=0)
    P_riq(B, lift, 'crash', 0.55, h=0)
    B['perc'].add(timpani(39, 0.7), lift, gain=0.5)
    for k, m in enumerate(['Eb6', 'G6', 'Bb6', 'Eb7']):
        P_cel(B, lift + 0.03 * k, m, 0.4, pan=-0.45 + 0.3 * k, h=0)
    P_cel(B, lift + 0.12, 'Eb7', 0.35, kind='glock', h=0)
    # 46.8 'pfft' and the quick fall into the void
    B['fx'].add(pfft_sig(), 46.8, gain=0.8, pan=-0.1)
    P_pz(B, 46.8, 'Bb3', 0.7, 0.2, h=0)
    P_pz(B, 46.8, 'A3', 0.6, 0.2, h=0)
    B['fx'].add(slide_whistle(2500, 560, 1.15, 'in', wob=0.02), 46.84, gain=0.3, pan=0.1)
    for k2, m in enumerate(['D6', 'C6', 'Bb5', 'A5', 'G5', 'F#5', 'Eb5', 'D5']):
        P_cel(B, 46.9 + 0.13 * k2, m, 0.28 - 0.02 * k2, pan=0.4 - 0.1 * k2, h=2)
    P_shake(B, 46.9, 1.0, 0.35, 0.05, rate=90)


def sec_landing(B):
    """48-52: falling whistle, SPLAT 49.5, boop 50.3, CLAP 51.5 then silence"""
    B['fx'].add(fall_whistle(2150, 430, 1.5), 48.0, gain=0.3, pan=0.1)
    P_shake(B, 48.0, 1.4, 0.15, 0.05, rate=90)
    P_dr(B, 49.5, 'L', 1.0, h=0)
    P_boom(B, 49.5, 0.7, 75, 35, 0.35)
    P_pz(B, 49.5, 'D2', 1.0, 0.4, h=0)
    P_pz(B, 49.505, 'Eb2', 0.9, 0.4, h=0)
    P_oud(B, 49.5, 'D2', 0.9, 0.15, 0.5, h=0)
    P_wb(B, 49.53, 0.62, 0.6)
    P_cel(B, 50.3, 'D5', 0.45, h=0)
    P_pz(B, 50.3, 'D5', 0.5, 0.3, h=0)
    B['fx'].add(boop_sig(), 50.3, gain=0.4)
    for k, (t, m) in enumerate([(50.7, 'A3'), (50.95, 'Bb3'), (51.15, 'A3'), (51.3, 'Bb3'), (51.4, 'A3')]):
        P_pz(B, t, m, 0.4 + 0.1 * k, 0.2)
    roll(B, 51.0, 51.48, 0.15, 0.7, 0.08, 0.04)
    P_shake(B, 51.0, 0.5, 0.05, 0.6)
    # 51.5 CLAP
    strum(B, 51.5, ['D3', 'A3', 'D4', 'F#4', 'A4', 'C5', 'D5'], 1.0, 0.006, 0.32, 0.85)
    P_dr(B, 51.5, 'L', 1.0, h=0)
    P_dr(B, 51.5, 'T', 0.9, h=0)
    P_riq(B, 51.5, 'hit', 0.9, h=0)
    P_boom(B, 51.5, 0.9, 80, 38, 0.4)
    B['perc'].add(timpani(38, 1.0), 51.5, gain=0.8)
    B['riq'].add(CYM[0], 51.5, gain=0.7, pan=-0.3)
    P_pz(B, 51.5, 'D2', 1.0, 0.35, h=0)
    P_pz(B, 51.5, 'D3', 0.9, 0.35, h=0)
    for m in ('D6', 'Eb6', 'A6'):
        P_cel(B, 51.5, m, 0.4, pan=float(RNG.uniform(-.5, .5)), h=1)


def sec_fold(B):
    """52-56: giant riffle crescendo + rising orchestra chord, thwap at 55.5"""
    d = 3.45
    B['fx'].add(riffle_sig(d, lambda u: 25 * (1100 / 25) ** (u ** 0.8), lambda u: 0.08 + 0.92 * u ** 1.6,
                           lambda u: 0.3 + 0.65 * u, spread=0.85, flutter=0.3), 52.0, gain=0.6)
    B['pad'].add(pad_sig(['D3', 'A3', 'D4', 'F#4', 'A4', 'C5', 'Eb5'], 3.5,
                         amp=[(0, 0), (0.4, 0.15), (2.0, 0.4), (3.44, 1.0), (3.48, 0)],
                         bright=[(0, 0.1), (3.45, 1.0)], bend=[(0, 0), (1.5, 0), (3.5, 3.0)], vib=0.1), 52.0, gain=1.0)
    t, k = 52.0, 0
    while t < 55.42:
        u = (t - 52.0) / d
        semis = int(round(3.0 * max(0.0, (t - 53.5) / 2.0)))
        m = nm(['D4', 'F#4', 'A4', 'D5'][k % 4]) + semis
        P_oud(B, t, m, 0.25 + 0.55 * u, 0.15, 0.6 + 0.3 * u, pan=-0.3, h=3)
        t += 0.125 * 0.5 ** min(1.0, u * 1.5)
        k += 1
    roll(B, 52.0, 55.45, 0.12, 1.0, 0.125, 0.04)
    P_shake(B, 52.5, 2.95, 0.05, 1.0, rate=200)
    ney(B, [(52.6, 1.6, 'A4', .5, {'att': 0.6}), (54.2, 1.2, 'D5', .9, {'slur': True, 'scoop': -2})],
        unit=1.0, glide=0.2, scream=0.3, bright=0.7, tail=0.1)
    t = 53.0
    while t < 55.42:
        P_cel(B, t, str(RNG.choice(['D6', 'F#6', 'A6', 'C7'])), 0.1 + 0.25 * (t - 53) / 2.45,
              pan=float(RNG.uniform(-.7, .7)), h=2)
        t += 0.06
    # 55.5 thwap -- the deck squares up
    P_dr(B, 55.5, 'D', 1.0, h=0)
    P_dr(B, 55.5, 'T', 0.8, h=0)
    P_wb(B, 55.5, 0.75, 0.8)
    strum(B, 55.5, ['D3', 'A3', 'D4'], 1.0, 0.004, 0.09, 0.6)
    P_pz(B, 55.5, 'D3', 0.9, 0.15, h=0)
    P_pz(B, 55.5, 'D2', 0.9, 0.2, h=0)
    P_riq(B, 55.5, 'hit', 0.7, h=0)
    P_boom(B, 55.5, 0.6, 90, 45, 0.18)


def sec_button(B):
    """56-65: the motif returns small, the two heads argue, 60.95-61.55 the Ace's
    spinning card wheel (S2 wheel quoted, accelerating) snaps shut, the bow,
    final Hijaz-major hit at 63"""
    for z in THEME1[:9]:
        t = 56.0 + z[0] * BEAT
        P_cel(B, t, nm(z[2]) + 12, 0.42 * z[3], pan=0.3)
        P_oud(B, t, z[2], 0.42 * z[3], length=z[1] * BEAT * 0.9, bright=0.55, pan=-0.3)
    for t, m, d in ((58.0, 'A4', 0.45), (58.5, 'Eb4', 0.2), (58.75, 'D4', 0.2)):
        P_cel(B, t, nm(m) + 12, 0.38)
        P_pz(B, t, m, 0.5, d)
    for k in range(7):
        tb = 56.0 + 0.5 * k
        P_dr(B, tb, 'T' if k % 2 else 'K', 0.3 if k % 2 else 0.25)
        P_riq(B, tb, 'tap', 0.18)
    for k, m in enumerate(['D5', 'F#5', 'A5', 'D6', 'F#6']):
        P_cel(B, 59.0 + 0.07 * k, m, 0.35 + 0.05 * k, pan=-0.4 + 0.2 * k)
    P_cel(B, 59.5, 'A6', 0.4, kind='glock')
    P_pz(B, 59.5, 'D4', 0.7, 0.25)
    P_pz(B, 59.5, 'A4', 0.6, 0.25)
    P_riq(B, 59.5, 'tap', .35)
    # 60-62: the two-headed court card argues with itself
    #        (cut off at 60.95 by the Ace's card wheel)
    gr = bassoon([(0.00, 0.22, 45, 42, 0.8), (0.26, 0.30, 43, 38, 0.95)],
                 formants=(420, 1000), growl=0.35)
    wh = bassoon([(0.62, 0.14, 50, 53, 0.75), (0.78, 0.14, 50, 51, 0.75)],
                 formants=(600, 1500), nasal=0.35)
    B['fx'].add(gr, 60.0, gain=0.55, pan=-0.45)
    B['fx'].add(wh, 60.0, gain=0.45, pan=0.45)
    P_pz(B, 60.0, 'D2', 0.55)
    # 60.95 the Ace springs the fan into a spinning card wheel (the S2 8.0/10.0
    # wheel material quoted, accelerating), collapsing with a SNAP at 61.55
    w0, snap = cue('wheel2', 60.95), cue('snap2', 61.55)
    strum(B, w0, ['D4', 'F#4', 'A4', 'D5'], 0.6, 0.02, 0.5, 0.7, up=True)
    P_dr(B, w0, 'D', 0.6, h=0)
    P_riq(B, w0, 'hit', 0.45, h=0)
    for k, m in enumerate(['D5', 'F#5', 'A5', 'D6', 'F#6', 'A6']):     # the 8.0 wheel fanning open
        P_cel(B, w0 + 0.03 * k, m, 0.32, pan=-0.6 + 0.24 * k, h=1)
    spiral = ['A5', 'Bb5', 'A5', 'G5', 'F#5', 'G5', 'A5', 'C6', 'D6']  # the 10.0 spiral, spun up
    t0 = w0 + 0.2
    t, k, ph = t0, 0, 0.0
    while t < snap - 0.025:
        u = (t - t0) / max(0.05, snap - t0)
        m = nm(spiral[k % 9]) + (12 if k >= 9 else 0)
        P_cel(B, t, m, 0.3 + 0.2 * u, pan=0.75 * math.sin(ph), h=1)
        if k % 2 == 0:
            P_pz(B, t, m - 12, 0.35 + 0.3 * u, 0.12, pan=-0.6 * math.sin(ph), h=1)
            P_oud(B, t, m - 24, 0.3 + 0.3 * u, 0.12, 0.7, pan=-0.2, h=1)
        g = 0.085 * (0.032 / 0.085) ** u
        ph += TWO_PI * g / 0.3 * (1 + 2 * u)
        t += g
        k += 1
    roll(B, w0 + 0.05, snap - 0.03, 0.12, 0.8, 0.09, 0.03)
    B['fx'].add(riser_sig(snap - w0 - 0.03, 500, 8000), w0, gain=0.22)
    P_shake(B, w0 + 0.05, snap - w0 - 0.08, 0.08, 0.55)
    # 61.55 SNAP -- the wheel collapses into the Ace's hands (last big flourish)
    orch_hit(B, snap, 0.85, chord=['D2', 'A2', 'D3', 'A3', 'D4', 'F#4', 'A4', 'D5', 'F#5'], ring=0.35)
    P_dr(B, snap, 'T', 1.0, h=0)
    P_riq(B, snap, 'hit', 0.8, h=0)
    P_wb(B, snap, 1.5, 0.9, pan=0.15)
    # 62-63 cadence
    strum(B, 62.0, ['D3', 'F#3', 'A3', 'D4'], 0.7, 0.02, 1.0, 0.7, up=True)
    roll(B, 62.0, 62.98, 0.15, 1.0, 0.125, 0.04)
    P_shake(B, 62.2, 0.8, 0.05, 0.9)
    t = 62.5
    while t < 62.95:
        P_oud(B, t, 'D4', 0.45 + 0.4 * (t - 62.5) / 0.45, 0.08, 0.7, h=2)
        t += 0.0625
    ney(B, [(62.5, .1, 'D5', .7), (62.6, .08, 'Eb5', .75, S), (62.68, .08, 'F#5', .8, S), (62.76, .08, 'G5', .85, S),
            (62.84, .08, 'A5', .9, S), (62.92, .08, 'C6', .95, S), (63.0, 1.5, 'D6', 1.0, S)],
        unit=1.0, glide=0.015, bright=0.8, scream=0.25, vib=0.3, tail=0.4)
    # 63.0 final Hijaz-major hit, ring out to 65
    strum(B, 63.0, ['D2', 'A2', 'D3', 'F#3', 'A3', 'D4', 'F#4', 'A4', 'D5'], 1.0, 0.012, 2.0, 0.8)
    P_dr(B, 63.0, 'L', 1.0, h=0)
    P_boom(B, 63.0, 1.0, 60, 30, 1.2)
    B['perc'].add(timpani(38, 1.0), 63.0, gain=0.85)
    B['riq'].add(CYM[1], 63.0, gain=0.8, pan=-0.5)
    B['riq'].add(CYM[2], 63.004, gain=0.8, pan=0.5)
    P_riq(B, 63.0, 'crash', 0.9, h=0)
    for k, m in enumerate(['D6', 'F#6', 'A6', 'D7']):
        P_cel(B, 63.0 + 0.03 * k, m, 0.5, pan=-0.45 + 0.3 * k, h=0)
    P_cel(B, 63.12, 'D7', 0.4, kind='glock')
    P_pz(B, 63.0, 'D2', 1.0, 1.2, h=0)
    P_pz(B, 63.0, 'D3', 0.9, 1.2, h=0)
    B['pad'].add(pad_sig(['D3', 'A3', 'D4', 'F#4', 'A4'], 1.95, amp=[(0, 0), (0.03, 0.7), (1.95, 0)],
                         bright=[(0, 0.8), (1.95, 0.2)]), 63.0)


def render_drone(bus):
    """D2 + A2 (+ soft D3) saw drone through a lowpass, automated the whole film"""
    t = tt(NS)
    ls = cue('loop', 32.75)
    le, lp1 = cue('loop_end', ls + 1.6), cue('leap1', 35.15)
    sl, gb = cue('slam', 20.32), cue('grab', 21.25)
    amp = keys(t, [(0, 0), (1.6, 0.85), (4, 0.6), (15.7, 0.7), (16.0, 0.4), (sl - 0.02, 0.4), (sl + 0.02, 0.0),
                   (gb, 0.0), (gb + 0.35, 0.4), (23.0, 0.42), (24.0, 0.5),
                   (24.05, 0.22), (25.9, 0.75), (26.0, 1.0), (27.0, 0.5), (28.0, 0.75), (ls, 0.85), (ls + 0.2, 0.0),
                   (33.95, 0.0), (le - 0.02, 0.6), (le, 1.0), (lp1 - 0.05, 0.7), (lp1 + 0.05, 0.35), (35.95, 0.3), (36.0, 1.0), (41.9, 0.85), (42.0, 0.55), (46.8, 0.6), (47.0, 0.25), (48.0, 0.35),
                   (49.5, 0.3), (51.4, 0.45), (51.55, 0.0), (52.0, 0.0), (52.1, 0.2), (55.45, 1.0),
                   (55.5, 0.0), (56.0, 0.0), (56.3, 0.3), (60.0, 0.35), (62.0, 0.45), (62.95, 0.6),
                   (63.0, 1.0), (64.9, 0.0), (65, 0)])
    brt = keys(t, [(0, 0.15), (4, 0.25), (16, 0.08), (24, 0.1), (26, 0.7), (27, 0.35), (36, 0.45),
                   (42, 0.3), (52, 0.15), (55.45, 0.9), (56, 0.2), (63, 0.6), (65, 0.2)])
    tun = (t >= 36.0) & (t < 42.0)
    bend = np.where(tun, -3.5 * np.clip((t - 36.0) / 6.0, 0, 1) ** 1.2 + 0.25 * np.sin(TWO_PI * 0.5 * t), 0.0)
    bend = bend + keys(t, [(0, 0), (44.2, 0), (45.4, 1.0), (46.75, 1.0), (48.0, 0), (DUR, 0)])
    bend = onepole(bend, 0.03)
    out = np.zeros((2, NS))
    for m, g in ((38, 1.0), (45, 0.6), (50, 0.38)):
        f = mtof(m + bend)
        out[0] += g * saw(f * 2 ** (-6 / 1200), RNG.uniform())
        out[1] += g * saw(f * 2 ** (6 / 1200), RNG.uniform())
    y = lp(out, 380) * (1 - brt) + lp(out, 1600) * brt
    bus.add(hp(y, 30) * amp, 0.0)


def render_score(B):
    render_drone(B['drone'])
    sec_intro(B)
    sec_flourish(B)
    sec_rebel(B)
    sec_world(B)
    sec_chase(B)
    sec_tunnel(B)
    sec_stairs(B)
    sec_landing(B)
    sec_fold(B)
    sec_button(B)


# =========================================================================
#  SFX
# =========================================================================
# Every synth takes (p = pitch ratio, dur = seconds or None, pan) and returns a
# mono/stereo array, or (array, preroll) when the sound must START before the
# event time so that its impact lands exactly ON it (fwip, shhk-THOCK, flips).

def doppler(d, p, f_hi, f_lo, pan, pass_at=0.55, width=0.85, tone=0.22, bw=0.75, air=0.5, flutter=0.0):
    """pass-by: band of air pitched high on approach, low after (doppler), loudest
    at the pass, panning across the field"""
    n = int(d * SR)
    u = tt(n) / d
    fc_fn = lambda s: p * (f_lo + (f_hi - f_lo) / (1 + np.exp((np.clip(s / d, 0, 1) - pass_at) / 0.07)))
    x = band_noise(n, fc_fn, bw) + tone * band_noise(n, lambda s: 1.7 * fc_fn(s), 0.12)
    x += air * 0.6 * band_noise(n, lambda s: 0.35 * fc_fn(s), 0.6)
    if flutter:
        m = lp(RNG.standard_normal(n), 40)
        x *= np.clip(1 + flutter * m / (m.std() + 1e-9), 0.15, 2.5)
    env = 1.0 / np.sqrt(((u - pass_at) / 0.15) ** 2 + 0.05)
    env *= np.clip(u / 0.1, 0, 1) * np.clip((1 - u) / 0.18, 0, 1)
    direction = 1.0 if pan >= 0 else -1.0
    pc = np.clip(pan + direction * width * np.tanh((u - pass_at) / 0.13), -1, 1)
    return pan_motion(x * env / env.max(), pc)


def sfx_card_flick(p=1.0, dur=None, pan=0.0):
    """snappy papery 'fwip': a rising air flick into a paper snap"""
    fw = 0.045
    n = int((fw + 0.1) * SR)
    t = tt(n)
    ti = t - fw
    imp = ti >= 0
    tw = np.where(imp, ti, 0.0)
    air = band_noise(n, lambda s: p * 800 * 8.0 ** np.clip(s / fw, 0, 1), 0.55) \
        * np.clip(t / fw, 0, 1) ** 2 * np.where(imp, np.exp(-tw / 0.004), 1.0)
    w = RNG.standard_normal(n)
    snap = bp(w, 2000 * p, 10000 * p) * np.exp(-tw / 0.0025) * imp * 2.0
    paper = bp(w, 700 * p, 2600 * p) * np.exp(-tw / 0.012) * imp * 0.8
    flap = np.sin(TWO_PI * 230 * p * tw) * np.exp(-tw / 0.012) * imp * 0.35
    x = peak_norm(fade(air * 1.2 + snap + paper + flap, 0.5, 10))
    return mono_to_wide(x, 0.007, 0.3), fw


def sfx_riffle(p=1.0, dur=None, pan=0.0):
    d = float(dur or 1.0)
    rate = lambda u: (70 + 90 * np.sin(np.pi * u) ** 0.6) * p
    amp = lambda u: np.minimum(1, u / 0.06) * np.minimum(1, (1 - u) / 0.12 + 0.15) * 0.9
    return peak_norm(riffle_sig(d, rate, amp, lambda u: 0.5 + 0.2 * np.sin(np.pi * u), spread=0.6, flutter=0.15))


def sfx_whoosh(p=1.0, dur=None, pan=0.0):
    return doppler(float(dur or 0.6), p, 2400, 420, pan)


def sfx_swish(p=1.0, dur=None, pan=0.0):
    return doppler(float(dur or 0.25), p, 3600, 1100, pan, pass_at=0.5, width=0.6, tone=0.08, bw=0.9,
                   air=0.3, flutter=0.6)


def sfx_pop(p=1.0, dur=None, pan=0.0):
    n = int(0.16 * SR)
    t = tt(n)
    f = 380 * p + 1120 * p * (1 - np.exp(-t / 0.006))
    tone = np.sin(TWO_PI * np.cumsum(f) / SR) * np.exp(-t / 0.028) * (1 - np.exp(-t / 0.0007))
    click = hp(RNG.standard_normal(n), 1500) * np.exp(-t / 0.0012) * 0.6
    cork = reson(RNG.standard_normal(n), 900 * p, 6) * np.exp(-t / 0.03) * 1.5
    return mono_to_wide(peak_norm(fade(tone + click + cork, 0, 10)), 0.006, 0.2)


def sfx_tiptoe(p=1.0, dur=None, pan=0.0):
    """crisp woody cartoon footfall 'tok' with a little body thump (nothing above ~5 kHz)"""
    n = int(0.12 * SR)
    t = tt(n)
    tok = np.sin(TWO_PI * 880 * p * t) * np.exp(-t / 0.022) + 0.45 * np.sin(TWO_PI * 2050 * p * t) * np.exp(-t / 0.01)
    body = np.sin(TWO_PI * np.cumsum(150 * p * (1 + 0.5 * np.exp(-t / 0.006))) / SR) * np.exp(-t / 0.03) * 0.7
    click = lp(RNG.standard_normal(n), 4000) * np.exp(-t / 0.0015) * 0.5
    return peak_norm(fade(lp(tok + body + click, 5000), 0.2, 10))


def sfx_step(p=1.0, dur=None, pan=0.0):
    """big wooden stair footfall, a tuned xylophone/woodblock bar (pitch 0 = D4),
    so a run of rising pitches climbs a scale"""
    n = int(0.6 * SR)
    t = tt(n)
    f = 293.66 * p
    bar = np.sin(TWO_PI * f * t) * np.exp(-t / 0.2) + 0.3 * np.sin(TWO_PI * f * t + 0.5) * np.exp(-t / 0.3)
    if 3 * f < 18000:
        bar += 0.35 * np.sin(TWO_PI * 3.0 * f * t) * np.exp(-t / 0.05)
    if 6.1 * f < 18000:
        bar += 0.1 * np.sin(TWO_PI * 6.1 * f * t) * np.exp(-t / 0.015)
    knock = 0.5 * np.sin(TWO_PI * 700 * t) * np.exp(-t / 0.02) + 0.25 * np.sin(TWO_PI * 1650 * t) * np.exp(-t / 0.01)
    body = np.sin(TWO_PI * np.cumsum(95 * (1 + 0.6 * np.exp(-t / 0.008))) / SR) * np.exp(-t / 0.05) * 0.9
    click = lp(RNG.standard_normal(n), 6000) * np.exp(-t / 0.0015) * 0.5
    x = peak_norm(fade(bar * 0.9 + knock + body + click, 0.2, 40))
    return roomify(x, 0.25, 2500, 0.2, seed=1)


def sfx_stomp(p=1.0, dur=None, pan=0.0):
    n = int(0.5 * SR)
    t = tt(n)
    f = 55 * p + 45 * p * np.exp(-t / 0.03)
    x = np.sin(TWO_PI * np.cumsum(f) / SR) * np.exp(-t / 0.11)
    x += lp(RNG.standard_normal(n), 350) * np.exp(-t / 0.03) * 3.0
    x += bp(RNG.standard_normal(n), 300, 1500) * np.exp(-t / 0.02) * 0.3
    x += 0.6 * sub_drop(95 * p, 50, 0.5, 0.15)
    return roomify(peak_norm(fade(np.tanh(1.2 * x), 4, 30)), 0.3, 1000, 0.3, seed=2)


def sfx_thud(p=1.0, dur=None, pan=0.0):
    """heavy landing + sub-drop tail (>45 Hz) + short room boom"""
    n = int(0.95 * SR)
    t = tt(n)
    f = 52 * p + 60 * p * np.exp(-t / 0.04)
    x = np.sin(TWO_PI * np.cumsum(f) / SR) * np.exp(-t / 0.3)
    x += lp(RNG.standard_normal(n), 250) * np.exp(-t / 0.06) * 4.0
    x += bp(RNG.standard_normal(n), 120, 500) * np.exp(-t / 0.08) * 1.2
    x += hp(RNG.standard_normal(n), 1500) * np.exp(-t / 0.003) * 0.5
    for _ in range(6):
        k = int(RNG.uniform(0.06, 0.3) * SR)
        m = int(0.01 * SR)
        x[k:k + m] += bp(RNG.standard_normal(m), 1500, 6000) * np.exp(-np.arange(m) / (0.002 * SR)) * 0.08
    x = np.tanh(1.5 * x) / np.tanh(1.5) + 0.9 * sub_drop(115 * p, 48, 0.95, 0.35)
    return roomify(peak_norm(fade(x, 1, 50)), 0.45, 900, 0.45, seed=3)


def sfx_splat(p=1.0, dur=None, pan=0.0):
    """wet splat + sub-drop tail + short room boom"""
    n = int(0.75 * SR)
    t = tt(n)
    wet = band_noise(n, lambda s: 350 * p + 4600 * p * np.exp(-s / 0.05), 1.2) * np.exp(-t / 0.13) \
        * np.minimum(1, t / 0.002) * 3
    for _ in range(7):
        s0 = int(RNG.uniform(0, 0.18) * SR)
        m = int(0.05 * SR)
        tb = np.arange(m) / SR
        fb = RNG.uniform(500, 1100) * p * (0.4 + 0.6 * np.exp(-tb / 0.02))
        wet[s0:s0 + m] += np.sin(TWO_PI * np.cumsum(fb) / SR) * np.exp(-tb / 0.015) * 0.35
    wet += np.sin(TWO_PI * 70 * p * t) * np.exp(-t / 0.08) * 0.9
    x = np.tanh(1.3 * wet) + 0.8 * sub_drop(100 * p, 48, 0.75, 0.25)
    return roomify(peak_norm(fade(x, 1, 40)), 0.35, 1500, 0.4, seed=4)


def sfx_clap(p=1.0, dur=None, pan=0.0):
    """HUGE thunderclap: hand-clap bursts + explosive crack + body thump, then a
    long rolling stereo tail"""
    n = int(0.45 * SR)
    t = tt(n)
    w = RNG.standard_normal(n)
    hand = np.zeros(n)
    for o, a in zip([0, 0.009, 0.017, 0.025], [0.6, 0.75, 0.9, 1.0]):
        i = int(o * SR)
        hand[i:] += a * bp(RNG.standard_normal(n - i), 900 * p, 3500 * p) * np.exp(-t[:n - i] / 0.005)
    crack = hp(w, 600) * np.exp(-t / 0.005) * 1.6 + bp(w, 120, 900) * np.exp(-t / 0.035) * 1.4
    thump = np.sin(TWO_PI * np.cumsum(85 * p * (1 + np.exp(-t / 0.008))) / SR) * np.exp(-t / 0.07) * 0.9
    dry = peak_norm(hand + crack + thump)
    L = int(2.8 * SR)
    tl = tt(L)
    out = np.zeros((2, L))
    out[:, :n] += dry
    ir = room_ir(2.2, 3500, seed=5)
    for ch in range(2):
        out[ch] += signal.fftconvolve(dry, ir[ch])[:L] * 0.9
        m = lp(RNG.standard_normal(L), 5)
        rum = lp(RNG.standard_normal(L), 500) * np.exp(-tl / 0.6) * np.clip(1 + 0.7 * m / (m.std() + 1e-9), 0.1, 3)
        out[ch] += rum * 1.2 * np.clip(tl / 0.05, 0, 1)
    return peak_norm(fade(out, 0, 300))


def sfx_boing(p=1.0, dur=None, pan=0.0):
    d = float(dur or 0.75)
    n = int((d + 0.05) * SR)
    t = tt(n)
    f = 190 * p * (1 + 0.45 * np.exp(-t / 0.22) * np.sin(TWO_PI * 13 * t)) * (1 + 0.25 * np.exp(-t / 0.05))
    ph = TWO_PI * np.cumsum(f) / SR
    x = np.sin(ph + (2.2 * np.exp(-t / 0.25) + 0.3) * np.sin(2 * ph)) * np.exp(-t / (d * 0.4)) * (1 - np.exp(-t / 0.002))
    return mono_to_wide(peak_norm(fade(x, 0, 30)), 0.009, 0.2)


def sfx_slide_up(p=1.0, dur=None, pan=0.0):
    return peak_norm(slide_whistle(520 * p, 1900 * p, float(dur or 0.6), 'io'))


def sfx_slide_down(p=1.0, dur=None, pan=0.0):
    return peak_norm(slide_whistle(1900 * p, 480 * p, float(dur or 0.8), 'io'))


def sfx_hat_fall(p=1.0, dur=None, pan=0.0):
    """comic descending slide whistle with a wobbly, tumbling vibrato"""
    d = float(dur or 0.9)
    return peak_norm(slide_whistle(1500 * p, 330 * p, d, 'in', wob=0.035, breath=0.05))


def sfx_sparkle(p=1.0, dur=None, pan=0.0):
    sh = 12 * math.log2(p)
    pool = [nm('D6'), nm('F#6'), nm('A6'), nm('C7'), nm('D7')]
    pick = sorted(RNG.choice(pool, 4, replace=False))
    n = int(1.6 * SR)
    out = np.zeros((2, n))
    for k, m in enumerate(pick):
        x = bell(m + sh, 0.8 - 0.12 * k)
        i = int((0.04 * k + RNG.uniform(0, 0.01)) * SR)
        L = min(n - i, len(x))
        th = (RNG.uniform(-0.7, 0.7) + 1) * np.pi / 4
        out[0, i:i + L] += x[:L] * math.cos(th)
        out[1, i:i + L] += x[:L] * math.sin(th)
    out += band_noise(n, lambda s: 9500 * p + 0 * s, 0.5) * np.exp(-tt(n) / 0.25) * 0.15
    return peak_norm(fade(out, 0.5, 50))


def sfx_zip(p=1.0, dur=None, pan=0.0):
    d = float(dur or 0.18)
    n = int((d + 0.02) * SR)
    t = tt(n)
    u = np.clip(t / d, 0, 1)
    f = 220 * p * 12 ** (u ** 1.3)
    x = bp(saw(f), 400, 6000) * 0.6
    teeth = np.zeros(n)
    idx = np.nonzero(np.diff(np.floor(np.cumsum(f / 6) / SR)) > 0)[0]
    teeth[idx] = 1.0
    x += signal.fftconvolve(teeth, CLICKK[5])[:n] * 0.5
    env = np.minimum(1, t / 0.01) * np.clip((d + 0.01 - t) / 0.03, 0, 1)
    pc = np.clip(pan + 0.5 * (2 * u - 1), -1, 1)
    return pan_motion(peak_norm(fade(x * env, 0.5, 8)), pc)


def sfx_tick(p=1.0, dur=None, pan=0.0):
    n = int(0.05 * SR)
    t = tt(n)
    x = np.sin(TWO_PI * 4100 * p * t) * np.exp(-t / 0.006) + 0.6 * np.sin(TWO_PI * 6300 * p * t) * np.exp(-t / 0.004)
    x += hp(RNG.standard_normal(n), 2000) * np.exp(-t / 0.0005)
    return peak_norm(fade(x, 0.05, 8))


def sfx_glint(p=1.0, dur=None, pan=0.0):
    n = int(0.9 * SR)
    t = tt(n)
    ph = TWO_PI * np.cumsum(3150 * p * (1 + 0.012 * (1 - np.exp(-t / 0.1)))) / SR
    x = np.sin(ph) * np.exp(-t / 0.35) + 0.5 * np.sin(2.76 * ph) * np.exp(-t / 0.12) + 0.2 * np.sin(5.4 * ph) * np.exp(-t / 0.05)
    x *= 1 + 0.35 * np.sin(TWO_PI * 17 * t)
    return mono_to_wide(peak_norm(fade(x, 1, 60)), 0.013, 0.3)


def sfx_pfft(p=1.0, dur=None, pan=0.0):
    return peak_norm(pfft_sig(p))


def sfx_thwack(p=1.0, dur=None, pan=0.0):
    """thrown card slicing into wood: 'shhk-THOCK' + a short quivering twang.
    The THOCK lands exactly on the event time."""
    pre = 0.09
    n = int((pre + 0.75) * SR)
    t = tt(n)
    ti = t - pre
    imp = ti >= 0
    tw = np.where(imp, ti, 0.0)
    shhk = band_noise(n, lambda s: p * 2000 * 4.0 ** np.clip(s / pre, 0, 1), 0.5) \
        * np.clip(t / pre, 0, 1) ** 2.5 * np.where(imp, np.exp(-tw / 0.003), 1.0) * 2.5
    thock = (np.sin(TWO_PI * 190 * p * tw) * np.exp(-tw / 0.05) + 0.7 * np.sin(TWO_PI * 430 * p * tw) * np.exp(-tw / 0.03)
             + 0.45 * np.sin(TWO_PI * 980 * p * tw) * np.exp(-tw / 0.015)
             + 0.3 * np.sin(TWO_PI * 2300 * p * tw) * np.exp(-tw / 0.006)) * imp
    crack = bp(RNG.standard_normal(n), 1200, 7000) * np.exp(-tw / 0.004) * imp * 1.5
    body = np.sin(TWO_PI * 85 * p * tw) * np.exp(-tw / 0.06) * imp * 0.8
    ft = 260 * p * (1 + 0.06 * np.sin(TWO_PI * 24 * tw) * np.exp(-tw / 0.15))
    ph = TWO_PI * np.cumsum(ft * imp) / SR
    twang = np.sin(ph + 1.2 * np.exp(-tw / 0.12) * np.sin(2 * ph)) * np.exp(-tw / 0.18) \
        * np.clip((tw - 0.02) / 0.02, 0, 1) * imp * 0.4
    x = peak_norm(fade(shhk + thock + crack + body + twang, 0.5, 30))
    return roomify(x, 0.3, 2500, 0.35, seed=6), pre


def sfx_flipwood(p=1.0, dur=None, pan=0.0):
    """a big card/plank flipping into place: whoomph of air into a woody clack"""
    pre = 0.07
    n = int((pre + 0.3) * SR)
    t = tt(n)
    ti = t - pre
    imp = ti >= 0
    tw = np.where(imp, ti, 0.0)
    wh = band_noise(n, lambda s: p * (180 + 500 * np.clip(s / pre, 0, 1)), 0.8) \
        * np.clip(t / pre, 0, 1) ** 1.5 * np.where(imp, np.exp(-tw / 0.03), 1.0)
    fr = p * float(RNG.uniform(0.92, 1.08))
    clack = (np.sin(TWO_PI * 620 * fr * tw) * np.exp(-tw / 0.035) + 0.6 * np.sin(TWO_PI * 1480 * fr * tw) * np.exp(-tw / 0.018)
             + 0.25 * np.sin(TWO_PI * 2900 * fr * tw) * np.exp(-tw / 0.008)) * imp
    clack += bp(RNG.standard_normal(n), 800, 5000) * np.exp(-tw / 0.003) * imp * 0.9
    thump = np.sin(TWO_PI * 120 * p * tw) * np.exp(-tw / 0.04) * imp * 0.6
    x = peak_norm(fade(wh * 1.6 + clack + thump, 0.5, 20))
    return roomify(x, 0.25, 2000, 0.25, seed=7), pre


def sfx_blizzard(p=1.0, dur=None, pan=0.0):
    """a whole deck explodes: paper burst + air 'fwoomp' into a long fluttering
    riffle tail over dur"""
    d = float(dur or 1.6)
    n = int((d + 0.3) * SR)
    t = tt(n)
    out = np.zeros((2, n))
    for ch in range(2):
        w = RNG.standard_normal(n)
        out[ch] = bp(w, 600 * p, 9000) * np.exp(-t / 0.05) * 1.2 + lp(w, 300) * np.exp(-t / 0.08) * 3.0
    fw = np.sin(TWO_PI * np.cumsum(70 * p * (1 + 1.5 * np.exp(-t / 0.02))) / SR) * np.exp(-t / 0.12)
    out += fw * 0.9
    out = roomify(out.mean(0), 0.6, 4000, 0.6, seed=8)[:, :n] * 0.5 + out * 0.6
    tail = riffle_sig(d, lambda u: 1400 * (25 / 1400) ** (u ** 0.6),
                      lambda u: np.exp(-u * 2.2) * (0.25 + 0.75 * np.clip(u / 0.03, 0, 1)),
                      lambda u: 0.85 - 0.4 * u, spread=1.0, flutter=0.45)
    out[:, :tail.shape[1]] += tail * 1.3
    m = lp(RNG.standard_normal(n), 14)
    flut = band_noise(n, lambda s: 2200 * p + 0 * s, 1.2) * np.clip(m / (m.std() + 1e-9), 0, 3) * np.exp(-t / (d * 0.5))
    out += mono_to_wide(flut * 0.5, 0.012, 0.6)
    return peak_norm(fade(out, 0.3, 120))


def sfx_snake(p=1.0, dur=None, pan=0.0):
    """a card ribbon whipping like a snake: a continuous riffle whose pitch and
    pan undulate over dur, with whip whooshes at the crests"""
    d = float(dur or 1.8)
    n = int(d * SR)
    t = tt(n)
    und_fn = lambda s: np.sin(TWO_PI * 1.1 * s + 0.6 * np.sin(TWO_PI * 0.37 * s))
    und = und_fn(t)
    env = np.clip(t / (0.08 * d), 0, 1) * np.clip((d - t) / (0.12 * d), 0, 1)
    rib = riffle_sig(d, lambda u: 380 * p + 120 * np.sin(TWO_PI * 1.1 * u * d),
                     lambda u: 0.7 + 0.3 * np.sin(TWO_PI * 1.1 * u * d),
                     lambda u: 0.55 + 0.3 * np.sin(TWO_PI * 1.1 * u * d), spread=0.1, flutter=0.0).mean(0)
    hiss = band_noise(n, lambda s: p * 1700 * 2 ** (1.1 * und_fn(s)), 0.45) * (0.6 + 0.4 * und)
    whip = band_noise(n, lambda s: p * 600 * 2 ** (1.2 * und_fn(s)), 0.8) * (0.5 + 0.5 * und) ** 3
    mono = peak_norm(rib) * 0.8 + hiss * 1.6 + whip * 1.4
    return pan_motion(peak_norm(mono * env), pan + 0.75 * np.sin(TWO_PI * 0.55 * t + 0.3))


def sfx_loop(p=1.0, dur=None, pan=0.0):
    """weightless roller-coaster loop: a whistle/shimmer glide that rises, peaks and
    falls over dur, with rushing air, swinging round the stereo field"""
    d = float(dur or 1.5)
    n = int((d + 0.1) * SR)
    t = tt(n)
    u = np.clip(t / d, 0, 1)
    arc = np.sin(np.pi * u)
    ph = TWO_PI * np.cumsum(p * 700 * 3.2 ** arc * (1 + 0.01 * np.sin(TWO_PI * 5.5 * t))) / SR
    whistle = (np.sin(ph) + 0.08 * np.sin(2 * ph)) * (0.25 + 0.75 * arc ** 0.7)
    shimmer = band_noise(n, lambda s: p * 5000 * (1 + np.sin(np.pi * np.clip(s / d, 0, 1))), 0.35) \
        * (1 + 0.5 * np.sin(TWO_PI * 14 * t)) * arc
    wind = band_noise(n, lambda s: p * (400 + 1100 * np.sin(np.pi * np.clip(s / d, 0, 1))), 0.9) * (0.3 + 0.7 * arc)
    env = np.clip(t / 0.1, 0, 1) * np.clip((d + 0.1 - t) / 0.15, 0, 1)
    mono = (whistle * 0.7 + shimmer * 1.2 + wind * 1.0) * env
    st = pan_motion(mono, pan + 0.6 * np.sin(TWO_PI * u))
    for k in range(6):                                  # glints along the arc
        uk = (k + 0.5) / 6
        b = bell(hj(9 + int(5 * math.sin(math.pi * uk))) + 12 * math.log2(p), 0.25)
        i = int(uk * d * SR)
        L = min(n - i, b.size)
        st[:, i:i + L] += b[:L] * 0.5
    return peak_norm(fade(st, 1, 60))


def sfx_boom(p=1.0, dur=None, pan=0.0):
    """orchestral-hit boom: low strum, timpani, doum, sub and crash"""
    L = Bus('local', n=int(3.2 * SR))
    orch_hit(AllTo(L), 0.0, size=1.0, shift=int(round(12 * math.log2(p))))
    return peak_norm(L.buf)


# type: (synth, target max-momentary loudness at gain 1, LUFS on the SFX bus)
SFX = {
    'card_flick': (sfx_card_flick, -15.0), 'riffle': (sfx_riffle, -13.0), 'whoosh': (sfx_whoosh, -11.0),
    'pop': (sfx_pop, -13.0), 'tiptoe': (sfx_tiptoe, -18.0), 'step': (sfx_step, -13.5),
    'stomp': (sfx_stomp, -12.0), 'thud': (sfx_thud, -8.0), 'splat': (sfx_splat, -8.0),
    'clap': (sfx_clap, -6.5), 'boing': (sfx_boing, -13.0), 'slide_up': (sfx_slide_up, -14.0),
    'slide_down': (sfx_slide_down, -14.0), 'sparkle': (sfx_sparkle, -15.0), 'swish': (sfx_swish, -13.0),
    'zip': (sfx_zip, -14.0), 'tick': (sfx_tick, -17.0), 'glint': (sfx_glint, -17.0),
    'pfft': (sfx_pfft, -13.0), 'thwack': (sfx_thwack, -9.0), 'flipwood': (sfx_flipwood, -16.0),
    'blizzard': (sfx_blizzard, -6.5), 'snake': (sfx_snake, -11.5), 'loop': (sfx_loop, -12.0),
    'hat_fall': (sfx_hat_fall, -13.0), 'boom': (sfx_boom, -6.0),
}
MOTION = {'whoosh', 'swish', 'snake', 'loop', 'zip'}      # these pan themselves along `pan`
DEFAULT_DUR = {'riffle': 1.0, 'whoosh': 0.6, 'slide_up': 0.6, 'slide_down': 0.8, 'boing': 0.75,
               'swish': 0.25, 'zip': 0.18, 'blizzard': 1.6, 'snake': 1.8, 'loop': 1.5, 'hat_fall': 0.9}
SFX_LEVEL = {}


def calibrate_sfx():
    """measure each SFX once at its default length; set its level so its loudest
    400 ms sits at the target"""
    global RNG
    for typ, (fn, target) in SFX.items():
        RNG = np.random.default_rng(4242)
        out = fn(1.0, DEFAULT_DUR.get(typ), 0.0)
        x = out[0] if isinstance(out, tuple) else out
        x = np.atleast_2d(x)
        if x.shape[0] == 1:
            x = np.vstack([x[0], x[0]])
        pad = np.zeros((2, max(x.shape[1], SR) + int(0.4 * SR)))
        pad[:, :x.shape[1]] = x
        _, l = lufs(pad)
        SFX_LEVEL[typ] = 10 ** ((target - float(l.max())) / 20)


def load_events(path):
    with open(path, 'r') as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        data = data.get('events', [])
    evs = []
    for e in data:
        if not isinstance(e, dict) or 't' not in e or 'type' not in e:
            continue
        evs.append(e)
    return evs


def _num(ev, key, default):
    """tolerant numeric field: missing / null / junk -> default"""
    v = ev.get(key, default)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


SFX_PEAK_DB = TARGET_LUFS + 17.0   # absolute SFX peak cap (pre-master); ~ the ceiling after normalisation


def sfx_clip(x, cap, knee_db=3.0):
    """2x-oversampled soft clipper for one SFX event: linear below cap-knee,
    tanh into the cap above.  Shaves the needle-sharp first millisecond of
    snaps, cracks and flicks so they don't make the master limiter pump the band."""
    k = cap * 10 ** (-knee_db / 20)
    if np.max(np.abs(x)) <= k:
        return x
    up = signal.resample_poly(x, 2, 1, axis=-1)
    a = np.abs(up)
    over = a > k
    up[over] = np.sign(up[over]) * (k + (cap - k) * np.tanh((a[over] - k) / (cap - k)))
    return signal.resample_poly(up, 1, 2, axis=-1)[..., :x.shape[-1]]


def render_sfx(events, bus):
    global RNG
    calibrate_sfx()
    RNG = np.random.default_rng(0x5FC)
    used = {}
    for ev in events:
        typ = str(ev.get('type', '')).strip().lower()
        if typ not in SFX:
            print(f"  [sfx] unknown type {typ!r} at t={ev.get('t')} -- skipped")
            continue
        t = _num(ev, 't', None)
        if t is None or t >= DUR or t < -2:
            continue
        gain = float(np.clip(_num(ev, 'gain', 1.0), 0.0, 2.0))
        pan = float(np.clip(_num(ev, 'pan', 0.0), -1, 1))
        pitch = float(np.clip(_num(ev, 'pitch', 0.0), -36, 36))
        dur = _num(ev, 'dur', None)
        dur = dur if dur is not None and dur > 0 else DEFAULT_DUR.get(typ)
        if dur is not None:
            dur = float(np.clip(dur, 0.03, 10.0))
        out = SFX[typ][0](2.0 ** (pitch / 12.0), dur, pan)
        pre = 0.0
        if isinstance(out, tuple):
            out, pre = out
        p = 0.0 if typ in MOTION else pan
        g = SFX_LEVEL[typ] * gain
        out = np.asarray(out, dtype=np.float64)
        pg = 1.0
        if out.ndim == 1:      # constant-power pan, centre-compensated: hard pan is +3 dB
            th = (p + 1.0) * math.pi / 4
            pg = math.sqrt(2.0) * max(math.cos(th), math.sin(th))
        out = sfx_clip(out * g, 10 ** (SFX_PEAK_DB / 20) / pg)
        bus.add(out, t - pre, gain=1.0, pan=p)
        used[typ] = used.get(typ, 0) + 1
    return used


# -------------------------------------------------- picture-locked music cues
CUE = {}
CUE_SPEC = {   # name: (default time, event types that mark it, search window)
    'catch': (1.45, ('card_flick', 'pop'), 0.12), 'levitate': (1.78, ('sparkle',), 0.15),
    'drop': (2.95, ('swish',), 0.15), 'wink': (3.2, ('glint',), 0.15), 'fan': (3.4, ('riffle',), 0.15),
    'slam': (20.32, ('thud', 'thwack'), 0.2), 'ting': (20.95, ('glint',), 0.15),
    'eyepop': (21.05, ('pop',), 0.1), 'grab': (21.25, ('zip', 'boing'), 0.12),
    'nose': (21.8, ('slide_down',), 0.3), 'nosejump': (22.4, ('slide_up',), 0.3),
    'wheel2': (60.95, ('whoosh',), 0.15), 'snap2': (61.55, ('card_flick',), 0.15),
    'helix': (11.95, ('whoosh', 'swish'), 0.2), 'slap': (13.78, ('clap',), 0.25),
    'blizzard': (14.0, ('blizzard', 'boom'), 0.3), 'stream': (14.9, ('card_flick',), 0.25),
    'thwack1': (30.0, ('thwack',), 0.3), 'thwack2': (30.8, ('thwack',), 0.3),
    'thwack3': (31.6, ('thwack',), 0.3), 'loop': (32.75, ('loop',), 0.4),
    'hat': (33.75, ('hat_fall',), 0.4), 'hatland': (34.5, ('pop',), 0.25),
    'leap1': (35.15, ('boing',), 0.25), 'leap2': (35.55, ('swish', 'whoosh'), 0.12),
    'splash': (35.72, ('boom',), 0.25),
}


def cue(name, default):
    return CUE.get(name, default)


def snap_cues(events):
    """lock the score's off-grid accents to the matching events, if present"""
    CUE.clear()
    taken = set()
    for name, (dflt, types, win) in CUE_SPEC.items():
        best = None
        for i, ev in enumerate(events):
            if i in taken or str(ev.get('type', '')).strip().lower() not in types:
                continue
            t = _num(ev, 't', None)
            if t is not None and abs(t - dflt) <= win and (best is None or abs(t - dflt) < abs(best[1] - dflt)):
                best = (i, t)
        if best is not None:
            taken.add(best[0])
            CUE[name] = best[1]
            d = _num(events[best[0]], 'dur', None)
            if d is not None and d > 0:
                CUE[name + '_end'] = best[1] + d
    return {k: round(v, 3) for k, v in CUE.items()}


# =========================================================================
#  mixing / mastering
# =========================================================================
def fdn_reverb(x, t60=1.1, damp=0.35, scale=1.0, pre=0.012):
    """8-line feedback delay network, Hadamard feedback, one-pole damping.
    Processed in blocks no longer than the shortest delay, so every block
    only reads delay outputs written by earlier blocks (fully vectorised)."""
    lens = (np.array([1201, 1433, 1601, 1867, 2053, 2311, 2539, 2801]) * scale).astype(int)
    n = x.shape[1]
    H2 = np.array([[1.0, 1.0], [1.0, -1.0]])
    H = np.kron(H2, np.kron(H2, H2)) / math.sqrt(8)
    g = 10 ** (-3 * lens / (SR * t60))
    pd = int(pre * SR)
    xin = hp(lp(x, 7500), 180)
    inp = np.zeros((8, n))
    sgn = np.array([1, -1, 1, 1, -1, 1, -1, -1])
    for i in range(8):
        inp[i, pd:] = xin[i % 2, :n - pd] * sgn[i] * 0.5
    maxL, B = int(lens.max()), int(lens.min())
    v = np.zeros((8, n + maxL))
    out = np.zeros((2, n))
    cl = np.array([1, -1, 1, -1, 1, -1, 1, -1]) / math.sqrt(8)
    cr = np.array([1, 1, -1, -1, 1, 1, -1, -1]) / math.sqrt(8)
    zi = np.zeros((8, 1))
    bl, al = [1 - damp], [1, -damp]
    gcol = g[:, None]
    for k in range(0, n, B):
        e = min(n, k + B)
        m = e - k
        idx = maxL + k - lens
        s = np.stack([v[i, idx[i]:idx[i] + m] for i in range(8)])
        s, zi = signal.lfilter(bl, al, s, axis=1, zi=zi)
        out[0, k:e] = cl @ s
        out[1, k:e] = cr @ s
        v[:, maxL + k:maxL + e] = inp[:, k:e] + H @ (s * gcol)
    return out


def block_power(x, hop=48):
    n = x.shape[1]
    nb = (n + hop - 1) // hop
    pad = np.zeros((2, nb * hop))
    pad[:, :n] = x
    return (pad ** 2).mean(0).reshape(nb, hop).mean(1)


def smooth_ar(target, att, rel, hop):
    """attack/release follower at control rate (target in dB, gain reduction <= 0)"""
    aa = math.exp(-hop / (att * SR))
    ar = math.exp(-hop / (rel * SR))
    out = np.empty_like(target)
    g = 0.0
    for i, tg in enumerate(target.tolist()):
        g = tg + (g - tg) * (aa if tg < g else ar)
        out[i] = g
    return out


def duck_gain(music, sfx, hop=48, max_db=4.0):
    """duck the music under DENSE sfx: 250 ms detector + slow attack, so a single
    hit's transient passes untouched and only sustained SFX density pulls it down"""
    pm = np.convolve(block_power(music, hop), np.ones(250) / 250, mode='same')
    ps = np.convolve(block_power(sfx, hop), np.ones(250) / 250, mode='same')
    rel_db = 10 * np.log10((ps + 1e-12) / (pm + 1e-10))
    gr = -max_db * np.clip((rel_db + 9.0) / 12.0, 0, 1) * (ps > 1e-9)
    sm = smooth_ar(gr, 0.06, 0.35, hop)
    return np.interp(np.arange(music.shape[1]), np.arange(len(sm)) * hop + hop / 2, 10 ** (sm / 20))


def transient_shaper(x, amount=0.5, fast=0.0008, slow=0.03, maxg=1.8):
    """boost attacks: gain = (fast envelope / slow envelope)^amount"""
    e = np.abs(x).max(0)
    g = np.clip((onepole(e, fast) / (onepole(e, slow) + 1e-5)) ** amount, 1.0, maxg)
    return x * onepole(g, 0.0006)


def choke_curve(t, name=''):
    """the band stops dead after the 13.78 SLAP (until the 14.0 blizzard), the 20.32
    hand SLAM (celesta back for the 20.95 TING, the rest at the 21.25 grab), the
    51.5 CLAP and the 55.5 THWAP; only reverb tails (and the fx bus) survive.
    The splash tail also dips just before the 36.0 cut so the tunnel lands clean."""
    slap, blz = cue('slap', 13.78), cue('blizzard', 14.0)
    sl = cue('slam', 20.32)
    back = cue('ting', 20.95) if name == 'cel' else cue('grab', 21.25)   # TING, then the band
    pts = [(0.0, 1.0)]
    for a, b, c, d in ((slap + 0.035, slap + 0.07, blz - 0.004, 0.0), (sl + 0.03, sl + 0.08, back - 0.004, 0.0),
                       (35.84, 35.93, 35.995, 0.6),
                       (51.64, 51.84, 51.995, 0.0), (55.62, 55.8, 55.995, 0.0)):
        pts += [(a, 1.0), (b, d), (c, d), (c + 0.004, 1.0)]
    return keys(t, pts + [(DUR, 1.0)]) ** 2


def compress(x, thr_db=-20.0, ratio=2.5, att=0.010, rel=0.15, hop=48, knee=6.0):
    pw = np.convolve(block_power(x, hop), np.ones(10) / 10, mode='same')
    over = 10 * np.log10(pw + 1e-12) - thr_db
    s = 1.0 / ratio - 1.0
    gr = np.where(over <= -knee / 2, 0.0,
                  np.where(over >= knee / 2, over * s, s * (over + knee / 2) ** 2 / (2 * knee)))
    sm = smooth_ar(gr, att, rel, hop)
    return x * np.interp(np.arange(x.shape[1]), np.arange(len(sm)) * hop + hop / 2, 10 ** (sm / 20))


def true_peak(x):
    up = signal.resample_poly(x, 4, 1, axis=1)
    return float(max(np.max(np.abs(up)), np.max(np.abs(x))))


def limiter(x, ceil_db=CEIL_DBTP, hop=32, rel=0.08, att=0.0015, look=2):
    """lookahead true-peak limiter (4x oversampled detection, block-rate gain
    with backward attack ramp; gain never exceeds what each block needs)."""
    thr = 10 ** (ceil_db / 20)
    n = x.shape[1]
    up = signal.resample_poly(x, 4, 1, axis=1)
    pk = np.abs(up[:, :4 * n]).max(0).reshape(n, 4).max(1)
    pk = np.maximum(pk, np.abs(x).max(0))
    nb = (n + hop - 1) // hop
    pp = np.zeros(nb * hop)
    pp[:n] = pk
    req = np.minimum(1.0, thr / np.maximum(pp.reshape(nb, hop).max(1), 1e-9))
    m = req.copy()
    for j in [-1] + list(range(1, look + 1)):
        sh = np.ones(nb)
        if j > 0:
            sh[:-j] = req[j:]
        else:
            sh[1:] = req[:-1]
        m = np.minimum(m, sh)
    ar = math.exp(-hop / (rel * SR))
    aa = math.exp(-hop / (att * SR))
    e = np.empty(nb)
    g = 1.0
    ml = m.tolist()
    for k in range(nb):
        g = min(ml[k], 1.0 - (1.0 - g) * ar)
        e[k] = g
    for k in range(nb - 2, -1, -1):
        v = 1.0 - (1.0 - e[k + 1]) * aa
        if v < e[k]:
            e[k] = v
    gs = np.interp(np.arange(n), np.arange(nb) * hop, e)
    y = x * gs
    tp = true_peak(y)
    if tp > thr:
        y *= thr / tp
    return y, float(1.0 - e.min())


_KW = None


def lufs(x):
    """ITU-R BS.1770-4 integrated loudness (48 kHz K-weighting, gated)"""
    y = signal.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285],
                       [1.0, -1.69065929318241, 0.73248077421585], x, axis=1)
    y = signal.lfilter([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621], y, axis=1)
    blk, hop = int(0.4 * SR), int(0.1 * SR)
    cs = np.concatenate([np.zeros((2, 1)), np.cumsum(y ** 2, axis=1)], axis=1)
    starts = np.arange(0, y.shape[1] - blk + 1, hop)
    z = ((cs[:, starts + blk] - cs[:, starts]) / blk).sum(0)
    l = -0.691 + 10 * np.log10(z + 1e-20)
    ok = l > -70
    if not np.any(ok):
        return -99.0, l
    rel = -0.691 + 10 * np.log10(z[ok].mean()) - 10
    ok2 = ok & (l > rel)
    return float(-0.691 + 10 * np.log10(z[ok2].mean())), l


BUS_EQ = {
    'oud': lambda x: lp(peq(peq(hp(x, 65), 235, 3.5, 0.9), 1300, 2.0, 1.4), 8500),
    'pizz': lambda x: lp(peq(hp(x, 60), 320, 3.0, 1.2), 5500),
    'perc': lambda x: transient_shaper(hp(x, 35), 0.5),
    'riq': lambda x: hp(x, 1800),
    'ney': lambda x: peq(hp(x, 180), 2400, 1.5, 1.0),
    'cel': lambda x: hp(x, 300),
    'drone': lambda x: x,
    'pad': lambda x: hp(x, 90),
    'fx': lambda x: hp(x, 80),
    'low': lambda x: lp(hp(x, 40, 4), 400),
    'sfx': lambda x: hp(x, 30),
}


def make_buses():
    return {
        'oud': Bus('oud', 1.65, room=0.22, hall=0.05),
        'pizz': Bus('pizz', 1.6, room=0.25, hall=0.06),
        'perc': Bus('perc', 0.56, room=0.12, hall=0.03),
        'riq': Bus('riq', 0.55, room=0.16, hall=0.05),
        'ney': Bus('ney', 0.24, room=0.28, hall=0.16),
        'cel': Bus('cel', 0.3, room=0.26, hall=0.28),
        'drone': Bus('drone', 0.13, room=0.10, hall=0.08),
        'pad': Bus('pad', 0.32, room=0.25, hall=0.15),
        'fx': Bus('fx', 0.6, room=0.18, hall=0.08),
        'low': Bus('low', 0.45, room=0.04, hall=0.10),
    }


def master(B, sfx_bus, verbose=True):
    t = tt(NS)
    room_mult = keys(t, [(0, 1.0), (35.9, 1.0), (36.2, 1.3), (41.9, 1.3), (42.3, 1.0), (63, 1.0), (65, 1.3)])
    ls = cue('loop', 32.75)
    le = cue('loop_end', ls + 1.6)
    hall_mult = keys(t, [(0, 0.9), (4, 0.45), (13.9, 0.45), (14.05, 1.0), (15.6, 0.5), (16, 0.6), (24, 0.5),
                         (27, 0.35), (ls + 0.1, 0.35), (ls + 0.3, 1.6), (le - 0.2, 1.5), (le + 0.05, 0.35), (35.8, 0.4), (36.2, 1.7),
                         (41.9, 1.6), (42.3, 0.6), (44.2, 0.6), (45.4, 1.2), (46.2, 0.7), (48, 0.6), (52, 0.8), (56, 0.6), (63, 1.0), (65, 1.2)])
    music = np.zeros((2, NS))
    room_in = np.zeros((2, NS))
    hall_in = np.zeros((2, NS))
    stats = {}
    choke = choke_curve(t)
    for name, bus in B.items():
        x = BUS_EQ[name](bus.buf.astype(np.float64)) * bus.gain
        bus.buf = None
        if name == 'cel':
            x *= choke_curve(t, 'cel')
        elif name != 'fx':
            x *= choke
        music += x
        room_in += x * bus.room
        hall_in += x * bus.hall
        if verbose:
            stats[name] = lufs(x)[0]
    sfx = BUS_EQ['sfx'](sfx_bus.buf.astype(np.float64)) * 1.1
    sfx_bus.buf = None
    if verbose:
        stats['sfx'] = lufs(sfx)[0] if np.any(sfx) else -99
        print('  bus loudness (LUFS, pre-master): ' + ', '.join(f'{k} {v:.1f}' for k, v in stats.items()))
    dg = duck_gain(music, sfx)
    music *= dg
    room_in = room_in * (dg * room_mult) + sfx * 0.16
    hall_in = hall_in * (dg * hall_mult) + sfx * 0.05
    wet_r = fdn_reverb(room_in, t60=1.0, damp=0.35)
    wet_h = fdn_reverb(hall_in, t60=2.6, damp=0.45, scale=1.9, pre=0.025)
    mix = music + sfx + 0.55 * wet_r + 0.5 * wet_h
    mix = hp(mix, 28)
    mix = compress(mix, thr_db=-16.0, ratio=1.8, att=0.02, rel=0.18)
    # loudness normalisation + true-peak limiting (iterate to land on target)
    L0, _ = lufs(mix)
    gain = 10 ** ((TARGET_LUFS - L0) / 20)
    for _ in range(4):
        y, gr = limiter(mix * gain)
        L, _ = lufs(y)
        if abs(L - TARGET_LUFS) < 0.15:
            break
        gain *= 10 ** ((TARGET_LUFS - L) / 20)
    # end: let the ring-out settle to silence by 65.0
    k = int(0.5 * SR)
    y[:, NS - k:] *= np.linspace(1, 0, k) ** 1.5
    y[:, :int(0.003 * SR)] *= np.linspace(0, 1, int(0.003 * SR))
    return y, dg


def section_report(y):
    _, l = lufs(y)       # momentary (400 ms) loudness, 100 ms hop
    secs = [(0, 4, 'intro'), (4, 16, 'flourish'), (16, 24, 'rebel card'), (24, 28, 'world unfolds'),
            (28, 36, 'card coaster'), (36, 42, 'tunnel'), (42, 48, 'penrose stairs'), (48, 52, 'landing'),
            (52, 56, 'fold'), (56, 65, 'button')]
    rows = []
    for a, b, name in secs:
        seg = l[int(a * 10):max(int(a * 10) + 1, int(b * 10) - 4)]
        rows.append(f'    {a:>4.0f}-{b:<4.0f} {name:<15s} mean {10 * np.log10(np.mean(10 ** (seg / 10))):6.1f}  '
                    f'max {seg.max():6.1f}  min {seg.min():6.1f} LUFS(M)')
    print('  section momentary loudness:\n' + '\n'.join(rows))


def ffmpeg_check(path):
    if not shutil.which('ffmpeg'):
        return
    try:
        r = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', path, '-af', 'ebur128=peak=true',
                            '-f', 'null', '-'], capture_output=True, text=True, timeout=120)
        txt = r.stderr
        i = txt.rfind('Summary:')
        if i >= 0:
            lines = [ln.strip() for ln in txt[i:].splitlines() if ln.strip()]
            I = next((ln for ln in lines if ln.startswith('I:')), '')
            P = next((ln for ln in lines if ln.startswith('Peak:')), '')
            LRA = next((ln for ln in lines if ln.startswith('LRA:')), '')
            print(f'  ffmpeg ebur128: {I} | true {P} | {LRA}')
    except Exception as exc:          # measurement is informative only
        print(f'  ffmpeg check skipped: {exc}')


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        print('usage: python3 sound.py events.json out.wav')
        return 2
    ev_path, out_path = argv[1], argv[2]
    t0 = time.time()
    events = load_events(ev_path)
    print(f'sound.py: {len(events)} events from {ev_path}')
    build_banks()
    locked = snap_cues(events)
    if locked:
        print('  music cues locked to events: ' + ', '.join(f'{k}@{v}' for k, v in locked.items()))
    B = make_buses()
    render_score(B)
    t1 = time.time()
    sfx_bus = Bus('sfx')
    used = render_sfx(events, sfx_bus)
    t2 = time.time()
    print(f'  score rendered in {t1 - t0:.1f}s, sfx in {t2 - t1:.1f}s  ({", ".join(f"{k}x{v}" for k, v in sorted(used.items()))})')
    y, dg = master(B, sfx_bus)
    assert y.shape == (2, NS)
    d = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(d, exist_ok=True)
    sf.write(out_path, y.T.astype(np.float64), SR, subtype='PCM_24')
    L, _ = lufs(y)
    tp = true_peak(y)
    print(f'  wrote {out_path}: {NS / SR:.3f} s, {SR} Hz, 24-bit stereo')
    print(f'  integrated {L:.2f} LUFS, true peak {20 * np.log10(tp):.2f} dBTP, '
          f'max duck {20 * np.log10(dg.min()):.1f} dB  [{time.time() - t0:.1f}s total]')
    section_report(y)
    ffmpeg_check(out_path)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
