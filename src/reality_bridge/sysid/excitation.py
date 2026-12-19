"""Reference trajectories for excitation and held-out evaluation."""
import numpy as np
from scipy.signal import chirp


def _t(T, dt):
    return np.arange(int(round(T / dt))) * dt


def multisine(T, dt, freqs, seed, amp):
    """Sum of sines at `freqs` (Hz) with seeded random phases, scaled by 1/sqrt(len(freqs))."""
    t = _t(T, dt)
    phases = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(freqs))
    s = sum(np.sin(2 * np.pi * f * t + p) for f, p in zip(freqs, phases))
    return amp * s / np.sqrt(len(freqs))


def slow_ramp(T, dt, amp):
    """Naive constant-velocity ramp from 0 to amp."""
    return np.linspace(0.0, amp, len(_t(T, dt)))


def steps(T, dt, amp, period):
    """Held-out step sequence: level alternates +amp/-amp every `period` seconds."""
    t = _t(T, dt)
    return np.where((t // period) % 2 == 0, amp, -amp)


def chirp_ref(T, dt, amp, f0, f1):
    """Held-out linear chirp from f0 to f1 Hz over T seconds."""
    t = _t(T, dt)
    return amp * chirp(t, f0, T, f1, method="linear")
