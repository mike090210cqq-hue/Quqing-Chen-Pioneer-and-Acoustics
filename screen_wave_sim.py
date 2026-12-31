"""
2D wave simulation (finite-difference time-domain) of sound passing through a
"quiet screen": rows of rigid vertical rods, plane wave arriving head-on, and an
infinitely wide, infinitely tall screen. No air losses, no gaps at the edges.

    python3 screen_wave_sim.py        -> writes screen_curves.json

Lengths are those of the 1:5 printed model (rod diameter 1.5 cm). app.py scales
the curves: multiplying every length by s divides every frequency by s.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

C, RHO = 343.0, 1.2
RADIUS = 0.0075                      # m
BANDS = np.arange(2000, 12001, 250)  # Hz, band centres


def simulate(rods, width, dx=1e-3, duration=0.010):
    """Energy spectrum of the wave received behind the rods (periodic sideways)."""
    nx, ny = int(round(0.70 / dx)), int(round(width / dx))
    dt = 0.6 * dx / C / np.sqrt(2)
    x, y = np.meshgrid((np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dx, indexing="ij")
    solid = np.zeros((nx, ny), bool)
    for rx, ry in rods:
        dy = np.abs(y - ry)
        dy = np.minimum(dy, width - dy)
        solid |= (x - rx) ** 2 + dy ** 2 < RADIUS ** 2
    open_x = ~(solid[1:] | solid[:-1])
    open_y = ~(solid | np.roll(solid, -1, 1))

    # absorbing layers at both ends
    n = int(round(0.12 / dx))
    s = np.zeros(nx)
    ramp = (np.arange(n) / n) ** 3 * 3e4
    s[-n:], s[:n] = ramp, ramp[::-1]
    damp_p = np.exp(-s * dt)[:, None]
    damp_u = np.exp(-0.5 * (s[1:] + s[:-1]) * dt)[:, None]

    p = np.zeros((nx, ny)); u = np.zeros((nx - 1, ny)); v = np.zeros((nx, ny))
    src, mic = int(round(0.16 / dx)), int(round(0.52 / dx))
    steps = int(duration / dt)
    rec = np.zeros((steps, ny))
    a, b = dt / (RHO * dx), dt * RHO * C ** 2 / dx
    for k in range(steps):
        u = (u - a * (p[1:] - p[:-1])) * damp_u * open_x
        v = (v - a * (np.roll(p, -1, 1) - p)) * open_y
        div = v - np.roll(v, 1, 1)
        div[:-1] += u
        div[1:] -= u
        p = (p - b * div) * damp_p
        t = k * dt - 2.5e-4
        p[src] += dt * 1e6 * np.sin(2 * np.pi * 7000 * t) * np.exp(-(t / 7e-5) ** 2)
        rec[k] = p[mic]
    spec = (np.abs(np.fft.rfft(rec, n=2 ** 17, axis=0)) ** 2).mean(1)
    freq = np.fft.rfftfreq(2 ** 17, dt)
    return np.array([spec[(freq >= f - 125) & (freq < f + 125)].mean() for f in BANDS])


def regular(spacing, rows):
    return [(0.25 + i * spacing, spacing / 2) for i in range(rows)], spacing


def scattered(seed, spacing=0.023, rows=4, cols=10):
    """Same number of rods in the same area, at random non-touching positions."""
    rng, width = np.random.default_rng(seed), cols * spacing
    rods, misses = [], 0
    while len(rods) < rows * cols:
        q = (0.25 + rng.uniform(0, (rows - 1) * spacing), rng.uniform(0, width))
        if all(np.hypot(q[0] - x, min(abs(q[1] - y), width - abs(q[1] - y))) > 0.0155 for x, y in rods):
            rods.append(q)
        else:
            misses += 1
            if misses > 20000:
                rods, misses = [], 0
    return rods, width


def job(args):
    name, rods, width, dx = args
    cut = 10 * np.log10(simulate([], width, dx) / simulate(rods, width, dx))
    return name, [round(float(v), 2) for v in cut]


if __name__ == "__main__":
    jobs = [(f"regular_{r}", *regular(0.023, r), 1e-3) for r in (2, 3, 4, 6)]
    jobs += [("wide_4", *regular(0.030, 4), 1e-3), ("finegrid_4", *regular(0.023, 4), 0.5e-3)]
    jobs += [(f"random_{s}", *scattered(s), 1e-3) for s in (1, 2, 3)]
    with ProcessPoolExecutor(4) as pool:
        curves = dict(pool.map(job, jobs))
    curves["random_mean"] = [round(float(v), 2) for v in
                             np.mean([curves[f"random_{s}"] for s in (1, 2, 3)], 0)]
    json.dump({"freq_hz": BANDS.tolist(), "cut_db": curves}, open("screen_curves.json", "w"))
    for f, *row in zip(BANDS, *[curves[k] for k in ("regular_2", "regular_4", "finegrid_4", "regular_6", "wide_4", "random_mean")]):
        print(f, *row)
