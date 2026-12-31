# Acoustic Information Flow Simulator

Interactive companion to Mike Chen's Pioneer Research Program paper, *"Acoustic
Information Flow and Critical Transitions in Ecological Communication
Networks"* (supervised by Prof. Andy Haas, July 2026).

## What this is, honestly

This is a **from-scratch reimplementation** of the paper's published equations
(Sections 2-4, Eq. 1-9, Table 3.1) built for an interactive front-end - it is
**not** the original simulation code used to produce the paper's results.
Built with AI-assisted development tools for the interface; the physics
equations, all constants, and the validation below are Mike's own work,
checked against the paper directly.

## What's exact vs. what's simplified

**Exact, taken directly from the paper:**
- Spherical spreading, atmospheric absorption, ground effect, vegetation
  attenuation (Eq. 1-5), including the Fricke upper-bound constraint
- Effective noise combination, SNR, and the logistic communication-probability
  model (Eq. 6-9), including the exact constants (SNRth=6dB, k=0.8, G=0.0015,
  Fricke bound=0.08 dB/m, mean propagation height=2.0m)
- The two formal treatment frequencies and their exact atmospheric absorption
  coefficients (1500 Hz: 7.052 dB/km, 5000 Hz: 33.779 dB/km) - the frequency
  control is restricted to these two values rather than interpolating an
  untested ISO 9613-1 curve for other frequencies
- The binary edge criterion (P >= 0.5, equivalently SNR >= 6dB) and the
  alarm-propagation mechanic (probabilistic hop-by-hop spread from a random
  source, bounded by a max step count)

**Simplified for interactive speed - flagged explicitly, not hidden:**
- The paper generates a spatially-correlated forest via a nested 1m-resolution
  grid over a 200x200m habitat (a fixed random seed produces the vegetation
  layout, and higher densities add cells while preserving lower-density
  layouts). This app instead samples a per-bird-pair "path-averaged LAD" from
  the same N(1.5, 0.2²) distribution the paper uses for vegetated cells,
  scaled by the density slider. This preserves the paper's LAD distribution
  and the monotonic density-to-attenuation relationship, but is **not** the
  literal spatial grid.
- The critical-transition sweep (Tab 3) uses far fewer network realizations
  per noise level (10-30, user-adjustable) than the paper's formal 50 - for
  interactive response time, not scientific rigor. Treat those curves as
  illustrative, not a reproduction of the paper's confidence intervals.

## Validation performed (2026-08-25)

Ran the app's network simulation at the paper's exact formal-experiment
parameters (SL=75dB, N=40 birds, both frequencies, all three densities) and
compared the resulting critical noise threshold (Nc) to the paper's reported
range of 36.85-38.92 dB (Table/Fig. 5.4):

| Frequency | Density | This app's Nc | Paper's range |
|---|---|---|---|
| 1500 Hz | 0.20 | ~36.0 dB | 36.85-38.92 dB |
| 1500 Hz | 0.40 | ~35.4 dB | 36.85-38.92 dB |
| 1500 Hz | 0.60 | ~35.4 dB | 36.85-38.92 dB |
| 5000 Hz | 0.20 | ~34.8 dB | 36.85-38.92 dB |
| 5000 Hz | 0.40 | ~33.7 dB | 36.85-38.92 dB |
| 5000 Hz | 0.60 | ~33.0 dB | 36.85-38.92 dB |

**Result: within 2-4 dB of the paper's reported values, with the correct
qualitative trends** - 5000 Hz is consistently more fragile (lower Nc) than
1500 Hz at every density, matching the paper's finding that high-frequency
communication is systematically more vulnerable. The absolute gap is most
likely explained by the LAD-field simplification above (random per-pair
sampling vs. the paper's real spatial grid, which creates correlated
vegetation exposure between nearby bird pairs that this app's simulation
doesn't capture).

**This means:** the tool correctly demonstrates the paper's central finding
(a real critical transition, with frequency and density effects in the right
direction) but should not be presented as numerically reproducing the paper's
exact thresholds. If tighter fidelity matters before this goes into an
application, the natural next step is porting the actual spatial grid
generator from the original simulation code, not just re-tuning constants.

## Tab 4 - SoundScape (added 2026-10-10)

Tabs 1-3 are a slider-driven simulation. Tab 4 is different: it displays
**real recorded data**, not a simulation - 2 speakers x 2 fixed phrases x 4
actual Shanghai locations (one quiet baseline, three real noisy
environments), processed with the same SNR/logistic equations (Eq. 6-9)
from the Pioneer paper, applied to measured Shanghainese audio instead of
synthetic bird calls. The images it displays are pre-computed (not
recalculated live) from `Research/SoundScape/process_recordings.py` and live
in `soundscape_assets/` next to this app - **that folder must be pushed to
the repo along with `app.py`, or Tab 4 will show broken images.**

If the SoundScape recordings/analysis are ever updated, regenerate the
images from `Research/SoundScape/` and re-copy the relevant PNGs into
`soundscape_assets/` here before redeploying.

## Tab 5 - Quiet screen (added 2026-12-24, local draft)

A design prediction, not a measurement and not part of the paper. Tests whether
rows of evenly spaced poles beside a road could bring traffic noise back below
the flock's tipping point. `screen_wave_sim.py` writes `screen_curves.json`
(about 20 s); the app only reads the JSON, so **push both with `app.py`**. On a
grid twice as fine, the 4-row result changes by up to about 3 dB.

## Running it

```
pip install -r requirements.txt
streamlit run app.py
```

## Deploying it publicly (free)

1. Push this folder (including `soundscape_assets/`) to a public GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in, and point
   it at the repo / `app.py`.
3. It deploys to a public URL in a few minutes - that's the link to put in
   application materials.

## Before using this anywhere in an application

Mike should be able to explain, in his own words, every equation on Tab 1
and why the LAD simplification above doesn't change the paper's conclusions
- that's the actual bar, not being able to write this code from scratch.
