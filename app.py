# -*- coding: utf-8 -*-
"""
Acoustic Information Flow Simulator
Interactive companion to: "Acoustic Information Flow and Critical Transitions
in Ecological Communication Networks" (Mike Chen, Pioneer Research Program,
supervised by Prof. Andy Haas, July 2026).

The first three tabs adapt the Pioneer paper. SoundScape and Quiet Screen extend it.
"""

import json
from pathlib import Path

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import streamlit as st

# ---------------------------------------------------------------------------
# Physics engine -- Section 2 of the paper, Eq. (1)-(9)
# ---------------------------------------------------------------------------

R0 = 1.0            # reference distance, m (Eq. 1)
G_VEG = 0.0015       # vegetation absorption coefficient (Eq. 4)
A_FRICKE_RATE = 0.08 # Fricke empirical upper bound, dB/m (Table 3.1)
H_M = 2.0            # mean propagation height, m (Table 3.1)
SNR_TH = 6.0         # communication threshold, dB (Eq. 9, Table 3.1)
K_LOGISTIC = 0.8     # logistic steepness (Eq. 9, Table 3.1)

# Atmospheric absorption coefficients for the two formal treatment
# frequencies (Table 3.1). The paper only reports these two; the app
# restricts the frequency control to these two values rather than
# interpolating an untested ISO 9613-1 curve.
ALPHA_BY_FREQ = {1500: 7.052, 5000: 33.779}  # dB/km


def spherical_spreading(r):
    """Eq. (1)"""
    return 20 * np.log10(np.maximum(r, R0) / R0)


def atmospheric_absorption(r, freq_hz):
    """Eq. (2)"""
    alpha = ALPHA_BY_FREQ[freq_hz]
    return (alpha / 1000.0) * r


def ground_effect(d, h_m=H_M):
    """Eq. (3). Paper's alternative ISO 9613-2 formulation."""
    d = np.maximum(d, 1e-6)
    return 4.8 - (2 * h_m / d) * (17 + 300 / d)


def vegetation_attenuation(r, freq_hz, lad):
    """Eq. (4) constrained by Eq. (2.1) -- the Fricke empirical upper bound."""
    inside = 1 - (1.0 / 8.0) * G_VEG * lad * r * np.sqrt(freq_hz)
    inside = np.clip(inside, 1e-6, None)  # keep log domain valid
    a_wy = -10 * np.log10(inside)
    a_fricke = A_FRICKE_RATE * r
    return np.minimum(a_wy, a_fricke)


def total_attenuation(r, freq_hz, lad):
    """Eq. (5)"""
    return (
        spherical_spreading(r)
        + atmospheric_absorption(r, freq_hz)
        + ground_effect(r)
        + vegetation_attenuation(r, freq_hz, lad)
    )


def received_level(sl, r, freq_hz, lad):
    """Eq. (6)"""
    return sl - total_attenuation(r, freq_hz, lad)


def effective_noise(n_bg, n_anth):
    """Eq. (7) -- energy-domain sum, not a direct dB sum."""
    return 10 * np.log10(10 ** (n_bg / 10) + 10 ** (n_anth / 10))


def snr(rl, n_eff):
    """Eq. (8)"""
    return rl - n_eff


def communication_probability(snr_value, snr_th=SNR_TH, k=K_LOGISTIC):
    """Eq. (9)"""
    return 1.0 / (1.0 + np.exp(-k * (snr_value - snr_th)))


# ---------------------------------------------------------------------------
# Section 3 -- population-level network simulation
# ---------------------------------------------------------------------------

HABITAT_SIZE = 200.0  # m, Table 3.1


def sample_lad_field(n_birds, density, rng, mean=1.5, sd=0.2):
    """
    Approximates the paper's spatial LAD field (Sec 3.2) with a per-pair
    path-averaged LAD sampled from the same N(1.5, 0.2^2) distribution used
    for vegetated cells, scaled by the forest-density parameter. This is a
    simplification of the paper's actual grid-based nested forest generator
    (full 1m-resolution raytracing through a 200x200 grid), made for
    interactive speed -- it preserves the paper's LAD distribution and the
    monotonic density -> attenuation relationship, but is not a literal
    reimplementation of the spatial grid. Flag this clearly if used publicly.
    """
    base = rng.normal(mean, sd, size=(n_birds, n_birds))
    base = np.clip(base, 0, None)
    return base * density  # density in [0, 1], matches paper's rho_tree levels


def build_network(n_birds, sl, freq_hz, density, n_bg, n_anth, rng, habitat=HABITAT_SIZE):
    """Builds one network realization: positions, pairwise SNR/P, edges (Sec 3.3)."""
    pos = rng.uniform(0, habitat, size=(n_birds, 2))
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(dist, np.inf)  # no self-links

    lad = sample_lad_field(n_birds, density, rng)
    rl = received_level(sl, dist, freq_hz, lad)
    n_eff = effective_noise(n_bg, n_anth)
    snr_matrix = snr(rl, n_eff)
    prob_matrix = communication_probability(snr_matrix)

    g = nx.Graph()
    g.add_nodes_from(range(n_birds))
    for i in range(n_birds):
        for j in range(i + 1, n_birds):
            p = prob_matrix[i, j]
            if p >= 0.5:  # Eq. (2.2) binary criterion
                g.add_edge(i, j, weight=p)
    return g, pos, prob_matrix


def largest_connected_component_fraction(g):
    """Eq. (4.1)"""
    if g.number_of_nodes() == 0:
        return 0.0
    largest = max(nx.connected_components(g), key=len)
    return len(largest) / g.number_of_nodes()


def run_alarm_propagation(g, prob_matrix, rng, max_steps=30):
    """Sec 3.4: one alarm-propagation run from a random source."""
    n = g.number_of_nodes()
    if n == 0:
        return 0.0, []
    source = rng.integers(0, n)
    informed = {source}
    frontier = {source}
    history = [set(informed)]
    for _ in range(max_steps):
        new_informed = set()
        for node in frontier:
            for neighbor in g.neighbors(node):
                if neighbor in informed:
                    continue
                p = prob_matrix[node, neighbor]
                if rng.random() < p:
                    new_informed.add(neighbor)
        if not new_informed:
            break
        informed |= new_informed
        frontier = new_informed
        history.append(set(informed))
    return len(informed) / n, history


def alarm_coverage_avg(g, prob_matrix, rng, n_runs=10, max_steps=30):
    """Sec 3.4: average alarm coverage over n_runs independent propagations."""
    coverages = [run_alarm_propagation(g, prob_matrix, rng, max_steps)[0] for _ in range(n_runs)]
    return float(np.mean(coverages))


# ---------------------------------------------------------------------------
# Quiet screen (Tab 5) -- an extension, NOT part of the paper
# ---------------------------------------------------------------------------

C_SOUND = 343.0        # m/s
MODEL_SPACING = 0.023  # m, rod spacing in screen_wave_sim.py
ROAD_OFFSET = 10.0     # m, road centreline to habitat edge
ROAD_HEIGHT = 0.5      # m, assumed height of the traffic noise source
SCREEN_CURVES = json.loads((Path(__file__).parent / "screen_curves.json").read_text())


def cut_through(freq_hz, spacing_m, curve):
    """
    dB blocked by the rods in a 1/3-octave band around freq_hz, from the
    pre-computed wave simulation scaled to this spacing. None if the band falls
    outside the simulated range.
    """
    f = np.array(SCREEN_CURVES["freq_hz"]) * MODEL_SPACING / spacing_m
    band = np.linspace(freq_hz * 2 ** (-1 / 6), freq_hz * 2 ** (1 / 6), 25)
    if band[0] < f[0] or band[-1] > f[-1]:
        return None
    cut = np.interp(band, f, SCREEN_CURVES["cut_db"][curve])
    return float(-10 * np.log10(np.mean(10 ** (-cut / 10))))


def cut_over_top(freq_hz, height_m, x):
    """Maekawa's barrier formula: dB lost by sound bending over the top."""
    to_top = np.hypot(ROAD_OFFSET, height_m - ROAD_HEIGHT)
    from_top = np.hypot(x, height_m - H_M)
    direct = np.hypot(ROAD_OFFSET + x, H_M - ROAD_HEIGHT)
    n = 2 * (to_top + from_top - direct) * freq_hz / C_SOUND
    return 10 * np.log10(3 + 20 * n)


def total_cut(through, over):
    """Energy sum of the two paths: through the rods and over the top."""
    return -10 * np.log10(10 ** (-through / 10) + 10 ** (-over / 10))


def roadside_network(n_birds, freq_hz, density, n_bg, road_db, through, height_m, rng):
    """
    Same Eq. 1-9 chain, but traffic noise now depends on where the listener is:
    a road (line source, -3 dB per doubling of distance) runs along x = 0.
    through=None means no screen.
    """
    pos = rng.uniform(0, HABITAT_SIZE, size=(n_birds, 2))
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(dist, np.inf)
    rl = received_level(75, dist, freq_hz, sample_lad_field(n_birds, density, rng))
    traffic = road_db - 10 * np.log10((pos[:, 0] + ROAD_OFFSET) / ROAD_OFFSET)
    if through is not None:
        traffic = traffic - total_cut(through, cut_over_top(freq_hz, height_m, pos[:, 0]))
    prob = communication_probability(snr(rl, effective_noise(n_bg, traffic)[None, :]))
    two_way = np.minimum(prob, prob.T)  # linked only if each bird can hear the other
    g = nx.Graph()
    g.add_nodes_from(range(n_birds))
    g.add_edges_from((i, j) for i in range(n_birds) for j in range(i + 1, n_birds) if two_way[i, j] >= 0.5)
    return g, pos, prob


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def noise_help(label_prefix="Roughly"):
    return (
        f"{label_prefix}: 20-30 dB is a quiet library, 40-50 dB is a quiet street, "
        "60 dB is normal conversation, 70-80 dB is city traffic, 90+ dB is a lawnmower "
        "or motorcycle up close."
    )


@st.cache_data(show_spinner=False)
def noise_sweep(count, level, frequency, density, repeats):
    levels = np.arange(20, 61, 2)
    results = []
    for idx, noise in enumerate(levels):
        samples = []
        for k in range(repeats):
            rng = np.random.default_rng(1000 + idx * 100 + k)
            graph, _, probability = build_network(count, level, frequency, density, noise, 0, rng)
            samples.append((largest_connected_component_fraction(graph),
                            alarm_coverage_avg(graph, probability, rng, n_runs=5)))
        results.append(np.mean(samples, axis=0))
    return levels, np.array(results).T


st.set_page_config(page_title="Mike Chen | Computational acoustics", layout="wide")
st.title("Computational physics of acoustic communication")
st.caption("Mike Chen  /  Pioneer research and subsequent projects")
st.markdown(
    "In my Pioneer research, I modeled how a single bird’s call passes through a forest. "
    "As background noise rose, a small change in what individual birds could hear sometimes divided "
    "a connected flock into isolated groups."
)
st.markdown(
    "The first three tabs follow a warning from **two birds** to a **flock**. "
    "**SoundScape** applies the same model to recordings of Shanghainese. "
    "**Quiet Screen** tests a proposed way to reduce traffic noise near bird habitats."
)
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Two birds", "Flock warnings", "Tipping point", "SoundScape", "Quiet Screen",
])

with tab1:
    st.subheader("A single call across a forest")
    st.write("A call fades as it travels. The model compares the sound reaching the second bird with the noise around it.")
    col_controls, col_output = st.columns([1, 2])

    with col_controls:
        sl = st.slider("Call level at 1 m (dB)", 40, 100, 75, help=noise_help())
        r = st.slider("Distance between birds (m)", 1, 200, 60)
        freq = st.radio("Pitch of the call", [1500, 5000], format_func=lambda f: "Lower-pitched (1500 Hz)" if f == 1500 else "Higher-pitched (5000 Hz)")
        density = st.slider("Forest density", 0.0, 1.0, 0.40, 0.05, format="%.2f", help="0 = open field, 1 = dense forest")
        n_bg = st.slider("Natural background noise (dB)", 0, 60, 30, help=noise_help())
        n_anth = st.slider("Human activity noise (dB)", 0, 60, 0, help=noise_help())

    lad_val = 1.5 * density  # mean LAD scaled by density, for the single-link view
    sph = spherical_spreading(np.array([r]))[0]
    atm = atmospheric_absorption(np.array([r]), freq)[0]
    grd = ground_effect(np.array([r]))[0]
    veg = vegetation_attenuation(np.array([r]), freq, lad_val)[0]
    rl = sl - (sph + atm + grd + veg)
    n_eff = effective_noise(n_bg, n_anth)
    snr_val = rl - n_eff
    p_comm = communication_probability(snr_val)

    with col_output:
        relation = "above" if snr_val >= 0 else "below"
        st.markdown(f"At **{r} m**, the call is **{abs(snr_val):.1f} dB {relation}** the background noise. "
                    f"The model gives it a **{p_comm:.0%}** chance of being heard.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Signal strength", f"{rl:.1f} dB", help="How loud the call is by the time it reaches the other bird")
        c2.metric("Background noise", f"{n_eff:.1f} dB", help="Natural + extra noise combined")
        c3.metric("Signal vs. noise", f"{snr_val:.1f} dB", delta=f"{snr_val - SNR_TH:+.1f} dB vs. midpoint")
        c4.metric("Hearing probability", f"{int(round(p_comm*100))}%")

        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.bar(["Distance", "Air", "Ground", "Trees & leaves"], [sph, atm, grd, veg], color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
        ax.set_ylabel("Sound lost (dB)")
        ax.set_title("Sound loss along the path")
        st.pyplot(fig)
        plt.close(fig)

        snr_range = np.linspace(-15, 20, 200)
        p_range = communication_probability(snr_range)
        fig2, ax2 = plt.subplots(figsize=(6, 3.2))
        ax2.plot(snr_range, p_range, label="Chance of being heard")
        ax2.axvline(SNR_TH, color="gray", linestyle="--", label="50% probability")
        ax2.scatter([snr_val], [p_comm], color="red", zorder=5, label="Your current setting")
        ax2.set_xlabel("Signal vs. noise (dB) - higher is clearer")
        ax2.set_ylabel("Chance the call is heard")
        ax2.legend()
        st.pyplot(fig2)
        plt.close(fig2)

        with st.expander("Sound propagation and hearing probability"):
            st.write("The model accounts for spreading, air absorption, ground effects and vegetation. "
                     "An empirical cap limits the loss attributed to foliage over long distances. "
                     "In equations 8–9 of the paper, a call 6 dB above background has a 50% chance of being heard. "
                     "This midpoint is a modeling assumption. Individual birds may respond differently.")

with tab2:
    st.subheader("How a warning spreads")
    st.write("Each dot represents a bird. A line joins a pair when the estimated chance of hearing a call reaches 50%. "
             "A warning can travel along several links, but any individual call can go unheard.")
    col_controls2, col_output2 = st.columns([1, 2])

    with col_controls2:
        n_birds = st.slider("Number of birds", 10, 60, 40)
        sl2 = st.slider("Call level at 1 m (dB)", 40, 100, 75, key="sl2", help=noise_help())
        freq2 = st.radio("Pitch of the call", [1500, 5000], format_func=lambda f: "Lower-pitched (1500 Hz)" if f == 1500 else "Higher-pitched (5000 Hz)", key="freq2")
        density2 = st.slider("Forest density", 0.0, 1.0, 0.40, 0.05, key="density2", help="0 = open field, 1 = dense forest")
        n_bg2 = st.slider("Background noise (dB)", 0, 60, 30, key="nbg2", help=noise_help())
        n_anth2 = st.slider("Human activity noise (dB)", 0, 60, 0, key="nanth2", help=noise_help())
        seed = st.number_input("Flock layout and trial seed", min_value=0, value=42, step=1,
                               help="A different seed creates a new layout and warning trial.")
    rng2 = np.random.default_rng(int(seed))
    g, pos, prob_matrix = build_network(n_birds, sl2, freq2, density2, n_bg2, n_anth2, rng2)
    lcc = largest_connected_component_fraction(g)

    with col_output2:
        coverage, history = run_alarm_propagation(g, prob_matrix, np.random.default_rng(int(seed) + 1))
        st.markdown(f"**{len(history[-1])} of {n_birds} birds** received the warning in this trial, including the first bird.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Links between birds", g.number_of_edges())
        c2.metric("Largest group", f"{lcc:.0%}")
        c3.metric("Warning reach", f"{coverage:.0%}")

        fig3, ax3 = plt.subplots(figsize=(6, 6))
        for (i, j) in g.edges():
            ax3.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]], color="lightgray", linewidth=0.6, zorder=1)
        ax3.scatter(pos[:, 0], pos[:, 1], c=["#007560" if k in history[-1] else "#93a4b5"
                     for k in range(n_birds)], s=55, zorder=2)
        source = next(iter(history[0]))
        ax3.scatter(*pos[source], marker="*", c="#ffb945", edgecolor="#28465c", s=220, zorder=3)
        ax3.set_xlabel("Distance (m)")
        ax3.set_ylabel("Distance (m)")
        ax3.set_xlim(0, HABITAT_SIZE)
        ax3.set_ylim(0, HABITAT_SIZE)
        ax3.set_title("Star = first bird     Green = warned     Gray = unreached", fontsize=10)
        st.pyplot(fig3)
        plt.close(fig3)
        with st.expander("Network assumptions"):
            st.write("The largest group includes birds connected directly or through others. "
                     "The alarm starts at one randomly selected bird and spreads for up to 30 steps. "
                     "The warning can reach fewer birds than the size of the largest group if calls fail "
                     "or if the first bird belongs to a smaller group.")

with tab3:
    st.subheader("When a flock loses contact")
    st.write("The two curves measure different things. One tracks the largest group that could exchange calls. "
             "The other tracks how many birds actually receive a warning in the simulation.")
    col_controls3, sweep_output = st.columns([1, 2])
    with col_controls3:
        n_birds3 = st.slider("Number of birds", 10, 60, 40, key="n3")
        sl3 = st.slider("Call level at 1 m (dB)", 40, 100, 75, key="sl3", help=noise_help())
        freq3 = st.radio("Pitch of the call", [1500, 5000], format_func=lambda f: "Lower-pitched (1500 Hz)" if f == 1500 else "Higher-pitched (5000 Hz)", key="freq3")
        density3 = st.slider("Forest density", 0.0, 1.0, 0.40, 0.05, key="density3", help="0 = open field, 1 = dense forest")
        n_realizations = st.slider("Flocks per noise level", 3, 30, 10, help="Higher = smoother, more reliable curve, but slower")
    with sweep_output:
        with st.spinner("Comparing 21 noise levels…"):
            noise_levels, (lcc_arr, cov_arr) = noise_sweep(n_birds3, sl3, freq3, density3, n_realizations)
        crossings = np.flatnonzero(lcc_arr <= .5)
        if not len(crossings):
            st.write("The largest group averaged more than half the flock throughout the tested range.")
        elif crossings[0] == 0:
            st.write("Even at the lowest noise level tested, the largest group averaged half the flock or less.")
        else:
            st.markdown(f"At **{noise_levels[crossings[0]]} dB**, the largest group first averaged half the flock or less.")
        fig4, ax4 = plt.subplots(figsize=(7, 4))
        ax4.plot(noise_levels, lcc_arr*100, "o-", color="#315976", label="Largest connected group")
        ax4.plot(noise_levels, cov_arr*100, "s-", color="#b64a21", label="Warning reach")
        ax4.axhline(50, color="gray", linestyle=":", linewidth=1)
        ax4.set(xlabel="Background noise (dB)", ylabel="Share of flock (%)", ylim=(-3,104))
        ax4.legend(fontsize=9)
        st.pyplot(fig4)
        plt.close(fig4)
        st.caption(f"Each point averages {n_realizations} simulated flocks, with five warning trials per flock.")
        with st.expander("How to interpret the midpoint"):
            st.write("This display checks noise levels 2 dB apart and reports the first sampled level at or below 50% connectivity. "
                     "The paper used curve fitting and repeated sampling to estimate the transition. "
                     "This faster calculation uses simplified vegetation and fewer trials, so its midpoint can differ.")

with tab4:
    st.subheader("SoundScape · Shanghainese in city noise")
    st.write("I applied the signal-to-noise model from my Pioneer paper to my own dialect. "
             "Two speakers recorded two phrases at four Shanghai locations, giving 16 recordings. "
             "For both speakers and both phrases, speech stood out most clearly above the background in the park.")
    SS_LOCATIONS = ["公园（安静）", "静安寺", "肇嘉浜路", "美罗城1楼"]
    SS_LOCATION_LABELS = {
        "公园（安静）": "Quiet park (baseline)",
        "静安寺": "Jing'an Temple",
        "肇嘉浜路": "Zhaojiabang Rd (street)",
        "美罗城1楼": "Metro City, 1F",
    }
    ASSETS = str(Path(__file__).parent / "soundscape_assets") + "/"

    col_s, col_p = st.columns(2)
    with col_s:
        ss_speaker = st.radio("Speaker", ["男", "女"], format_func=lambda s: "Speaker 1 (male)" if s == "男" else "Speaker 2 (female)")
    with col_p:
        ss_phrase = st.radio("Phrase", ["1", "2"], format_func=lambda p: f"Phrase {p}")

    speaker_label = "Speaker 1 (male)" if ss_speaker == "男" else "Speaker 2 (female)"
    st.markdown(f"#### Across all 4 locations - {speaker_label}, Phrase {ss_phrase}")
    st.image(f"{ASSETS}crosslocation_{ss_speaker}{ss_phrase}_summary.png")
    st.caption("The dashed line marks the bird model’s 6 dB reference. The recordings measure sound levels. "
               "A listener study would be needed to establish which words people understood.")
    st.markdown("#### Individual recording")
    ss_location = st.selectbox("Location", SS_LOCATIONS, format_func=lambda l: SS_LOCATION_LABELS[l])
    ss_label = f"{ss_location}_{ss_speaker}{ss_phrase}"

    col_terrain, col_snr = st.columns(2)
    with col_terrain:
        st.markdown("**Sound intensity over time and frequency**")
        st.image(f"{ASSETS}{ss_label}_terrain_preview.png")
    with col_snr:
        st.markdown("**Signal-to-noise ratio and modeled probability**")
        st.image(f"{ASSETS}{ss_label}_snr_probability.png")

    with st.expander("Recording method and limitations"):
        st.write("Each clip includes a background interval and the spoken phrase. Comparing them within the same clip "
                 "reduces the effect of differences in microphone gain. The signal-to-noise ratio comes from the recordings. "
                 "The probability curve uses the bird model’s parameters and has yet to be calibrated for Shanghainese.")
        st.write("A follow-up study could ask native speakers to transcribe phrases at different noise levels "
                 "and compare their responses with the model’s predictions.")


def screen_comparison(before, after, cut, frequency, rows, random_layout):
    """Schematic geometry. Only the bars and printed numbers encode predictions."""
    from matplotlib.patches import Arc, Circle, FancyBboxPatch, Polygon, Rectangle
    fig, ax = plt.subplots(figsize=(11, 4.1), dpi=140)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 110), ylim=(0, 41), aspect="equal")
    ax.axis("off")
    ink, muted, green, orange = "#163348", "#476277", "#007560", "#bf501f"
    def label(x,y,s,size=10,color=ink,weight="normal",ha="left"):
        ax.text(x,y,s,fontsize=size,color=color,weight=weight,va="center",ha=ha)
    label(3,37.6,"TRAFFIC",9,muted,"bold")
    label(25,37.6,"SOUND PATH",9,muted,"bold")
    label(52,37.6,"BIRD CALL",9,muted,"bold")
    label(72,37.6,"SHARE OF FLOCK WARNED",9,muted,"bold")
    for screened, y, percent in [(False,27.8,before),(True,12.8,after)]:
        tone = green if screened else muted
        ax.add_patch(FancyBboxPatch((1.5,y-6.8),107,13.6,boxstyle="round,pad=0,rounding_size=1.3",
                                    fc="#edf7f3" if screened else "#f2f5f8",ec="none"))
        ax.add_patch(Rectangle((3,y-2),10,2.6,color=ink))
        ax.add_patch(Polygon([(4,y+.6),(6,y+2.6),(10,y+2.6),(12,y+.6)],color=ink))
        ax.add_patch(Polygon([(5.5,y+.6),(6.5,y+2),(9.5,y+2),(10.9,y+.6)],color="#b1d6dd"))
        for x in (5,11):
            ax.add_patch(Circle((x,y-2),1.15,color=ink))
            ax.add_patch(Circle((x,y-2),.5,color="white"))
        for x in (15,18,21,24):
            ax.add_patch(Arc((x-7,y),14,14,theta1=-31,theta2=31,color=orange,lw=1.9))
        if screened:
            rng = np.random.default_rng(21)
            for x in np.linspace(28,35,4 if random_layout else rows):
                for dy in (-3,-1,1,3):
                    j,k = rng.uniform(-.45,.45,2) if random_layout else (0,0)
                    ax.add_patch(Circle((x+j,y+dy+k),.56,fc="#91c8a5",ec=green,lw=.9))
        for x in ([39,42,45,48] if screened else range(27,49,3)):
            ax.add_patch(Arc((x-7,y),14,14,theta1=-31,theta2=31,color=orange,lw=1.9,
                             alpha=float(np.clip(10**(-cut/20),.16,1)) if screened else 1))
        for x,sign in [(54,1),(65,-1)]:
            ax.add_patch(Circle((x,y),1.5,color=ink))
            ax.add_patch(Circle((x+sign,y+1.25),.94,color=ink))
            ax.add_patch(Circle((x+sign*1.2,y+1.5),.16,color="white"))
            ax.add_patch(Polygon([(x+sign*1.8,y+1.5),(x+sign*2.6,y+1.1),(x+sign*1.8,y+.9)],color=orange))
            ax.add_patch(Polygon([(x,y),(x-sign*3,y+.1),(x-sign,y-1)],color=ink))
        for r in (1,1.9,2.8):
            ax.add_patch(Arc((57,y+1),2*r,2*r,theta1=-42,theta2=42,lw=1.5,color=green))
        name = ("Random poles" if random_layout else "Sonic crystal") if screened else "No screen"
        label(72,y+2.1,name,11,ink,"bold")
        label(106,y+2.1,f"{percent:.0f}%",14,tone,"bold","right")
        for width,c in [(34,"#d5e1e5"),(.34*percent,tone)]:
            ax.add_patch(Rectangle((72,y-2.8),width,1.65,fc=c))
    label(2,3,f"Traffic noise at 50 m in the {frequency:,} Hz band",10,muted)
    label(107,3,f"{abs(cut):.1f} dB " + ("lower" if cut>=0 else "higher") + " with poles",11,ink,"bold","right")
    return fig


# ---- Tab 5: quiet screen (extension of the paper) ----
with tab5:
    st.subheader("Quiet Screen · Modeling wave scattering")
    st.markdown("Road noise can mask a bird’s warning. The proposed screen places rows of bamboo poles between the road "
                "and the birds. At certain frequencies, reflections from the rows reinforce one another, so less traffic noise "
                "reaches the flock. This repeating arrangement is called a **sonic crystal**.")
    st.caption("Simulation only. The proposed bamboo screen has yet to be tested physically.")
    comparison = st.container()
    with st.expander("Reference results · Comparing layouts"):
        st.markdown("""| Layout | Share of the flock warned |
|---|---:|
| No screen | 10% |
| Random poles | 29% |
| Four evenly spaced rows | 82% |""")
        st.write("These fixed results compare the same 30 simulated flocks of 40 birds at 1,500 Hz. "
                 "The regular and random designs use the same number of poles per equivalent area. "
                 "The difference suggests that the pattern matters, even when the amount of material is unchanged.")
        st.caption("Reference settings · 11.5 cm spacing · 2.5 m height · 50 dB traffic in the call band · forest density 0.40")
    st.markdown("#### Interactive model")
    col_controls5, col_output5 = st.columns([1, 2])
    col_controls5, col_output5 = st.columns([1, 2])
    with col_controls5:
        freq5 = st.radio("Target frequency", [1500, 5000], format_func=lambda f: "Lower-pitched (1500 Hz)" if f == 1500 else "Higher-pitched (5000 Hz)", key="freq5")
        layout5 = st.radio("Pole layout", ["Evenly spaced", "Random (comparison)"], key="layout5")
        if layout5 == "Evenly spaced":
            rows5 = st.select_slider("Rows of poles", [2, 3, 4, 6], value=4, key="rows5")
        else:
            rows5 = 4
        # Keep the full one-third-octave band within the precomputed frequency range.
        valid = [i / 2 for i in range(5, 41) if cut_through(freq5, i / 200, "regular_4") is not None]
        spacing5 = st.slider("Pole spacing (cm)" if layout5 == "Evenly spaced" else "Equivalent spacing (cm)",
                             valid[0], valid[-1], 11.5 if freq5 == 1500 else 3.5, 0.5, key=f"spacing5_{freq5}")
        st.caption("Available spacings depend on the call frequency. Pole diameter scales with spacing.")
        height5 = st.slider("Screen height (m)", 2.0, 4.0, 2.5, 0.25, key="height5")
        road5 = st.slider("Traffic noise at the forest edge, in the call's band (dB)", 35, 70, 50, key="road5")
        density5 = st.slider("Forest density", 0.0, 1.0, 0.40, 0.05, key="density5")
        runs5 = st.slider("Simulations to average", 10, 60, 30, 10, key="runs5")

        if layout5 != "Evenly spaced":
            st.caption("Random layouts use the equivalent of four rows. Spacing sets the scale. The curve averages three layouts in dB.")
    curve5 = f"regular_{rows5}" if layout5 == "Evenly spaced" else "random_mean"
    through5 = cut_through(freq5, spacing5 / 100, curve5)

    with col_output5:
        st.caption(f"Pole diameter: {spacing5 * 1.5 / 2.3:.1f} cm (kept in proportion to the spacing).")
        if through5 is None:
            comparison.warning("The simulation data do not cover this frequency band.")
        else:
            res = {"without": [], "with": []}
            for k in range(runs5):
                for label, thr in (("without", None), ("with", through5)):
                    rng5 = np.random.default_rng(5000 + k)  # same birds with and without
                    g5, _, prob5 = roadside_network(40, freq5, density5, 30, road5, thr, height5, rng5)
                    res[label].append((largest_connected_component_fraction(g5), alarm_coverage_avg(g5, prob5, rng5)))
            before, after = (100 * np.mean(res[k], axis=0) for k in ("without", "with"))
            cut_mid = total_cut(through5, cut_over_top(freq5, height5, 50.0))
            with comparison:
                figure = screen_comparison(before[1], after[1], cut_mid, freq5, rows5, layout5 != "Evenly spaced")
                st.pyplot(figure)
                plt.close(figure)
                st.caption(f"Illustration, not to scale. Orange waves represent traffic noise. Green waves represent the same bird call in both scenes. "
                           f"Bars show predicted warning reach across {runs5} simulated flocks. The screen affects a narrow band of traffic noise.")
            c1, c2, c3 = st.columns(3)
            c1.metric("Traffic reduction at 50 m", f"{cut_mid:.1f} dB", help="Through the poles and over the top, combined")
            c2.metric("Largest group", f"{after[0]:.0f}%", delta=f"{after[0] - before[0]:+.0f} points vs. no screen ({before[0]:.0f}%)")
            c3.metric("Warning reach", f"{after[1]:.0f}%", delta=f"{after[1] - before[1]:+.0f} points vs. no screen ({before[1]:.0f}%)")

            st.caption(f"Means across {runs5} simulated flocks of 40 birds. Largest group counts birds connected by two-way links. "
                       "Warning reach counts birds informed within 30 steps. Traffic reduction applies only to the selected call band.")
        f_full = np.array(SCREEN_CURVES["freq_hz"]) * 2.3 / spacing5
        fig5, ax5 = plt.subplots(figsize=(7, 3.6))
        ax5.plot(f_full, SCREEN_CURVES["cut_db"][curve5], label="Regular array" if layout5 == "Evenly spaced" else "Random array")
        if layout5 != "Evenly spaced" or rows5 == 4:
            other = "regular_4" if layout5 != "Evenly spaced" else "random_mean"
            ax5.plot(f_full, SCREEN_CURVES["cut_db"][other], ":", color="#bd7400",
                     label="Regular, four rows" if other == "regular_4" else "Random, four-row equivalent")
        ax5.axvspan(freq5 * 2**(-1/6), freq5 * 2**(1/6), color="red", alpha=0.07)
        ax5.plot(f_full, cut_over_top(f_full, height5, 50.0), "--", color="gray", label="Limit: sound bending over the top")
        ax5.axvline(freq5, color="red", linewidth=1, label="Bird call")
        ax5.set_xlabel("Frequency (Hz)")
        ax5.set_ylabel("Attenuation (dB)")
        ax5.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2)
        fig5.subplots_adjust(bottom=0.32)
        st.pyplot(fig5)
        plt.close(fig5)
        st.caption("The shaded band covers the call. The solid curve shows attenuation through the poles alone. The 50 m value includes sound bending over the top. "
                   "This can limit the benefit.")

    st.markdown("#### Research notes")
    with st.expander("Numerical method"):
        st.write("The Pioneer paper assumed a direct sound path. Here a wave simulation estimates transmission through the poles. "
                 "The flock model accounts for sound bending over the top, then recalculates the signal-to-noise ratio at each bird.")
        st.markdown(
            "The finite-difference time-domain method updates air velocity and pressure on a grid at successive time steps. "
            "A virtual microphone behind the array records the transmitted pulse. Comparing its spectrum with a no-screen run "
            "gives the reduction in each frequency band. The app reads these precomputed curves and runs the flock model when you change the settings."
        )
        st.latex(r"f_{\mathrm{B}} \approx \frac{c}{2a}")
        st.write("For head-on sound at 343 m/s, a centre spacing of 11.5 cm gives a first estimate of 1,490 Hz. "
                 "The predicted attenuation depends on the full wave simulation. The spacing slider also scales cylinder diameter.")
    with st.expander("Proposed experimental validation"):
        st.markdown(
            "At one-fifth scale, the 11.5 cm spacing becomes **2.3 cm** and the 1,500 Hz target becomes **7,500 Hz**. "
            "Keep the speaker and microphone fixed and repeat a frequency sweep with no screen, "
            "four regular rows and the same number of randomly arranged rods.\n\n"
            "Compare the frequency and depth of the measured dip in transmitted sound with the simulation. "
            "Use the measured band reduction to rerun the flock model. This would test the acoustics of a scale model. "
            "Whether wild birds respond as predicted would remain an open question."
        )

    with st.expander("Model assumptions and limitations"):
        st.markdown(
            "**Through the poles.** The simulation assumes rigid cylinders, a repeating array extending indefinitely sideways "
            "and a wave arriving head-on. The two-dimensional calculation omits the top edge. Real bamboo and gaps at the sides may change the result.\n\n"
            "**Over the top:** Maekawa's formula, 10 log10(3 + 20N), where N compares the extra path "
            "over the screen with the wavelength. The two paths are added as energy.\n\n"
            "**Into the paper's model:** the cut is subtracted from traffic noise before Eq. 7. The "
            "noise sliders here mean noise *in the call's own frequency band*, because the screen "
            "does not block all traffic noise.\n\n"
            "**Bird response.** The model uses a 6 dB midpoint for hearing probability. Field measurements would be needed "
            "to calibrate this assumption. The roadside simulation requires a link to work in both directions."
        )
