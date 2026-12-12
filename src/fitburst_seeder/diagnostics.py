"""Static review plot. No plotted binning or scaling enters a fit."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from .observation import read


def plot(folder: Path):
    obs = read(folder / "input.npz")
    m = obs.meta
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    p = result["parameters"]
    with np.load(folder / "spectra.npz") as s:
        model, seed, w = s["model"], s["initial_model"], s["weights"]
    g = obs.good_freq
    w2 = w**2
    dt = m["dt_s"] * 1000
    t = 1000 * np.average(obs.aligned_times(), axis=0, weights=w2)
    edges = np.r_[t - dt/2, t[-1] + dt/2]

    # Express each summed sample in units of its predicted off-pulse RMS.
    def profile(a):
        return w2 @ a / np.linalg.norm(w)

    data, pred, start = map(profile, (obs.data, model, seed))
    navy, teal, orange = "#172f4c", "#007b79", "#bb4d14"
    fig = plt.figure(figsize=(12, 8), facecolor="white")
    grid = fig.add_gridspec(3, 3, height_ratios=[1.15, .55, 2.25], hspace=.42,
                            wspace=.21, left=.08, right=.97, top=.86, bottom=.11)
    ax = fig.add_subplot(grid[0, :2])
    rx = fig.add_subplot(grid[1, :2], sharex=ax)
    info = fig.add_subplot(grid[:2, 2])
    info.axis("off")
    free = "scattering_timescale" not in settings["fixed"]
    n = len(p["arrival_time"])
    title = f"{n} component{'s' if n != 1 else ''}    /    " + (
        "Free scattering" if free else "Gaussian with scattering fixed at zero")
    fig.text(.08, .946, m["name"], fontsize=19, weight="bold", color=navy, parse_math=False)
    fig.text(.08, .904, f"{title}    /    {g.sum():,} of {len(g):,} channels    /    "
             f'{dt:.5g} ms samples    /    {m["df_mhz"]*1000:.6g} kHz channels', color=navy, fontsize=11)
    for a in (ax, rx):
        if settings["offpulse"] is not None:
            lo, hi = settings["offpulse"]
            a.axvspan(edges[lo], edges[hi], color="#daf0ed", zorder=-1)
        a.spines[["top", "right"]].set_visible(False)
        a.set_xlim(edges[0], edges[-1])
        a.axhline(0, color="#bdc9d4", lw=.8)
        a.yaxis.set_major_locator(MaxNLocator(4))
    ax.plot(t, data, color=navy, lw=1.2, label="Data")
    ax.plot(t, start, color=teal, ls="--", lw=1.5, label="Seed")
    ax.plot(t, pred, color=orange, lw=1.8, label="fitburst")
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=9, bbox_to_anchor=(1, 1.23))
    ax.set_ylabel("Profile / RMS")
    ax.tick_params(labelbottom=False)
    rx.fill_between(t, -1, 1, color="#d6dfea", alpha=.5)
    rx.plot(t, data-pred, color=navy, lw=1.0)
    rx.set_ylabel("Residual\n/ RMS")
    note = "unit noise" if settings["offpulse"] is None else "shaded interval used for weights"
    rx.set_xlabel(f"Column time (ms)   ·   {note}")
    widths = np.asarray(p["burst_width"]) * 1000
    if not free:
        widths = np.abs(widths)
    width = f"{widths[0]:.4g}" if n == 1 else f"{min(widths):.4g} – {max(widths):.4g}"
    review = bool(result["issues"]) or min(result["intrinsic_fwhm_bins"]) < 1
    status = "Review required" if review else "Solver converged"
    info.text(0, 1, status, va="top", color=orange if review else teal,
              fontsize=13, weight="bold")
    total = result["dm_total"]
    dm_label = "unknown" if total is None else f"{total:.7g} pc cm$^{{-3}}$"
    info.text(0, .83, f'Total DM     {dm_label}\n'
              f'Residual DM     {p["dm"][0]:+.5g} pc cm$^{{-3}}$\n'
              f'Intrinsic σ     {width} ms\n'
              f'τ     {p["scattering_timescale"][0]*1000:.5g} ms at {m["ref_freq"]:.6g} MHz\n'
              f'Reduced χ²     {result["chi2_reduced"]:.5g}',
              va="top", fontsize=11, linespacing=1.65, color=navy)
    info.text(0, .01, "Conditional on the specified model", color="#52697e", fontsize=9)

    # Use the same detector columns for all three panels. Group in frequency for display.
    ix = np.unique(np.linspace(0, len(g), min(96, len(g))+1, dtype=int))
    df = obs.freqs[1] - obs.freqs[0]
    f_edges = obs.freqs[0] + df * (ix - .5)
    norm = np.sqrt(np.add.reduceat(w2, ix[:-1]))
    norm[norm == 0] = np.nan

    def grouped(a):
        return np.add.reduceat(w2[:, None]*a, ix[:-1], axis=0) / norm[:, None]

    a, b = grouped(obs.data), grouped(model)
    # Zoom for display only, with a margin on each side of the model's time centroid.
    center = np.average(t, weights=pred) if pred.sum() > 0 else np.mean(t)
    spread = np.sqrt(np.average((t-center)**2, weights=pred)) if pred.sum() > 0 else np.ptp(t)
    radius = max(8*dt, 5*spread)
    vmax = max(4., np.nanmax(b))
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#d6dae0")
    for i, (z, label) in enumerate(zip([a, b, a-b], ["Observation", "fitburst model", "Data − model"])):
        panel = fig.add_subplot(grid[2, i])
        lim = 4. if i == 2 else vmax
        im = panel.pcolormesh(edges, f_edges, z, cmap=cmap, vmin=-lim, vmax=lim)
        panel.set_xlim(max(edges[0], center-radius), min(edges[-1], center+radius))
        panel.set_title(label, color=navy, loc="left", fontsize=12, weight="bold")
        panel.set_xlabel("Column time (ms)")
        panel.xaxis.set_major_locator(MaxNLocator(5))
        if i == 0:
            panel.set_ylabel("Frequency (MHz)")
        cb = fig.colorbar(im, ax=panel, orientation="horizontal", aspect=33, pad=.23, fraction=.06)
        cb.ax.tick_params(labelsize=8)
    fig.text(.08, .035, "Colour shows the weighted signal in local RMS units. Grey marks excluded groups. "
             "Column times use the mean aligned clock.", color="#52697e", fontsize=10)
    fig.savefig(folder / "diagnostic.png", dpi=150)
    plt.close(fig)
