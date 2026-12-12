"""Plot the measured profiles and spectra using the channel weights of the fit."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from .observation import read


@plt.rc_context({"figure.facecolor": "#10141b", "axes.facecolor": "#10141b",
                 "axes.labelcolor": "#f4f7fb", "text.color": "#f4f7fb",
                 "xtick.color": "#f4f7fb", "ytick.color": "#f4f7fb", "font.size": 11.75})
def plot(folder: Path):
    obs = read(folder / "input.npz")
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    p = result["parameters"]
    with np.load(folder / "spectra.npz") as s:
        model, w = s["model"], s["weights"]
    w2 = w**2
    dt = obs.meta["dt_s"] * 1000
    t = 1000 * np.average(obs.aligned_times(), axis=0, weights=w2)
    edges = np.r_[t - dt/2, t[-1] + dt/2]

    # The sum of intensities with inverse-variance weights has RMS ||w||.
    def profile(a):
        return w2 @ a / np.linalg.norm(w)

    data, pred = profile(obs.data), profile(model)
    fig = plt.figure(figsize=(10.5, 8.05))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, .93], hspace=.34,
                            left=.09, right=.97, top=.912, bottom=.105)
    top = grid[0, :].subgridspec(2, 1, height_ratios=[2.5, 1], hspace=.12)
    ax = fig.add_subplot(top[0])
    rx = fig.add_subplot(top[1], sharex=ax)
    for a in (ax, rx):
        a.axhline(0, color="#7a8491", lw=.6)
        a.yaxis.set_major_locator(MaxNLocator(4 if a is ax else 3))
        a.grid(axis="y", color="#343a45", lw=.55)
        a.spines[:].set_visible(False)
        a.set_xlim(edges[0], edges[-1])
    ax.stairs(data, edges, baseline=None, color="white", lw=1.25, zorder=3, label="Data",
              path_effects=[patheffects.withStroke(linewidth=1.68, foreground="#10141b")])
    label = "fitburst preview" if settings["exact_jacobian"] else "fitburst"
    ax.plot(t, pred, lw=3.4, color=plt.cm.viridis(1.), label=label)
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.04),
              borderaxespad=0, handlelength=2., columnspacing=1.3, fontsize=11.5)
    n = len(p["arrival_time"])
    desc = (f"{n} component{'s' if n > 1 else ''}     ΔDM = {p['dm'][0]:+.3g} pc cm⁻³"
            f"     τ({obs.meta['ref_freq']:.5g} MHz) = {1000*p['scattering_timescale'][0]:.3g} ms"
            f"     $\\chi^2_\\nu$ = {result['chi2_reduced']:.4g}")
    ax.set_title(desc, loc="left", fontsize=11, pad=13)
    ax.set_ylabel("Profile (σ)")
    ax.tick_params(bottom=False, labelbottom=False)
    ax.margins(y=.08)
    rx.plot(t, data-pred, color="white", lw=1.18)
    rx.set_ylabel("Residual (σ)")
    rx.set_xlabel("Time (ms)")

    # Group adjacent rows for display. A bin with no good channels stays blank.
    ix = np.linspace(0, len(w), min(96, len(w))+1, dtype=int)
    f_edges = obs.freqs[0] + (obs.freqs[1] - obs.freqs[0]) * (ix - .5)
    norm = np.sqrt(np.add.reduceat(w2, ix[:-1]))
    norm[norm == 0] = np.nan

    def grouped(a):
        return np.add.reduceat(w2[:, None]*a, ix[:-1], axis=0) / norm[:, None]

    a, b = grouped(obs.data), grouped(model)
    vmax = max(4., np.nanmax(b))
    signed = LinearSegmentedColormap.from_list("residual", ["#68c9f0", "#111620", "#ffb65b"])
    center = np.average(t, weights=pred) if pred.sum() > 0 else np.mean(t)
    spread = np.sqrt(np.average((t-center)**2, weights=pred)) if pred.sum() > 0 else np.ptp(t)
    radius = max(8*dt, 3*spread)
    review = (result["issues"] or min(result["intrinsic_fwhm_bins"]) < 1
              or settings["selection"].get("negative_peak"))
    label = "fitburst (review)" if review else "fitburst model"
    panels = [(a, "Observation"), (b, label), (a-b, "Data − model")]
    bottom = grid[1, :].subgridspec(2, 3, height_ratios=[1, .054], hspace=.61, wspace=.11)
    for i, (z, label) in enumerate(panels):
        panel = fig.add_subplot(bottom[0, i])
        cmap, lo, hi = (signed, -4, 4) if i == 2 else (plt.cm.viridis, -2, vmax)
        im = panel.pcolormesh(edges, f_edges, z, cmap=cmap.with_extremes(bad="#66717f"),
                              vmin=lo, vmax=hi)
        panel.set_xlim(max(edges[0], center-radius), min(edges[-1], center+radius))
        panel.set_title(label, fontsize=12.5, pad=8)
        panel.spines[:].set_visible(False)
        panel.xaxis.set_major_locator(MaxNLocator(5))
        if i == 0:
            panel.set_ylabel("Frequency (MHz)")
        else:
            panel.tick_params(left=False, labelleft=False)
        if i == 1:
            panel.set_xlabel("Time (ms)")
        if i:
            bar = fig.add_subplot(bottom[1, :2] if i == 1 else bottom[1, 2])
            cb = fig.colorbar(im, cax=bar, orientation="horizontal")
            cb.outline.set_visible(False)
            cb.ax.tick_params(labelsize=11)
            cb.set_label("Intensity (σ)" if i == 1 else "Residual (σ)")
            cb.locator = MaxNLocator(7 if i == 1 else 5, integer=True)
            cb.update_ticks()
    fig.savefig(folder / "diagnostic.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
