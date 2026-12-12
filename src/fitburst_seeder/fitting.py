"""Initialize resolved peaks automatically and hand the entire fit to fitburst."""
import json
import platform
from contextlib import redirect_stdout
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
from scipy.signal import convolve, find_peaks, peak_widths
from scipy.special import softmax
from scipy.stats import f
from fitburst.analysis.model import SpectrumModeler
from fitburst.analysis.fitter import LSFitter

from .observation import read
from .replay import file_hash
from .selection import FWHM, kernel, select


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def initial_parameters(obs, rms, count, offpulse):
    """Rank positive peaks by prominence when a count is supplied."""
    g = obs.good_freq
    aligned = obs.aligned_times()[g]
    weights = rms[g]**-2
    grid = np.average(aligned, axis=0, weights=weights)
    columns = np.arange(grid.size)
    if obs.times.ndim == 2:
        common = (grid >= aligned[:, 0].max()) & (grid <= aligned[:, -1].min())
        grid, columns = grid[common], columns[common]
        profiles = [np.interp(grid, t, y) for t, y in zip(aligned, obs.data[g])]
    else:
        profiles = obs.data[g]
    profile = np.average(profiles, axis=0, weights=weights)
    peaks, props = find_peaks(profile, prominence=(None, None))
    ranked = peaks[np.argsort(-props["prominences"], kind="stable")]
    # Keep the profile intact for prominence and width, but never seed a
    # component at a column the analyst explicitly designated as noise.
    lo, hi = offpulse if offpulse is not None else (0, 0)
    eligible = (columns < lo) | (columns >= hi)
    chosen = np.sort(ranked[eligible[ranked] & (profile[ranked] > 0)][:count])
    if len(chosen) != count:
        raise ValueError("Too few positive peaks outside the off-pulse interval. Supply --initial.")
    return peak_parameters(obs, grid, profile, chosen)


def automatic_parameters(obs, offpulse):
    """Start one component per resolved peak, with a first-order spectral slope."""
    # Native columns preserve white noise. Only the time labels are aligned.
    rows = obs.data[obs.good_freq]
    freqs = obs.freqs[obs.good_freq]
    mid = (freqs.min() + freqs.max()) / 2
    low = freqs < mid
    # Each band needs at least two good channels to estimate a variance.
    bands = [rows]
    if 2 <= low.sum() <= len(rows) - 2:
        bands.extend([rows[low], rows[~low]])
    means = [a.mean(axis=0) for a in bands]
    variance = [a.var(axis=0, ddof=1) / len(a) for a in bands]
    noise = [1 / np.sqrt(len(a)) for a in bands] if offpulse is None else None
    profile, chosen, record = select(means, offpulse, known_rms=noise, variance=variance)
    record.update(split_mhz=float(mid) if len(bands) > 1 else None,
                  band_channels=[len(a) for a in bands])
    if not len(chosen):
        return None, record
    grid = obs.aligned_times()[obs.good_freq].mean(axis=0)
    # First log-frequency moment at the same smoothing scale as the peaks.
    x = np.log(freqs / obs.meta["ref_freq"])
    u = x - x.mean()
    tilt = (u @ rows) / (u @ u)
    if offpulse is not None:
        tilt[slice(*offpulse)] = 0.
    h = kernel(len(profile), record["sigma_bins"])
    index = convolve(tilt, h, mode="same")[chosen] / profile[chosen]
    gain = np.exp(index[:, None] * x).mean(axis=1)
    return peak_parameters(obs, grid, profile, chosen, index, gain), record


def peak_parameters(obs, grid, profile, chosen, index=None, gain=1.):
    count = len(chosen)
    widths = peak_widths(profile, chosen, rel_height=0.5)[0]
    sigma = widths * obs.meta["dt_s"] / FWHM
    return dict(amplitude=np.log10(profile[chosen] / gain).tolist(), arrival_time=grid[chosen].tolist(),
                burst_width=sigma.tolist(), spectral_index=[0.] * count if index is None else index.tolist(),
                spectral_running=[0.] * count, ref_freq=[obs.meta["ref_freq"]] * count,
                dm=[0.], dm_index=[-2.], scattering_timescale=[0.], scattering_index=[-4.])


def validate_seed(p, count, ref):
    shared = {"dm", "dm_index", "scattering_index", "scattering_timescale"}
    separate = {"amplitude", "arrival_time", "burst_width", "spectral_index",
                "spectral_running", "ref_freq"}
    if set(p) != shared | separate:
        raise ValueError(f"Incorrect seed fields: {set(p) ^ (shared | separate)}")
    for k, v in p.items():
        if (not isinstance(v, list) or len(v) != (1 if k in shared else count)
                or not all(type(x) in (float, int) and np.isfinite(x) for x in v)):
            raise ValueError(f"Invalid parameter list for {k}")
    if p["ref_freq"] != [ref] * count or p["dm_index"] != [-2.] or p["scattering_index"] != [-4.]:
        raise ValueError("Keep the observation's reference and the fixed propagation indices")
    if min(p["burst_width"]) <= 0 or p["scattering_timescale"][0] < 0:
        raise ValueError("Initial widths must be positive and scattering nonnegative")


def scattering_seed(p, freqs):
    """Match area, mean and variance after dedispersion, before sampling."""
    width = np.abs(p["burst_width"])
    ratio = freqs / p["ref_freq"][0]
    x = np.log(ratio)
    spectrum = np.outer(p["spectral_index"], x) + np.outer(p["spectral_running"], x**2)
    weights = softmax(spectrum, axis=1)
    scale = ratio**p["scattering_index"][0]
    # First and second raw moments of an exponential with mean scale are scale and 2 scale².
    mean = weights @ scale
    variance = 2 * (weights @ (scale**2)) - mean**2
    tau = np.min(width / np.sqrt(2*variance))
    return dict(p, scattering_timescale=[float(tau)],
                arrival_time=(np.array(p["arrival_time"]) - tau*mean).tolist(),
                burst_width=np.sqrt(width**2 - tau**2*variance).tolist(),
                amplitude=(np.array(p["amplitude"]) + np.log10(np.sqrt(np.pi/2)*width/tau)).tolist())


def compare(gaussian, scattered):
    """Nominal catalogue F comparison. A failed trial cannot establish zero scattering."""
    if scattered is None or not scattered["valid"]:
        return dict(selected="gaussian", nominal_p=None, reason="Free scattering fit failed")
    improvement = gaussian["chi2"] - scattered["chi2"]
    reduced = scattered["chi2_reduced"]
    p = float(f.sf(improvement / reduced, 1, scattered["dof"])) if reduced > 0 else None
    threshold = .001
    selected = "scattered" if p is not None and p < threshold else "gaussian"
    return dict(selected=selected, nominal_p=p, delta_chi2=improvement, threshold=threshold)


def run(obs, p, config, folder):
    """Run one upstream fit from the supplied seed and save its diagnostics."""
    folder.mkdir(parents=True, exist_ok=False)
    fixed = ["dm_index", "scattering_index"]
    if p["scattering_timescale"] == [0.]:
        fixed.append("scattering_timescale")
    write_json(folder / "initial.json", p)
    obs.save(folder / "input.npz")
    digests = {name: file_hash(folder / name) for name in ("input.npz", "initial.json")}
    write_json(folder / "settings.json", dict(config, fixed=fixed, observation=obs.meta,
                                              replay_sha256=digests))

    model = SpectrumModeler(obs.freqs, obs.times, **config["model"])
    model.update_parameters(p)
    fitter = LSFitter(obs.data, model, obs.good_freq, weighted_fit=config["offpulse"] is not None,
                      weight_range=config["offpulse"])
    log_path = folder / "fitburst.log"
    with log_path.open("w", encoding="utf-8") as log, redirect_stdout(log):
        fitter.fix_parameter(fixed)
        seed = model.compute_model()
        seed_chi2 = np.sum(((obs.data - seed) * fitter.weights[:, None])**2)
        fitter.fit(exact_jacobian=config["exact_jacobian"])
    # Upstream can catch exceptions internally. Never assume a fit was returned.
    if not hasattr(fitter, "results"):
        write_json(folder / "failure.json", {"reason": "No solver result. See fitburst.log."})
        return None
    r = fitter.results
    best = dict(p, **fitter.load_fit_parameters_list(r.x.tolist()))
    model.update_parameters(best)  # last evaluation may be a perturbed point
    predicted = model.compute_model()
    residual = obs.data - predicted
    weighted = residual * fitter.weights[:, None]
    np.testing.assert_allclose(weighted.ravel(), r.fun, rtol=1e-10, atol=1e-12)
    residual[~obs.good_freq] = np.nan
    np.savez_compressed(folder / "spectra.npz", model=predicted, residual=residual,
                        weights=fitter.weights, initial_model=seed)
    coherent = obs.meta["dm_coherent"]
    dm_total = None if coherent is None else coherent + obs.meta["dm_incoherent"] + best["dm"][0]
    issues = []
    if not r.success:
        issues.append("Solver did not converge")
    gaussian = "scattering_timescale" in fixed
    # Upstream's Gaussian depends only on width squared. Preserve its signed solution.
    widths = np.array(best["burst_width"])
    if gaussian:
        widths = np.abs(widths)
    if min(widths) <= 0 or (dm_total is not None and dm_total < 0):
        issues.append("Nonphysical width or total DM")
    if not gaussian and best["scattering_timescale"][0] <= 0:
        issues.append("Free scattering reached the nonpositive Gaussian branch")
    valid = not issues
    stats = fitter.fit_statistics
    errors = stats.get("bestfit_uncertainties")
    if errors is None or not all(np.all(np.isfinite(v)) for v in errors.values()):
        issues.append("No finite upstream uncertainties")
        errors = None
    dof = int(obs.good_freq.sum() * obs.data.shape[1] - len(r.x))
    fwhm_bins = widths * FWHM / obs.meta["dt_s"]
    result = dict(parameters=best, dm_total=dm_total, solver_success=bool(r.success), valid=valid,
                  intrinsic_fwhm_bins=fwhm_bins.tolist(),
                  termination=r.message, nfev=r.nfev, optimality=float(r.optimality),
                  n_good=int(obs.good_freq.sum()), dof=dof, chi2_seed=float(seed_chi2),
                  chi2_null=stats.get("chisq_initial"), chi2=float(2*r.cost),
                  chi2_reduced=float(2*r.cost/dof), issues=issues,
                  unvalidated_fitburst_errors=errors)
    write_json(folder / "result.json", result)
    trial = "Gaussian" if gaussian else "Free scattering"
    print(f"{trial}: components = {len(widths)}, residual DM = {best['dm'][0]:+.6g} pc cm^-3, "
          f"reduced chi-square = {result['chi2_reduced']:.4f}")
    if np.any(fwhm_bins < 1):
        print("Review intrinsic widths: at least one FWHM is shorter than a sample.")
    from .diagnostics import plot
    plot(folder, obs, predicted, fitter.weights, result, config)
    print(f"Saved fit in {folder}")
    if issues:
        print("Review saved fit: " + ", ".join(issues))
    return result


def fit(path, out=None, count=None, offpulse=None, upsample=None, initial=None, scatter=None,
        unit_noise=False, fast=False):
    """Fit one observation. Explicit noise arguments override its noise metadata.

    Return the selected parameters, or None for no detection. With an edited
    seed, fit that model directly unless a comparison is requested.
    """
    path = Path(path)
    out = Path(out) if out is not None else path.with_name(path.stem + "-fit")
    initial = Path(initial) if initial is not None else None
    if scatter is None:
        scatter = initial is None
    if type(fast) is not bool:
        raise ValueError("fast must be a boolean")
    if upsample is None:
        upsample = (8, 4)
    if len(upsample) != 2 or any(type(v) is not int for v in upsample):
        raise ValueError("Expected two integer integration factors")
    if (count is not None and (type(count) is not int or count < 1)) or min(upsample) < 1:
        raise ValueError("Component count and integration factors must be positive integers")
    obs = read(path)
    if offpulse is None and not unit_noise:
        offpulse = obs.meta.get("offpulse")
        unit_noise = obs.meta.get("unit_noise", False)
    if type(unit_noise) is not bool or unit_noise == (offpulse is not None):
        raise ValueError("Specify an off-pulse interval or unit noise in metadata or with "
                         "--offpulse START STOP or --unit-noise")
    rms = obs.validate(offpulse)
    # Keep the saved observation usable on its own, including any noise override.
    obs.meta.update(offpulse=offpulse, unit_noise=unit_noise)
    if initial is not None:
        p = json.loads(initial.read_text(encoding="utf-8-sig"))
        if not isinstance(p, dict) or not isinstance(p.get("arrival_time"), list):
            raise ValueError("Expected a parameter dictionary with an arrival_time list")
        if count is None:
            count = len(p["arrival_time"])
        selection = dict(method="edited", count=count)
    elif count is not None:
        p = initial_parameters(obs, rms, count, offpulse)
        selection = dict(method="manual_count", count=count)
    else:
        p, selection = automatic_parameters(obs, offpulse)
        count = selection["count"]
    dip = selection.get("negative_peak")
    if dip:
        print(f"Check baseline and noise: {dip['height_rms']:.2f} RMS at column {dip['column']} "
              f"with smoothing sigma = {dip['sigma_bins']} samples.")
    # Record the source actually imported, including edits in a local checkout.
    code = {name: file_hash(Path(__file__).with_name(name))
            for name in ("observation.py", "selection.py", "fitting.py")}
    source = dict(source=path.name, sha256=file_hash(path),
                  seeder_sha256=code, python=platform.python_version(),
                  numpy=np.__version__, scipy=distribution("scipy").version,
                  offpulse=offpulse, unit_noise=unit_noise, selection=selection)
    if p is None:
        out.mkdir(parents=True, exist_ok=False)
        obs.save(out / "input.npz")
        write_json(out / "settings.json", dict(source, observation=obs.meta))
        write_json(out / "result.json", dict(status="no_detection", count=0, solver_success=None))
        print(f"No significant peak. fitburst was not run. See {out / 'result.json'}")
        return None
    if count < 1:
        raise ValueError("An edited seed must specify at least one component")
    if obs.good_freq.sum() * obs.data.shape[1] <= 5 * count + 2:
        raise ValueError("Insufficient observations for the requested free parameters")
    validate_seed(p, count, obs.meta["ref_freq"])
    if scatter and p["scattering_timescale"] != [0.]:
        raise ValueError("--scatter expects a Gaussian first stage. Omit it for a direct free-tau fit.")
    model = dict(num_components=count, dm_incoherent=obs.meta["dm_incoherent"],
                 is_dedispersed=True, factor_freq_upsample=upsample[0],
                 factor_time_upsample=upsample[1])
    pkg = distribution("fitburst")
    install = json.loads(pkg.read_text("direct_url.json") or "{}")
    config = dict(source, fitburst=pkg.version,
                  commit=install.get("vcs_info", {}).get("commit_id"),
                  model=model, exact_jacobian=fast)
    if fast:
        print("Fast preview uses fitburst's analytic derivatives. Verify with a standard fit.")
    first = run(obs, p, config, out)
    if first is None:
        raise RuntimeError(f"fitburst returned no solver result. See {out / 'fitburst.log'}")
    if not first["valid"]:
        raise RuntimeError(f"Invalid fit. See {out / 'result.json'}")
    if not scatter:
        return first["parameters"]

    seed = scattering_seed(first["parameters"], obs.freqs[obs.good_freq])
    second = run(obs, seed, config, out / "scattered")
    choice = compare(first, second)
    write_json(out / "choice.json", choice)
    if choice["nominal_p"] is None:
        print("Scattering comparison unavailable. Retaining the Gaussian for review.")
    selected = out / "scattered" if choice["selected"] == "scattered" else out
    print(f"Selected {choice['selected']}: {selected / 'result.json'}")
    print(f"Diagnostic: {selected / 'diagnostic.png'}")
    return (second if choice["selected"] == "scattered" else first)["parameters"]
