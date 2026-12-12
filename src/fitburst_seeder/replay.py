"""Direct replay from saved arrays. This file has no dependencies on the wrapper."""
import hashlib
import json
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from fitburst.analysis.model import SpectrumModeler
from fitburst.analysis.fitter import LSFitter


def file_hash(path):
    """Hash a spectrum without keeping another copy in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def replay(folder):
    folder = Path(folder)
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    if settings.get("selection", {}).get("count") == 0:
        print("No detection. No fitburst optimization to replay for", folder)
        return None
    for name in ("input.npz", "initial.json"):
        if file_hash(folder / name) != settings["replay_sha256"][name]:
            raise ValueError(f"{name} changed since fitting. Start a new fit to use edited inputs.")
    seed = json.loads((folder / "initial.json").read_text(encoding="utf-8"))
    with np.load(folder / "input.npz", allow_pickle=False) as inp:
        data, good = inp["data"], inp["good_freq"]
        model = SpectrumModeler(inp["freqs"], inp["times"], **settings["model"])
    model.update_parameters(seed)
    fit = LSFitter(data, model, good, weighted_fit=settings["offpulse"] is not None,
                   weight_range=settings["offpulse"])
    fit.fix_parameter(settings["fixed"])
    # Upstream emits a blank line per component and model evaluation.
    with redirect_stdout(StringIO()) as log:
        initial = model.compute_model()
        fit.fit(exact_jacobian=settings["exact_jacobian"])
    for line in log.getvalue().splitlines():
        if line.strip():
            print(line)
    if not hasattr(fit, "results") or not fit.results.success:
        raise RuntimeError("Upstream optimization failed")
    fitted = fit.load_fit_parameters_list(fit.results.x.tolist())
    model.update_parameters(fitted)
    spectrum = model.compute_model()

    # Only after fitting, compare against the saved run. Tolerances are numerical,
    # not criteria for deciding whether physical recovery is trustworthy.
    expected = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    for key, value in model.get_parameters_dict().items():
        np.testing.assert_allclose(value, expected["parameters"][key], rtol=1e-7, atol=1e-10)
    chi2 = fit.results.fun @ fit.results.fun
    dof = good.sum() * data.shape[1] - len(fit.results.x)
    np.testing.assert_equal(dof, expected["dof"])
    np.testing.assert_allclose(chi2, expected["chi2"], rtol=1e-10)
    np.testing.assert_allclose(chi2 / dof, expected["chi2_reduced"], rtol=1e-10)
    with np.load(folder / "spectra.npz") as saved:
        np.testing.assert_allclose(initial, saved["initial_model"], rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(fit.weights, saved["weights"], rtol=1e-12)
        np.testing.assert_allclose(spectrum, saved["model"], rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose((data-spectrum)[good], saved["residual"][good],
                                   rtol=1e-7, atol=1e-9)
        print("Maximum absolute model difference", np.max(np.abs(spectrum - saved["model"])))
    print("Direct fitburst replay passed for", folder)
    return fit


if __name__ == "__main__":
    for name in sys.argv[1:]:
        replay(Path(name))
