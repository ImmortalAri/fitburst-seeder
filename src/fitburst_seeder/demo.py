"""Generate reproducible synthetic observations with upstream fitburst."""
from pathlib import Path

import numpy as np
from fitburst.analysis.model import SpectrumModeler

from .fitting import fit, write_json
from .observation import K, Observation


def inject(folder, case, *, save_truth=True):
    """Save noisy data and optionally a separate truth record. Times are in seconds."""
    if case == "pair":
        # Opposite spectral slopes put the two peaks in different parts of the band.
        pulses = [(-.05, -.0032, .00045, 6., -22.),
                  (-.20,  .0013, .00068, -9., -28.)]
        tau, label = .00055, "Two scattered pulses"
    elif case == "train":
        # A bright central pulse with weaker neighbours in different sub-bands.
        pulses = [(-.32, -.0056, .00042,  6., -16.),
                  (-.32, -.0032, .00024, -5., -20.),
                  ( .28,  .0000, .00035,  1.,  -6.),
                  (-.23,  .0023, .00030,  8., -25.),
                  (-.42,  .0051, .00048, -8., -22.)]
        tau, label = .00024, "Pulse train"
    elif case == "tail":
        pulses = [(0., -.001, .00055, -.7, -4.)]
        tau, label = .00085, "One scattered pulse"
    elif case == "blend":
        # Two components separated by one intrinsic sigma form a single maximum.
        pulses = [(-.25, -.0004, .0008, 0., -2.),
                  (-.25,  .0004, .0008, 0., -2.)]
        tau, label = 0., "Overlapping pulses"
    else:
        raise ValueError("Choose pair, train, tail or blend")

    keys = ("amplitude", "arrival_time", "burst_width", "spectral_index", "spectral_running")
    truth = dict(zip(keys, map(list, zip(*pulses))))
    truth.update(ref_freq=[600.] * len(pulses), dm=[.076], dm_index=[-2.],
                 scattering_timescale=[tau], scattering_index=[-4.])
    dt = .000128
    times = (np.arange(224) - 112) * dt
    freqs = 410. + np.arange(96)*4.
    model = SpectrumModeler(freqs, times, num_components=len(pulses), is_dedispersed=True,
                            dm_incoherent=0., factor_freq_upsample=16, factor_time_upsample=8)
    model.update_parameters(truth)
    clean = model.compute_model()
    rng = np.random.default_rng(103)
    rms = np.linspace(.10, .20, len(freqs))
    data = clean + rng.normal(size=clean.shape)*rms[:, None]
    good = np.ones(len(freqs), dtype=bool)
    good[[15, 16, 51, 79]] = False
    data[~good] = np.nan
    meta = dict(name=label, stokes="I", clock="aligned", offpulse=[0, 48],
                origin_s=0., dt_s=dt, df_mhz=4., ref_freq=600., dm_coherent=350.,
                dm_incoherent=0., dm_const=K, dm_index=-2., baseline_removed=True,
                history="Simulated aligned power. Independent Gaussian noise. "
                        "fitburst 16 x 8 midpoint quadrature. Four missing channels.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "observation.npz"
    Observation(data, freqs, times, good, meta).save(path)
    if save_truth:
        write_json(folder / "truth.json", truth)
    return path


def make_demo(out="seeder-demo", case="pair", input_only=False):
    """Use the same automatic fit as for an observation supplied by the user."""
    out = Path(out)
    path = inject(out, case, save_truth=not input_only)
    print(f"Observation: {path}")
    if not input_only:
        fit(path, out / "fit")
