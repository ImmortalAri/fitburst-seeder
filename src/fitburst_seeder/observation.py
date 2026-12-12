"""Read already baseline-subtracted Stokes I. Keep channels in their original order."""
from dataclasses import dataclass
import json
from pathlib import Path

import h5py
import numpy as np
from fitburst.backend import general

K = general["constants"]["dispersion"]


@dataclass
class Observation:
    data: np.ndarray
    freqs: np.ndarray
    times: np.ndarray
    good_freq: np.ndarray
    meta: dict

    def save(self, path):
        np.savez_compressed(path, data=self.data, freqs=self.freqs, times=self.times,
                            good_freq=self.good_freq, metadata=json.dumps(self.meta))

    def aligned_times(self):
        """Approximate the zero-residual arrival frame for initialization/display ONLY."""
        if self.times.ndim == 1:
            return np.broadcast_to(self.times, self.data.shape)
        delay = K * self.meta["dm_incoherent"] * (self.freqs**-2 - self.meta["ref_freq"]**-2)
        return self.times - delay[:, None]

    def validate(self, offpulse):
        m = self.meta
        missing = {"name", "history", "clock", "stokes", "baseline_removed", "origin_s",
                   "dt_s", "df_mhz", "ref_freq", "dm_const", "dm_index", "dm_coherent",
                   "dm_incoherent"} - m.keys()
        if missing:
            raise ValueError("Missing observation metadata: " + ", ".join(sorted(missing)))
        if not all(isinstance(m[k], str) and m[k].strip() for k in ("name", "history")):
            raise ValueError("Supply the observation name and preprocessing history")
        nf, nt = self.data.shape
        if self.freqs.shape != (nf,) or self.good_freq.shape != (nf,) or min(nf, nt) < 2:
            raise ValueError("Inconsistent frequency, mask or spectrum dimensions")
        if self.good_freq.dtype != bool or self.good_freq.sum() < 3:
            raise ValueError("Need a boolean mask and at least three channels for a curved spectrum")
        expected = {"aligned": (nt,), "recorded": (nf, nt)}
        if not isinstance(m["clock"], str) or self.times.shape != expected.get(m["clock"]):
            raise ValueError("Clock must match aligned 1D or recorded 2D sample centres")
        if m["dm_const"] != K or m["dm_index"] != -2 or m["stokes"] != "I":
            raise ValueError("Expected fitburst's dispersion law and Stokes I")
        if m["baseline_removed"] is not True:
            raise ValueError("A zero off-pulse baseline is required")
        for key in ("ref_freq", "dt_s", "df_mhz", "dm_incoherent", "origin_s"):
            if type(m[key]) not in (int, float) or not np.isfinite(m[key]):
                raise ValueError(f"Expected a finite number for {key}")
        if min(m["dt_s"], m["df_mhz"], m["ref_freq"]) <= 0:
            raise ValueError("Invalid resolution or reference frequency")
        coherent = m["dm_coherent"]
        if coherent is not None and (type(coherent) not in (float, int)
                                     or not np.isfinite(coherent) or coherent < 0):
            raise ValueError("Invalid coherent correction")
        if np.any(self.freqs <= m["df_mhz"] / 2) or not np.isfinite(self.freqs).all():
            raise ValueError("Nonpositive or nonfinite channel edge")
        step = np.sign(self.freqs[1] - self.freqs[0]) * m["df_mhz"]
        if not step or not np.allclose(np.diff(self.freqs), step, rtol=0,
                                      atol=8 * np.spacing(self.freqs.max())):
            raise ValueError("fitburst requires contiguous, uniform channels, including masked rows")
        # CAT2 stores absolute doubles and a cadence derived from those doubles.
        tol = 4 * np.spacing(max(abs(m["origin_s"]), abs(self.times).max()))
        if (not np.isfinite(self.times).all() or tol >= m["dt_s"]
                or not np.allclose(np.diff(self.times), m["dt_s"], atol=tol, rtol=0)):
            raise ValueError("Nonuniform time samples or insufficient clock precision")
        if not np.isfinite(self.data[self.good_freq]).all():
            raise ValueError("Missing samples on a good channel")
        self.data[~self.good_freq] = 0  # zero weight alone cannot suppress NaNs
        if offpulse is None:
            return self.good_freq.astype(float)
        if (not isinstance(offpulse, (list, tuple)) or len(offpulse) != 2
                or any(type(v) is not int for v in offpulse)):
            raise ValueError("Expected two integer off-pulse column indices")
        lo, hi = offpulse
        if not 0 <= lo < hi <= nt or hi - lo < 2:
            raise ValueError("Supply an off-pulse interval [lo, hi) with at least two samples")
        rms = np.sqrt(np.mean(self.data[:, lo:hi]**2, axis=1))
        if not np.isfinite(rms).all() or not np.all(rms[self.good_freq] > 0):
            raise ValueError("Zero or nonfinite off-pulse RMS on a good channel")
        return rms


def read_catalog2(path):
    """Public Catalog 2 intensity product, not complex voltages or a plotted waterfall."""
    with h5py.File(path, "r") as h:
        a = h.attrs
        if (a["doi"] != "10.11570/25.0066" or not a["is_dedispersed"] or a["stokes"] != "I"
                or h["index_map/freqs"].attrs["unit"] != "MHz" or h["times"].attrs["unit"] != "s"
                or h["index_map/times"].attrs["unit"] != "s"
                or h["data"].attrs["unit"] != "dimensionless"):
            raise ValueError("Expected the dedispersed Catalog 2 intensity release")
        nf, nt = int(a["num_freq"]), int(a["num_time"])
        if (any(h[k].shape != (nf, nt) for k in ("data", "times", "flag"))
                or h["good_freq"].shape != (nf,) or h["index_map/times"].shape != (nt,)
                or h["index_map/freqs"].shape != (nf,)):
            raise ValueError("Inconsistent HDF5 dimensions")
        if (h["data"].dtype.kind != "f" or h["times"].dtype.kind != "f"
                or h["flag"].dtype != bool or h["good_freq"].dtype != bool):
            raise ValueError("Expected real intensity and time, with Boolean masks")
        data = h["data"][:].astype(float)
        good = h["good_freq"][:]
        # LSFitter supports a single weight per channel. Exclude incomplete rows.
        valid = h["flag"][:].all(axis=1)
        t_ref = h["index_map/times"][:]
        origin = float(t_ref[len(t_ref) // 2])
        meta = dict(name=str(a["tns_name"]), event_id=int(a["event_id"]), doi=str(a["doi"]),
                    stokes=str(a["stokes"]), clock="recorded", origin_s=origin,
                    start_time_unix_nano=int(a["start_time_unix_nano"]),
                    dt_s=float(a["res_time"]), df_mhz=float(a["res_freq"]),
                    ref_freq=float(a["ref_freq"]), dm_const=float(a["dm_const"]),
                    dm_index=float(a["dm_index"]), dm_incoherent=float(a["dm_incoherent"]),
                    dm_coherent=0.0, baseline_removed=True,
                    masked_by_release=int((~good).sum()), incomplete_good=int((good & ~valid).sum()),
                    history="Full-series channel mean removed and divided out. Incoherently "
                            "dedispersed and windowed by the release. No flux calibration applied.")
        return Observation(data, h["index_map/freqs"][:], h["times"][:] - origin, good & valid, meta)


def read(path: Path):
    if path.suffix.lower() in (".h5", ".hdf5"):
        return read_catalog2(path)
    with np.load(path, allow_pickle=False) as f:
        missing = {"data", "freqs", "times", "good_freq", "metadata"} - set(f.files)
        if missing:
            raise ValueError("Missing NPZ keys: " + ", ".join(sorted(missing)))
        raw = f["metadata"]
        if raw.ndim or raw.dtype.kind not in "US":
            raise ValueError("Expected metadata as a scalar JSON string")
        meta = json.loads(raw.item())
        if not isinstance(meta, dict):
            raise ValueError("Expected a JSON object in metadata")
        data, freqs, times = f["data"], f["freqs"], f["times"]
        if any(np.iscomplexobj(a) for a in (data, freqs, times)):
            raise ValueError("Complex voltages are unsupported")
        return Observation(np.asarray(data, float), np.asarray(freqs, float),
                           np.asarray(times, float), f["good_freq"], meta)
