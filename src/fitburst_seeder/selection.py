"""Count statistically resolved temporal peaks in an approximately aligned cutout."""
import numpy as np
from scipy.signal import convolve, find_peaks
from scipy.signal.windows import gaussian
from scipy.stats import norm, t

ALPHA = 0.01
FWHM = np.sqrt(8 * np.log(2))


def kernel(size, width):
    """Unit-area smoothing kernel. Width zero retains the native samples."""
    h = gaussian(2*size-1, width) if width else np.ones(1)
    return h / h.sum()


def has_valley(slope, left, right, threshold):
    """A significant fall must precede a significant rise between the peaks."""
    between = slope[min(left, right):max(left, right)]
    down = np.flatnonzero(between <= -threshold)
    up = np.flatnonzero(between >= threshold)
    return bool(down.size and up.size and down[0] < up[-1])


def select(profile, offpulse, *, known_rms=None, variance=None):
    """Return the chosen smoothed profile, peak indices and an audit record.

    Use the mean of the good channels. The bounds assume independent
    Gaussian samples with stationary variance and a known zero baseline.
    """
    y = np.array(profile, dtype=float, copy=True)
    if (offpulse is None) == (known_rms is None):
        raise ValueError("Specify an off-pulse interval or known profile noise")
    lo, hi = offpulse if offpulse is not None else (0, 0)
    m = hi - lo
    n = len(y) - m
    noise = np.sqrt(np.mean(y[lo:hi]**2)) if known_rms is None else known_rms
    if n <= 0 or not np.isfinite(noise) or noise <= 0:
        raise ValueError("Need a search interval and a positive profile RMS")
    # Replace the known blank region by its expectation only during detection.
    # The random denominator is now independent of every filtered numerator.
    y[lo:hi] = 0.
    if variance is not None:
        variance = np.array(variance, dtype=float, copy=True)
        variance[lo:hi] = 0.
    scales = [0]
    width = 1
    while FWHM * width <= n:
        scales.append(width)
        width *= 2

    # At most L heights or L-1 adjacent differences on each scale.
    tail = ALPHA / (len(y) * len(scales))
    threshold = t.isf(tail, m) if known_rms is None else norm.isf(tail)
    record = dict(method="automatic", alpha=ALPHA, rms=float(noise),
                  height_rms=float(threshold), slope_rms=float(threshold), scales=[])
    best = (-1, 0.)
    for width in scales:
        h = kernel(len(y), width)
        smooth = convolve(y, h, mode="same")
        z = smooth / (noise * np.linalg.norm(h))
        # Adjacent smoothed samples share noise. Difference the kernel too.
        diff_kernel = np.diff(h, prepend=0., append=0.)
        slope_sd = noise * np.linalg.norm(diff_kernel)
        if variance is not None:
            # A bright pulse can increase the noise. Never lower the null
            # threshold. The first difference ends at sample 1.
            local = convolve(variance, diff_kernel**2, mode="same")[1:]
            slope_sd = np.sqrt(np.maximum(slope_sd**2, local))
        slope = np.diff(smooth) / slope_sd
        peaks, _ = find_peaks(z, height=threshold)
        peaks = peaks[(peaks < lo) | (peaks >= hi)]
        kept = []
        for i in peaks[np.argsort(-z[peaks])]:
            if all(has_valley(slope, i, j, threshold) for j in kept):
                kept.append(int(i))
        record["scales"].append(dict(sigma_bins=width, peaks=sorted(kept)))
        # Use one scale, so no pulse is counted again at a different width.
        score = (len(kept), min(z[kept], default=0.))
        if score > best:
            best = score
            chosen = np.array(sorted(kept), dtype=int)
            filtered = smooth
            record.update(count=len(kept), sigma_bins=width, peaks=chosen.tolist(),
                          peak_heights_rms=z[chosen].tolist())
    return filtered, chosen, record
