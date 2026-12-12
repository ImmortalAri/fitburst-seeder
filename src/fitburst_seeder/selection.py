"""Count statistically resolved temporal peaks in an approximately aligned cutout."""
import numpy as np
from scipy.signal import convolve, find_peaks
from scipy.signal.windows import gaussian
from scipy.stats import t

ALPHA = 0.01
FWHM = np.sqrt(8 * np.log(2))


def has_valley(slope, left, right, threshold):
    """A significant fall must precede a significant rise between the peaks."""
    between = slope[min(left, right):max(left, right)]
    down = np.flatnonzero(between <= -threshold)
    up = np.flatnonzero(between >= threshold)
    return bool(down.size and up.size and down[0] < up[-1])


def select(profile, offpulse):
    """Return the chosen smoothed profile, peak indices and an audit record.

    Use an unweighted column mean before calling this function. The Student
    bounds assume independent stationary Gaussian time samples at zero baseline.
    """
    y = np.array(profile, dtype=float, copy=True)
    lo, hi = offpulse
    m = hi - lo
    n = len(y) - m
    noise = np.sqrt(np.mean(y[lo:hi]**2))
    if n <= 0 or not np.isfinite(noise) or noise <= 0:
        raise ValueError("Need a search interval and nonzero off-pulse profile RMS")
    # Replace the known blank region by its expectation only during detection.
    # The random denominator is now independent of every filtered numerator.
    y[lo:hi] = 0.
    scales = [0]
    width = 1
    while FWHM * width <= n:
        scales.append(width)
        width *= 2

    # At most L heights or L-1 adjacent differences on each scale.
    threshold = t.isf(ALPHA / (len(y) * len(scales)), m)
    record = dict(method="automatic", alpha=ALPHA, rms=float(noise),
                  height_rms=float(threshold), slope_rms=float(threshold), scales=[])
    best = (-1, 0.)
    for width in scales:
        kernel = gaussian(2*len(y)-1, width) if width else np.ones(1)
        kernel /= kernel.sum()
        smooth = convolve(y, kernel, mode="same")
        z = smooth / (noise * np.linalg.norm(kernel))
        # Adjacent smoothed samples share noise. Difference the kernel too.
        diff_kernel = np.diff(kernel, prepend=0., append=0.)
        slope = np.diff(smooth) / (noise * np.linalg.norm(diff_kernel))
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
