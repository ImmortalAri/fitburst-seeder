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

    The first profile supplies the peaks. Additional profiles can support
    the fall and rise between them. They never supply peaks of their own.
    """
    y = np.atleast_2d(np.array(profile, dtype=float, copy=True))
    if (offpulse is None) == (known_rms is None):
        raise ValueError("Specify an off-pulse interval or known profile noise")
    lo, hi = offpulse if offpulse is not None else (0, 0)
    m = hi - lo
    bands, size = y.shape
    noise = (np.sqrt(np.mean(y[:, lo:hi]**2, axis=1)) if known_rms is None
             else np.atleast_1d(known_rms))
    if size <= m or not np.all(np.isfinite(noise) & (noise > 0)):
        raise ValueError("Need a search interval and a positive profile RMS")
    # Replace the known blank region by its expectation only during detection.
    # The random denominator is now independent of every filtered numerator.
    y[:, lo:hi] = 0.
    if variance is not None:
        variance = np.atleast_2d(np.array(variance, dtype=float, copy=True))
        variance[:, lo:hi] = 0.
    scales = [0]
    width = 1
    while FWHM * width <= size - m:
        scales.append(width)
        width *= 2

    # Search heights once, differences once per band at each scale.
    tail = ALPHA / (size * len(scales))
    law = t(m) if known_rms is None else norm
    height = law.isf(tail)
    threshold = law.isf(tail / bands)
    record = dict(method="automatic", alpha=ALPHA, rms=float(noise[0]),
                  band_rms=noise.tolist(), height_rms=float(height),
                  slope_rms=float(threshold), negative_peak=None, scales=[])

    def maxima(z):
        peaks, _ = find_peaks(z, height=height)
        return peaks[(peaks < lo) | (peaks >= hi)]

    best = (-1, 0.)
    for width in scales:
        h = kernel(size, width)
        smooth = np.stack([convolve(row, h, mode="same") for row in y])
        z = smooth[0] / (noise[0] * np.linalg.norm(h))
        # Adjacent smoothed samples share noise. Difference the kernel too.
        diff_kernel = np.diff(h, prepend=0., append=0.)
        slope_sd = noise[:, None] * np.linalg.norm(diff_kernel)
        if variance is not None:
            # A bright pulse can increase the noise. Never lower the null
            # threshold. The first difference ends at sample 1.
            local = np.stack([convolve(v, diff_kernel**2, mode="same")[1:] for v in variance])
            slope_sd = np.sqrt(np.maximum(slope_sd**2, local))
        slopes = np.diff(smooth) / slope_sd
        # A sub-band can support a step only in the full profile's direction.
        sign = np.sign(slopes[0])
        slope = sign * np.max(sign * slopes, axis=0)
        # A significant negative feature calls the noise assumptions into
        # question. Record it without changing the positive peak search.
        dips = maxima(-z)
        if dips.size:
            i = int(dips[np.argmin(z[dips])])
            if record["negative_peak"] is None or z[i] < record["negative_peak"]["height_rms"]:
                record["negative_peak"] = dict(column=i, sigma_bins=width, height_rms=float(z[i]))
        peaks = maxima(z)
        kept = []
        for i in peaks[np.argsort(-z[peaks], kind="stable")]:
            if all(has_valley(slope, i, j, threshold) for j in kept):
                kept.append(int(i))
        # Choose one scale. Break count ties by the smallest height above
        # zero or above a valley separating adjacent retained peaks.
        kept.sort()
        contrast = min(z[kept], default=0.)
        for i, j in zip(kept, kept[1:]):
            valley = z[i:j+1].min()
            contrast = min(contrast, min(z[i], z[j]) - valley)
        record["scales"].append(dict(sigma_bins=width, peaks=kept, contrast_rms=float(contrast)))
        score = (len(kept), contrast)
        if score > best:
            best = score
            chosen = np.array(kept, dtype=int)
            filtered = smooth[0]
            record.update(count=len(kept), sigma_bins=width, peaks=chosen.tolist(),
                          peak_heights_rms=z[chosen].tolist())
    return filtered, chosen, record
