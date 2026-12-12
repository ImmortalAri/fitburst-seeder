# fitburst seeder

[Usage](README.md) · [Input](#input) · [Peak selection](#peak-selection) · [Initial parameters](#initial-parameters) · [Fit](#fit)

## Input

[The reader](src/fitburst_seeder/observation.py) expects baseline-subtracted
Stokes I. The pulse should already be approximately aligned across the band.
The peak finder works on the stored columns. A residual sweep or emission
confined to a narrow band can hide a peak.

A prepared NPZ contains five arrays. Use `numpy.savez` with the following keys.

| Key | Type and units |
| --- | --- |
| `data` | Real intensity, shape (channels, samples) |
| `freqs` | Contiguous, uniformly spaced channel centres in MHz, in either order |
| `times` | Increasing sample centres in seconds relative to a common epoch, either a time vector or an array shaped like the data |
| `good_freq` | Boolean vector, true for usable rows. Retain masked rows to preserve channel spacing |
| `metadata` | Scalar JSON string. Use `json.dumps` on the dictionary below |

```python
from fitburst.backend import general

metadata = dict(
    name=name, history=preprocessing_notes, stokes="I",
    clock="aligned", origin_s=epoch, dt_s=dt, df_mhz=channel_width,
    ref_freq=reference_mhz, baseline_removed=True,
    dm_const=general["constants"]["dispersion"], dm_index=-2.,
    dm_coherent=coherent_dm, dm_incoherent=incoherent_dm,
)
```

Use the actual observing metadata. Both resolutions are positive. The
baseline must already be zero. The [demo](src/fitburst_seeder/demo.py)
shows a complete example, including masked channels.

The alternate reader accepts the public CHIME/FRB Catalog 2 intensity HDF5
schema. It subtracts one common epoch from all timestamps and drops the
weight of any channel with missing samples. The solver uses one weight
per channel.

### Dispersion and sample times

Let $C$ be the DM removed coherently, $I$ the subsequent incoherent
alignment DM and $d$ the residual fitted by fitburst. The total is $C+I+d$
in pc cm⁻³. Write $L(\nu)=K(\nu^{-2}-r^{-2})$, with reference frequency
$r$ in MHz and $K$ from fitburst. Within a channel centred at $f_k$, the
[upstream model](https://github.com/CHIMEFRB/fitburst/blob/11a049f5cb449235810b5bebdbb26e20b6f5790c/fitburst/analysis/model.py#L196-L283)
uses the dimensionality of the time array to determine the arrival at
sub-frequency $\nu$.

| Clock | Predicted arrival |
| --- | --- |
| `aligned`, one common time vector | $t_0+(I+d)L(\nu)-I L(f_k)$ |
| `recorded`, original times of retained samples after coherent correction and before incoherent shifting | $t_0+(I+d)L(\nu)$ |

Keep the recorded clock when integer shifts leave fractional offsets.
For fully coherently dedispersed, aligned power set $I=0$. Including $C$
in the residual sweep would reintroduce smearing that has already been removed.

fitburst averages model values over frequency and time sub-bins. The
dispersion span across a channel is approximately
$2K\lvert I+d\rvert\Delta\nu/f_k^3$. If structure approaches the sample
width or channel delay span, repeat the fit at finer model integration
and compare the fitted parameters.

## Peak selection

[selection.py](src/fitburst_seeder/selection.py) works on the unweighted
mean of good channels. For $N$ columns, let $s$ be the root mean square
of the profile in the $m$ off-pulse columns. In the detection copy only,
replace those columns with zero. This separates the noise estimate from
the samples being searched.

Use the native profile and unit-sum Gaussian kernels of standard deviation
1, 2, 4, … samples while the kernel FWHM fits in $N-m$ samples. Doubling
the width covers a range of durations without choosing a time scale for
each burst. Let $S$ be the number of scales, including the native profile.

```text
c = upper Student t quantile with tail probability 0.01 / (N S) and m degrees of freedom
for each kernel h, including the unit impulse:
    f = convolve(profile, h) with zero extension
    z = f / (s × norm(h))
    slope = diff(f) / (s × norm(diff([0, h, 0])))
    start with no peaks
    visit interior maxima with z >= c outside the noise interval, highest first
    keep each maximum if, between it and every retained peak,
        a slope <= -c precedes a slope >= c in time
choose the scale with the most retained peaks
break ties by the height of the weakest retained peak in z, then by finer scale
return retained columns in time order
```

A single scale avoids counting the same peak at multiple widths. It can
miss a narrow secondary next to a broad pulse. Endpoints cannot be peaks.

### Error bounds

Assume independent, stationary Gaussian profile noise with known zero mean
and unknown standard deviation $\sigma$. Then $ms^2/\sigma^2\sim\chi^2_m$.
The noise standard deviations of a filtered sample and an adjacent
difference are at most $\sigma\lVert h\rVert_2$ and
$\sigma\lVert\Delta h\rVert_2$, respectively. Pad both ends of $h$ by zero
before differencing. This accounts for noise shared by adjacent samples.
Blanking and edges only reduce the variances. Dividing the centred noise
by the estimated scales gives a Student variate or a scaled-down one.

The chosen 1% budget gives two separate bounds per cutout.

- For pure noise, a detection requires a height exceedance. Sum the
  one-sided probabilities over at most $NS$ positions and scales.
- For a single pulse, assume the expected filtered profile at each scale
  is nondecreasing up to a mode and nonincreasing afterwards. Fix one
  such mode, including on a plateau. A fall followed by a rise requires
  a wrong-direction step, either down before the mode or up after it.
  Each of at most $(N-1)S$ steps has one wrong direction. Sum those
  one-sided probabilities to bound the chance of a split.

This argument allows correlated filters. Time-correlated noise,
interference, baseline errors or a contaminated noise interval can
invalidate the bounds.

## Initial parameters

[fitting.py](src/fitburst_seeder/fitting.py) uses the log₁₀ filtered peak height
for amplitude. The starting time is the mean aligned time of the selected
column. For recorded clocks subtract $I L(f_k)$ from each time label
before averaging. The starting Gaussian standard deviation is the width
at half prominence in seconds divided by $\sqrt{8\ln 2}$. Smoothing,
scattering and smearing can broaden this estimate.

Start with a flat spectrum, zero residual DM and zero scattering.
A manual count instead ranks positive peaks by prominence on an
inverse-variance weighted profile. For staggered clocks it interpolates
onto a common grid for initialization only.

An edited seed contains one value per component for `amplitude`, `arrival_time`,
`burst_width`, `spectral_index`, `spectral_running` and `ref_freq`.
Use one-element lists for `dm`, `dm_index`, `scattering_timescale` and
`scattering_index`. All times are in seconds. Keep the reference frequency
and propagation indices fixed.

## Fit

Each Gaussian has five free parameters. Arrival and intrinsic width specify
its time profile. The spectrum is $10^a\exp(\gamma x+\beta x^2)$, where
$x=\ln(\nu/r)$. All components share the residual DM with index −2.

`--scatter` starts a second fit with a common scattering time seeded at the
median fitted width. The exponential tail scales as $(\nu/r)^{-4}$.
A positive scattering time in an edited seed starts directly on this
branch. The user chooses whether to fit scattering.

[LSFitter](https://github.com/CHIMEFRB/fitburst/blob/11a049f5cb449235810b5bebdbb26e20b6f5790c/fitburst/analysis/fitter.py#L268-L314)
minimizes the sum of squared residuals divided by each channel's off-pulse
mean square. Every good pixel enters the fit. The diagnostic profile uses
the same inverse-variance weights. The RMS estimate assumes a zero baseline.

The built-in two-point Jacobian (`exact_jacobian=False`) differentiates the
integrated residual. The [analytic width derivative](https://github.com/CHIMEFRB/fitburst/blob/11a049f5cb449235810b5bebdbb26e20b6f5790c/fitburst/routines/derivative.py#L550-L575)
uses a squared mean offset, which generally differs from averaging the
derivative over sub-bins. Upstream errors still use an analytic Hessian
with an approximate fallback. Treat the reported uncertainties as provisional.

Review nonphysical parameters, widths below the sample resolution and
degeneracy between intrinsic width and scattering. Convergence alone
cannot establish the number of physical components or the significance
of a scattering tail.
