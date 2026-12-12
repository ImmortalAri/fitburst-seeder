# fitburst seeder

[Usage](README.md) · [Input](#input) · [Peaks](#peak-selection) · [Fit](#fit) · [Scattering](#scattering) · [Example](#two-overlapping-pulses)

## Input

The [reader](src/fitburst_seeder/observation.py) expects baseline-subtracted
Stokes I. The pulse should already be roughly aligned across the band.
A residual sweep or a signal confined to a narrow band can hide a peak
in the frequency average.

Prepare a NumPy archive with `numpy.savez` and these five keys.

| Key | Contents |
| --- | --- |
| `data` | Real intensity, shape (channels, samples) |
| `freqs` | Contiguous, uniformly spaced channel centres in MHz, in either order |
| `times` | Increasing sample centres in seconds relative to a common epoch. Use one vector or an array shaped like `data`. |
| `good_freq` | Boolean vector. Keep masked rows to preserve channel spacing. |
| `metadata` | Scalar JSON string made with `json.dumps(metadata)` |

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

Use the actual observation metadata and positive resolutions. See the
[example writer](src/fitburst_seeder/demo.py) for a complete file.

The reader also accepts the [CHIME/FRB Catalog 2 intensity release](https://doi.org/10.11570/25.0066).
It subtracts one epoch from all timestamps and excludes any row with
flagged samples. The solver has one weight per channel.

### Dispersion and clocks

Let $C$ be the DM removed coherently, $I$ the subsequent incoherent
alignment DM and $d$ the fitted residual, all in pc cm⁻³. The total is
$C+I+d$. Write $L(\nu)=K(\nu^{-2}-r^{-2})$ for reference frequency $r$
in MHz. At sub-frequency $\nu$ in channel $k$ centred at $f_k$,
[fitburst](https://github.com/CHIMEFRB/fitburst/blob/11a049f5cb449235810b5bebdbb26e20b6f5790c/fitburst/analysis/model.py#L196-L283)
uses the shape of `times` to predict the arrival.

| Clock | Arrival |
| --- | --- |
| `aligned`, common time vector after alignment | $t_0+(I+d)L(\nu)-I L(f_k)$ |
| `recorded`, original times of retained samples before incoherent shifting | $t_0+(I+d)L(\nu)$ |

Use recorded sample times when integer shifts leave fractional offsets.
For fully coherently dedispersed, aligned power set $I=0$. Putting $C$
in the residual sweep would reintroduce smearing removed upstream.
If the coherent correction is unknown, set `dm_coherent=None` in Python
(`null` in JSON). The fit still measures $d$, and `dm_total` stays null.
You must supply $I$ because it affects the model within each channel.

The dispersion span across a channel is about
$2K\lvert I+d\rvert\Delta\nu/f_k^3$. fitburst averages the model at
sub-bin centres in frequency and time. If the fitted structure approaches
the sample interval or channel delay span, repeat at finer integration
and compare the parameters.

## Peak selection

[selection.py](src/fitburst_seeder/selection.py) searches the unweighted
mean of $G$ good channels. A candidate must rise above the noise.
To declare two peaks, require a significant fall followed by a significant
rise between them. This rejects small ripples on a broad pulse.

With `--offpulse`, set $s$ to the root mean square of the profile in the
$m$ designated columns. Zero these columns only in the detection copy
to separate the noise estimate from the samples being searched.
With `--unit-noise`, set $m=0$ and $s=1/\sqrt{G}$. This assumes independent
channels already scaled to unit off-pulse RMS.

Search $N$ columns at native resolution and after Gaussian smoothing
with standard deviations 1, 2, 4, … samples while the kernel FWHM fits
in $N-m$ samples. Doubling the width samples a range of pulse durations.
Let $S$ count all scales, including the native profile.

```text
c = upper quantile with one-sided probability 0.01 / (N S)
    use Student t with m degrees of freedom, or standard normal for known noise
for each unit-sum kernel h, including the unit impulse:
    f = convolve(profile, h) with zero extension
    z = f / (s × norm(h))
    slope = diff(f) / slope_noise(h)
    visit interior maxima with z >= c outside the noise interval, highest first
    keep a maximum if, between it and every peak retained at this scale,
        a slope <= -c precedes a slope >= c in time
choose the scale with the most peaks
break ties by the highest minimum z among its peaks, then by finer scale
return the retained columns in time order
```

Choosing one scale avoids counting a peak twice. It can miss a narrow
secondary next to a broad pulse. Endpoints cannot be peaks.

### Noise in a difference

Adjacent filtered samples share noise. Let $b$ be the difference of $h$
after padding both ends with zero. For white profile noise the standard
deviation of a filtered difference is $s\lVert b\rVert_2$.

A bright pulse can increase the noise. At each time $j$, estimate the
variance of the mean by $v_j=\mathrm{Var}_k(D_{kj})/G$ using the sample
variance across good channels. Set $v_j=0$ in the blanked interval.
For a difference ending at column $j$ use

$$
\mathrm{slope\_noise}_j^2 =
\max\left(s^2\lVert b\rVert_2^2,\ \sum_i b_i^2 v_{j-i}\right).
$$

The second term propagates the local variances through the same filter.
It can only make a split harder. Real spectral structure contributes to
the across-channel variance and can obscure weak companions.

### What the 1% budget means

Assume independent stationary Gaussian profile noise with zero mean.
For unknown standard deviation $\sigma$, $ms^2/\sigma^2$ has a chi-square
distribution with $m$ degrees of freedom. A filtered noise sample divided
by its estimated standard deviation is Student distributed. Blanking
and finite edges only reduce the numerator variance with the full kernel
norm used here.

- Under pure noise, at least one height must cross the threshold. Summing
  the one-sided probabilities over at most $NS$ trials gives an upper
  bound of 1% per cutout.
- For a single pulse assume the expected filtered profile at each scale
  rises to one mode and then falls. A fall followed by a rise requires a
  wrong-direction step. At each position that direction is fixed by
  the expected mode. The same bound over $(N-1)S$ steps limits splitting.

Neither argument requires independent filters. Time correlations,
a contaminated noise window, signal-dependent noise, interference or
a baseline offset can invalidate the bounds. The local variance check
does not restore a known false-split rate in those cases.

## Fit

[The initializer](src/fitburst_seeder/fitting.py) sets the starting
arrival time to the mean aligned time of each retained column. For
recorded clocks it subtracts $I L(f_k)$ from each time label before
averaging. Set the Gaussian standard deviation to the width at half
prominence divided by $\sqrt{8\ln 2}$. Smoothing, smearing and scattering
can broaden this estimate. Start with zero residual DM and zero scattering.

At each peak let $F_k$ be the intensity in good channel $k$ after the
same blanking and smoothing. Its channel mean $H$ is the filtered peak
height. Set $x_k=\ln(f_k/r)$ and $u_k=x_k-\bar x$. To first order a
power law divided by its band mean is $1+\gamma u_k$. Project $F_k/H$
onto $u_k$ to initialize the spectral index. Then normalize the power
law to the measured height.

$$
\gamma=\frac{\sum_k u_k F_k}{H\sum_k u_k^2},\qquad
a=\log_{10}\left(\frac{H}{G^{-1}\sum_k \exp(\gamma x_k)}\right),\qquad
\beta=0.
$$

This uses negative as well as positive channel samples. The code filters
the projection in time, which gives the same result by linearity. The
slope can be biased by strong curvature, overlapping pulses or a
residual sweep. fitburst varies all three spectral parameters.

A manual count ranks positive peaks by prominence on an inverse-variance
weighted profile and starts with a flat spectrum at each peak height.
For staggered clocks it interpolates onto a common grid for initialization
only. An edited seed skips both searches.

| Seed field | Convention |
| --- | --- |
| `arrival_time`, `burst_width` | Arrival and intrinsic Gaussian σ in seconds, one per component |
| `amplitude`, `spectral_index`, `spectral_running` | $a,\gamma,\beta$ in $10^a\exp(\gamma x+\beta x^2)$, $x=\ln(\nu/r)$, one per component |
| `ref_freq` | Fixed reference $r$ in MHz, repeated per component |
| `dm`, `scattering_timescale` | Shared residual DM and scattering time at $r$ in seconds, each a one-element list |
| `dm_index`, `scattering_index` | Fixed at `[-2.]` and `[-4.]` |

[LSFitter](https://github.com/CHIMEFRB/fitburst/blob/11a049f5cb449235810b5bebdbb26e20b6f5790c/fitburst/analysis/fitter.py#L268-L314)
minimizes the weighted sum of squared residuals over every good pixel.
Each row gets inverse off-pulse mean-square weight, or equal weight
for unit noise. Zeroing columns for peak selection never changes this fit.

The built-in two-point Jacobian (`exact_jacobian=False`) differentiates
the integrated residual. The [analytic width derivative](https://github.com/CHIMEFRB/fitburst/blob/11a049f5cb449235810b5bebdbb26e20b6f5790c/fitburst/routines/derivative.py#L550-L575)
uses a squared mean offset, which generally differs from averaging
derivatives over sub-bins. Upstream uncertainties still use an analytic
Hessian with an approximate fallback. Treat them as provisional.

## Scattering

`--scatter` first fits Gaussians, then fits a common exponential tail
$\tau(\nu)=\tau_r(\nu/r)^{-4}$. A positive scattering time in an edited
seed starts the free fit directly when `--scatter` is omitted.

The second fit starts from the first. A long tail shifts and broadens a
pulse. Compensate by starting the intrinsic pulse earlier and narrower.
The correction depends on where the signal falls in the band.

Let $w_i$ be the absolute fitted Gaussian width of component $i$. The
Gaussian depends only on width squared. `result.json` retains the sign.
Average over good channel centres with weights proportional to this
component's fitted spectrum, $\exp(\gamma_i x_k+\beta_i x_k^2)$.
Write this average as $E_i$. Consider the pulse after removing its
fitted dispersive delay in each channel.

For $q_k=(f_k/r)^{-4}$ the exponential delay in channel $k$ has mean
$\tau_r q_k$ and second raw moment $2\tau_r^2 q_k^2$. Across the band
the delay adds $\tau_r m_i$ to the mean and $\tau_r^2 v_i$ to the
variance, where

$$
m_i=E_i[q],\qquad v_i=2E_i[q^2]-m_i^2.
$$

Choose the largest common starting $\tau_r$ that assigns at most half
of each fitted variance to the tail. This symmetric split for the
limiting component leaves a positive intrinsic width for every pulse.

$$
\tau_r=\min_i \frac{w_i}{\sqrt{2v_i}},\qquad
\sigma_i=\sqrt{w_i^2-\tau_r^2 v_i},\qquad
t_i'=t_i-\tau_r m_i.
$$

With [upstream normalization](https://github.com/CHIMEFRB/fitburst/blob/11a049f5cb449235810b5bebdbb26e20b6f5790c/fitburst/routines/profile.py#L88-L114)
disabled, the continuous areas at $r$ are $\sqrt{2\pi}w_i10^{a_i}$
and $2\tau_r10^{a_i'}$. Preserve area by setting
$a_i'=a_i+\log_{10}(\sqrt{\pi/2}\,w_i/\tau_r)$ and keeping the fitted
spectrum shape. These moment identities precede sampling, finite windows
and fitburst's clipping below $-5\sigma_i$. The variance split only
supplies a starting point. Both widths and scattering remain free.

The optional comparison follows [fitburst, Eq. 11](https://arxiv.org/pdf/2311.05829#page=16).
For $k$ components and $GN$ good pixels the free fit has
$\nu=GN-(5k+2)$ degrees of freedom. The statistic is

$$
F=\frac{\chi^2_{\rm Gaussian}-\chi^2_{\rm free}}{\chi^2_{\rm free}/\nu}.
$$

Use the free fit if the nominal upper tail of $F_{1,\nu}$ is below
0.001, the [Catalog 2 convention](https://arxiv.org/pdf/2601.09399#page=18).
We evaluate the expression with SciPy. The pinned
[fitburst helper](https://github.com/CHIMEFRB/fitburst/blob/11a049f5cb449235810b5bebdbb26e20b6f5790c/fitburst/analysis/stats.py)
uses the second fit for the denominator and the opposite sign for the
improvement when called with the Gaussian first.

Zero scattering lies on a [parameter boundary](https://arxiv.org/abs/astro-ph/0201547).
The nominal probability is a selection convention with no calibrated
false-positive rate here. Very small upper tails can round to zero.
A failed free fit leaves the Gaussian available
for review and the probability unset. Inspect both solutions, especially
when a fitted FWHM is shorter than one sample. Intrinsic width and
scattering can compensate for each other.

## Two overlapping pulses

```sh
seeder demo --case blend --out blend
seeder replay blend/fit
```

1. Open `blend/fit/settings.json`. Under `selection.scales`, trace the
   columns that survived each smoothing scale. Inspect the chosen
   `sigma_bins` and `peaks`.
2. Compare `initial.json` with `result.json`. The peak times and widths
   initialize fitburst. The optimizer can move them, change the spectrum
   and adjust the common residual DM. It keeps the component count fixed.
3. Inspect `diagnostic.png`. Look for a repeatable residual in adjacent
   channels. Check `intrinsic_fwhm_bins` and `issues` before interpreting
   the width.
4. Now open `blend/truth.json`. The example uses two equal pulses one
   intrinsic σ apart. Their sum has one mode. A count based on resolved
   maxima cannot distinguish this pair from a single broad peak.

To try a different starting width, run this in Python from the directory
containing `blend`. Keep the original seed for replay.

```python
import json
from pathlib import Path

p = json.loads(Path("blend/fit/initial.json").read_text())
p["burst_width"][0] *= 0.5
Path("edited.json").write_text(json.dumps(p, indent=2))
```

Run a separate fit and compare the solutions. To change the count,
edit all six per-component lists together.

```sh
seeder fit blend/observation.npz --initial edited.json --offpulse 0 48 --upsample 8 4 --out blend/edited
seeder replay blend/edited
```
