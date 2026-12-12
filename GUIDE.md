# Using fitburst seeder

[Quick start](README.md) → [Observation format](METHODS.md#input) → [Fitting procedure](METHODS.md#fit)

## One observation

```sh
seeder fit burst.npz
```

To try the same command without your own data, create an unfitted file.

```sh
seeder demo --input-only --out raw
seeder fit raw/observation.npz
```

The input stays unchanged. The output directory is beside it and ends in
`-fit`. Each run needs a new directory. Use `--out` to choose another name.
The same commands work with `python -m fitburst_seeder` in place of `seeder`.
The demo defaults to two scattered pulses. Use `--case train` for
[a brighter central pulse with four neighbours](METHODS.md#a-pulse-train),
`--case tail` for a single scattered pulse or `--case blend` for a
[pair with one maximum](METHODS.md#two-overlapping-pulses).

## Options

| Option | Effect |
| --- | --- |
| `--out DIR` | Write the run to DIR. |
| `--offpulse START STOP` | Estimate noise in signal-free columns, counting from zero and excluding STOP. |
| `--unit-noise` | Use unit off-pulse RMS in every good channel. |
| `--upsample F T` | Integrate over F frequency and T time sub-bins per pixel. The default is 8 and 4. |
| `--components N` | Use N positive peaks ranked by prominence. |
| `--fast` | Preview the fit with fitburst's analytic Jacobian. |
| `--initial FILE` | Use a complete edited copy of `initial.json`. |
| `--no-scatter` | Skip the second fit. |
| `--scatter` | Compare both models. This is the default unless you supply an edited seed. |

An explicit noise option overrides the file. The saved `input.npz`
includes the noise convention used in the fit. If the original has no
noise information, supply the convention appropriate to the observation.
The program cannot tell which part of a cutout is free of emission.

The default integration grid is the one used in the example. Test finer
sampling for narrow features or large dispersion delays within a channel.
For instance, double both factors and compare the fitted widths, DM and
scattering time.

```sh
seeder fit burst.npz --upsample 16 8 --out finer
```

A narrow pulse can lie between integration points. Its fitted amplitude
can then increase as its width shrinks. A nearly unchanged reduced χ²
does not establish a reliable width.

### Fast preview

```sh
seeder fit burst.npz --fast --out preview
seeder fit burst.npz --out standard
```

The Python option is `fast=True`. Both commands use the same peak search,
samples, weights, integration grid and scattering comparison. The preview
changes [how fitburst computes derivatives](METHODS.md#fit). This can
change the solution, especially for narrow pulses or significant
intra-channel smearing. Use the standard run for measurements. When you
fit both models, check the two `choice.json` files before comparing parameters.

## Read a run

The default command prints the selected result and plot. Look in the
run directory for the Gaussian fit and in `scattered/` for the second
fit. In [`choice.json`](METHODS.md#scattering), `nominal_p: null` means
the comparison was unavailable. In that case the Gaussian is saved for
inspection. It does not establish zero scattering.

| File in each trial | Contents |
| --- | --- |
| `input.npz` | Spectrum, mask, coordinates and metadata |
| `settings.json` | Peak search, noise convention, model settings and hashes |
| `initial.json` | Starting parameters in fitburst units |
| `result.json` | Fitted parameters, status, issues and residual statistics |
| `spectra.npz` | Initial model, final model, data minus model and channel weights |
| `diagnostic.png` | Pulse profile, dynamic spectra and residuals |
| `fitburst.log` | Upstream solver output |

In `settings.json`, `exact_jacobian` is true for a fast preview.
For automatic starts, `selection` lists the peaks retained at each scale
and the minimum full-profile contrast used to break count ties.
`band_channels` and `band_rms` give the channel counts and profile noise
in order of full band, lower half, upper half. A single entry means only
the full band was used. A non-null `negative_peak` locates the deepest
[negative feature](METHODS.md#negative-excursions) that passed the
same height test. Check the baseline, noise and interference there.

The profile is a weighted sum divided by its expected noise RMS under
independent channel noise. With inverse RMS weights $w_k$, the plotted value is
$\sum_k w_k^2 D_k / \sqrt{\sum_k w_k^2}$. The lower panels group adjacent
channels for display. The observation and model share a viridis scale.
Blank grey rows have no usable channels. The horizontal coordinate
uses the weighted mean aligned clock for each column. The upper panels
show the full time range. The spectra zoom to three standard deviations
of the model profile on each side of its mean, with a minimum half-width
of eight samples. The shared colour range starts at −2 noise RMS and
ends at the model maximum or 4 RMS, whichever is larger. The residual
colours saturate at ±4 RMS. These choices only affect the figure.

If there is no significant peak, `result.json` records `no_detection` and
the solver never starts. When a fit fails, check `failure.json` or the
termination message in `result.json`. Check `valid`, `issues`,
`intrinsic_fwhm_bins` and the residuals before using the parameters.
`valid` covers solver convergence and basic parameter checks. It cannot
establish that a width is resolved or the component count is unique.
The plot marks a trial for review if it has reported issues, a significant
negative feature or an intrinsic FWHM below one sample.

## Edit and replay

```sh
seeder replay burst-fit
```

Replay checks the input and seed hashes, then [calls fitburst
directly](src/fitburst_seeder/replay.py) from the saved starts. It compares
the starting and final models, parameters, weights, residuals and fit
statistics. For a two-trial run it verifies both fits and checks the
decision in `choice.json`. An unavailable comparison is reported as such.
To repeat a single trial without importing seeder, run
`python src/fitburst_seeder/replay.py burst-fit/scattered` from a checkout.

Edit a **copy** of `initial.json` and start a new run. An edited seed
fits its stated model directly. A positive scattering time starts a
free fit. To compare both models, use a zero-scattering seed and
`--scatter`. See the [worked edit](METHODS.md#two-overlapping-pulses).

## Python

```python
from fitburst_seeder import fit

parameters = fit("burst.npz")
```

The return value is the selected fitburst parameter dictionary, or
`None` when no peak is detected. The function writes the same files as
the command. For example, `fit("burst.npz", out="second", count=2,
upsample=(16, 8), scatter=False)` fits two Gaussian components.

## Other inputs

The [reader](src/fitburst_seeder/observation.py) also accepts the
[CHIME/FRB Catalog 2 intensity HDF5 release](https://doi.org/10.11570/25.0066).
It keeps channel-dependent timestamps and excludes incomplete channels.
Supply a verified off-pulse interval and choose integration factors
appropriate to the channel delay span. These intensity files differ from
complex voltages and from downsampled waterfall images.

## Reproducibility

Keep the original observation, complete run directory and seeder revision.
[`seeder replay`](#edit-and-replay) starts from the saved guesses. To
repeat a default run **including peak selection**, use the saved spectrum
and its noise settings.

```sh
seeder fit burst-fit/input.npz --out repeat
```

If you changed the fit options, supply those again. Compare `selection`
in `settings.json`, then `initial.json`, `choice.json` and the fitted
parameters. Settings record Python, NumPy, SciPy and fitburst versions
and SHA-256 hashes of the reader, selector and fitting code. Numerical
results can vary across environments.

The dependency pins [fitburst at 11a049f5](https://github.com/CHIMEFRB/fitburst/tree/11a049f5cb449235810b5bebdbb26e20b6f5790c).
To use the full Python 3.13 dependency lock, run these commands in a
fresh virtual environment from a checkout of this repository.

```sh
python -m pip install -r requirements-lock.txt .
python -m unittest discover -s tests -v
```

## Citation

Cite **immortalari, fitburst seeder** with the release tag you used.
Use the DOI of that release if one is available. For an untagged checkout,
give the full commit hash and a link to that revision. The repository
includes [software citation metadata](CITATION.cff).

Cite [Fonseca et al. (2024), ApJS 271, 49](https://doi.org/10.3847/1538-4365/ad27d6)
for the fitburst model and fitting routines. Cite the data release separately.
