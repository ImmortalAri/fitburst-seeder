# fitburst seeder

`seeder` finds resolved peaks in a dedispersed Stokes I spectrum and
writes initial parameters for [fitburst](https://github.com/CHIMEFRB/fitburst).
fitburst fits the original time–frequency data. A peak count can differ
from the number of emitting components.

[Input format](METHODS.md#input) · [Methods](METHODS.md#peak-selection) · [Worked example](METHODS.md#two-overlapping-pulses) · [Source](src/fitburst_seeder)

## Install

Use Python 3.10 or later, Git and a virtual environment.

```sh
git clone https://github.com/immortalari/fitburst-seeder.git
cd fitburst-seeder
python -m pip install .
```

This installs fitburst at [11a049f5](https://github.com/CHIMEFRB/fitburst/tree/11a049f5cb449235810b5bebdbb26e20b6f5790c).
For the pinned Python 3.13 environment, use
`python -m pip install -r requirements-lock.txt .`.
The command `python -m fitburst_seeder` also works in place of `seeder`.

## Run an example

```sh
seeder demo
seeder replay seeder-demo/fit
```

Open `seeder-demo/fit/diagnostic.png` to inspect the profile, model and
residuals. The [example](src/fitburst_seeder/demo.py) generates a noisy
spectrum locally. It writes the injected parameters to a separate file.

`replay` checks the input and seed hashes and [calls fitburst directly](src/fitburst_seeder/replay.py).
It compares the parameters, weights, model and residuals with the saved fit.

## Fit a spectrum

```sh
seeder fit seeder-demo/observation.npz --offpulse 0 48 --upsample 8 4 --out runs/fit
```

Use a [prepared NPZ](METHODS.md#input) or a
[CHIME/FRB Catalog 2 intensity HDF5 file](https://doi.org/10.11570/25.0066).
Choose the arguments for the observation.

| Argument | Meaning |
| --- | --- |
| `--offpulse START STOP` | Estimate noise from signal-free columns. Count from zero and exclude STOP. |
| `--unit-noise` | Use in place of `--offpulse` when each good channel already has unit noise RMS. |
| `--upsample F T` | Integrate the model over F frequency and T time sub-bins per pixel. |
| `--out DIR` | Create a new directory. Existing runs are never overwritten. |
| `--components N` | Override the automatic count and rank peaks by prominence. |
| `--initial FILE` | Skip peak finding and read a complete edited copy of `initial.json`. |
| `--scatter` | Fit with and without scattering and record a [nominal F comparison](METHODS.md#scattering). |

The same call in Python is

```python
from fitburst_seeder import fit

parameters = fit("seeder-demo/observation.npz", out="runs/python",
                 offpulse=(0, 48), upsample=(8, 4))
```

## Inspect the fit

| File | Contents |
| --- | --- |
| `input.npz` | Spectrum, mask, sample coordinates and metadata |
| `settings.json` | Noise convention, peak decisions, model settings and hashes |
| `initial.json` | Editable starting parameters in fitburst units |
| `result.json` | Fitted parameters, solver status, warnings and residual statistics |
| `fitburst.log` | Output from the upstream solver |
| `spectra.npz` | Starting model, final model, residuals and channel weights |
| `diagnostic.png` | Pulse profile and dynamic spectra |

With `--scatter` the first fit stays in the output directory. The free
scattering fit goes in `scattered/`. Check `choice.json` and inspect both
fits. Each directory can be replayed independently.

The Python call returns the selected parameters. In `result.json`,
`valid` checks solver convergence, width, scattering and, when known, total DM.
It says nothing about identifiability. Check `issues` for missing
uncertainties and `intrinsic_fwhm_bins` for unresolved widths.

A search with no significant peak records `no_detection` and skips fitting.
If the solver returns no solution, inspect `failure.json` and `fitburst.log`.
Check the residuals and sampling before interpreting widths or scattering.

Run `python -m unittest discover -s tests -v` from the repository root.

[fitburst paper](https://arxiv.org/abs/2311.05829) · [MIT license](LICENSE)
