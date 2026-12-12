# fitburst seeder

`seeder` estimates initial parameters for [fitburst](https://github.com/CHIMEFRB/fitburst)
from a dedispersed Stokes I dynamic spectrum. It counts resolved peaks in
the frequency average. fitburst then fits that many components to the
original time–frequency data.

[Methods](METHODS.md) · [Peak selection](src/fitburst_seeder/selection.py) · [Fit](src/fitburst_seeder/fitting.py)

## Install

Requires Python 3.10 or later and Git. Activate a virtual environment
and run the following command from the repository root.

```sh
python -m pip install .
```

This installs fitburst at [11a049f5](https://github.com/CHIMEFRB/fitburst/tree/11a049f5cb449235810b5bebdbb26e20b6f5790c).
Use `python -m fitburst_seeder` in place of `seeder` if needed.
To reproduce the Python 3.13 environment, install with
`python -m pip install -r requirements-lock.txt .`.

## Example

```sh
seeder demo
seeder replay seeder-demo/fit
```

The [example](src/fitburst_seeder/demo.py) generates a noisy spectrum and
runs the automatic fit. It saves the injected parameters separately in
`seeder-demo/truth.json`. Open `seeder-demo/fit/diagnostic.png` to inspect
the starting model, fit and residuals.

`replay` checks the input and seed hashes, runs [fitburst directly](src/fitburst_seeder/replay.py)
and compares the parameters, weights, model and residuals.

## Fit a spectrum

```sh
seeder fit seeder-demo/observation.npz --offpulse 0 48 --upsample 8 4 --out runs/fit
```

Replace the example path with a [prepared NPZ](METHODS.md#input) or a
[CHIME/FRB Catalog 2 intensity HDF5 file](https://doi.org/10.11570/25.0066).
Choose the following values for your observation.

- `--offpulse START STOP` selects signal-free columns for noise estimation.
  Indexing starts at zero and excludes STOP.
- `--upsample F T` sets the model integration factors in frequency and time.
- `--out DIR` creates a new directory. Existing runs are never overwritten.

### Overrides and scattering

- `--components N` supplies the peak count.
- `--initial FILE` reads an edited copy of `initial.json` and skips peak finding.
- `--scatter` fits a common scattering time in a second pass under `scattered/`.

### Python

```python
from fitburst_seeder import fit

parameters = fit("seeder-demo/observation.npz", out="runs/python",
                 offpulse=(0, 48), upsample=(8, 4))
```

## Output

| File | Contents |
| --- | --- |
| `input.npz` | Spectrum, mask, sample coordinates and metadata |
| `settings.json` | Noise window, peak decisions and model settings |
| `initial.json` | Starting parameters in fitburst units |
| `result.json` | Fitted parameters, solver status and residual statistics |
| `fitburst.log` | Output from the fitburst solver |
| `spectra.npz` | Starting model, final model, residuals and channel weights |
| `diagnostic.png` | Pulse profile and dynamic spectra |

If no peak passes the test, `seeder` records `no_detection` and skips the fit.
If the solver returns no solution, inspect `failure.json` and `fitburst.log`.
Overlapping components can give one peak. Check the residuals and sampling
before interpreting fitted widths or scattering times.

Run the tests with `python -m unittest discover -s tests -v`.

[fitburst paper](https://arxiv.org/abs/2311.05829) · [MIT license](LICENSE)
