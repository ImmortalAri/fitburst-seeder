# fitburst seeder

`seeder` [finds resolved peaks](METHODS.md#peak-selection) in the pulse
profile of a dedispersed fast radio burst. It estimates their arrival
times, widths and spectra. [fitburst](https://github.com/CHIMEFRB/fitburst)
fits the original time–frequency pixels, first without scattering and
then with a [shared scattering time](METHODS.md#scattering).

## Install

Use Python 3.10 or later and Git.

```sh
python -m pip install git+https://github.com/immortalari/fitburst-seeder.git
```

## Fit a burst

```sh
seeder fit burst.npz
```

Start with an unfitted [NPZ file](METHODS.md#input) containing the intensity,
channel mask, sample coordinates and observation metadata, including the
noise convention. No component count or initial parameters are needed.

The command prints the path to the selected `diagnostic.png`. The fit,
residuals and editable starting values are in `burst-fit/`. Run
[`seeder replay burst-fit`](GUIDE.md#edit-and-replay) to verify both fits.

## A pulse train

```sh
seeder demo --case train
```

This generates a synthetic spectrum and fits it. The bright pulse near
zero has two weaker neighbours on each side. Only the central peak passes
the detection test at the native sampling. After smoothing, seeder finds
five peaks and gives fitburst five starting components.

![Five measured peaks in white over the yellow fit, with the observed spectrum, model and residuals below](docs/train.png)

The white steps are measured samples. The yellow curve is the fitted
profile. The [walkthrough](METHODS.md#a-pulse-train) follows the five
peaks from the first estimates to the fitted arrival times.

<details>
<summary>Two pulses with different spectra</summary>

```sh
seeder demo --case pair --out pair
```

![Two scattered pulses, strongest in different parts of the observing band](docs/pair.png)

The first pulse is brightest near the top of the band. The second has
a longer tail at low frequencies. Allowing scattering changes the fitted
residual DM from 0.133 to 0.079 pc cm⁻³. [Inspect both fits](METHODS.md#two-scattered-pulses).

</details>

- [Fast preview](GUIDE.md#fast-preview)
- [Run options and Python API](GUIDE.md)
- [What happens when two pulses overlap?](METHODS.md#two-overlapping-pulses)
- [How to cite the software](GUIDE.md#citation)
