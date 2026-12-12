"""Run with python -m unittest discover -s tests -v after installation."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from fitburst.analysis.fitter import LSFitter
from fitburst.analysis.model import SpectrumModeler
from scipy.stats import norm, t

from fitburst_seeder import fit
from fitburst_seeder.__main__ import replay_run
from fitburst_seeder.demo import inject, make_demo
from fitburst_seeder.fitting import (automatic_parameters, compare, initial_parameters,
                                     scattering_seed, validate_seed)
from fitburst_seeder.observation import K, Observation, read
from fitburst_seeder.replay import replay
from fitburst_seeder.selection import has_valley, select


class Selector(unittest.TestCase):
    def test_negative_excursion_is_diagnostic_only(self):
        y = np.zeros(128)
        y[40] = 10.
        _, _, positive = select(y, None, known_rms=1.)
        self.assertIsNone(positive["negative_peak"])
        y[88] = -12.
        _, peaks, record = select(y, None, known_rms=1.)
        self.assertEqual(peaks.tolist(), positive["peaks"])
        self.assertEqual(record["negative_peak"], dict(column=88, sigma_bins=0, height_rms=-12.))
        y[80:] = np.tile([-1., 1.], 24)
        y[88] = -40.
        _, _, record = select(y, (80, 128))
        self.assertIsNone(record["negative_peak"])

    def test_ordered_slopes(self):
        slopes = np.array([8., -6., 2., 7., -9.])
        self.assertTrue(has_valley(slopes, 4, 1, 5.))
        self.assertFalse(has_valley(slopes, 0, 3, 5.))
        self.assertFalse(has_valley(slopes, 1, 4, 6.5))

    def test_shallow_dip_and_scale_invariance(self):
        profile = np.zeros(224)
        profile[:48] = np.tile([-1., 1.], 24)
        profile[90:93] = [20., 19., 20.]
        for factor in (1., 100.):
            self.assertEqual(select(factor*profile, (0, 48))[2]["count"], 1)
        profile[150] = 20.
        self.assertEqual(select(profile, (0, 48))[2]["count"], 2)

    def test_bright_variable_samples_need_a_deeper_valley(self):
        profile = np.zeros(64)
        profile[[25, 29]] = 12.
        for variance, count in [(np.ones(64), 2), (np.where(profile > 0, 36., 1.), 1)]:
            _, _, record = select(profile, None, known_rms=1., variance=variance)
            self.assertEqual(record["count"], count)

    def test_separated_in_frequency(self):
        t = np.arange(72)
        f = np.linspace(400., 800., 128)
        pulses = np.exp(-.5*((t - np.array([[27], [32]]))/1.5)**2)
        data = np.repeat(pulses, 64, axis=0)
        good = np.ones(len(f), bool)
        meta = dict(dt_s=1., ref_freq=600.)
        # The frequency average alone does not resolve the dip.
        _, peaks, _ = select(data.mean(0), None, known_rms=1/np.sqrt(len(f)),
                             variance=data.var(0, ddof=1)/len(f))
        self.assertEqual(len(peaks), 1)
        for order in (1, -1):
            obs = Observation(data[::order], f[::order], t, good, meta)
            seed, record = automatic_parameters(obs, None)
            self.assertEqual(seed["arrival_time"], [27., 32.])
            self.assertEqual(record["band_channels"], [128, 64, 64])
            self.assertGreater(record["slope_rms"], record["height_rms"])
        # With only one good channel in the upper half, use the full band.
        good[64:-1] = False
        _, record = automatic_parameters(Observation(data, f, t, good, meta), None)
        self.assertEqual(record["band_channels"], [65])
        self.assertEqual(record["slope_rms"], record["height_rms"])

    def test_search_budget(self):
        profile = np.tile([-1., 1.], (3, 32))
        for off, noise, law in [(None, [1.]*3, norm), ((0, 16), None, t(16))]:
            _, _, record = select(profile, off, known_rms=noise)
            trials = profile.shape[1] * len(record["scales"])
            self.assertAlmostEqual(trials * law.sf(record["height_rms"]), .01)
            self.assertAlmostEqual(3 * trials * law.sf(record["slope_rms"]), .01)

    def test_no_extra_peaks_from_a_change_of_spectrum_alone(self):
        t = np.arange(64)
        pulse = 20*np.exp(-.5*((t-32)/6)**2)
        lo = pulse * (t < 32)
        hi = pulse - lo
        _, peaks, _ = select([pulse, 2*lo, 2*hi], None, known_rms=[1., 2., 2.])
        self.assertEqual(len(peaks), 1)

    def test_scale_ties_use_the_valley(self):
        t = np.arange(72)
        a, b = 30*np.exp(-.5*((t - np.array([[27], [36]]))/2.5)**2)
        _, _, record = select([a+b, 2*a, 2*b], None, known_rms=[1., 2., 2.])
        # Smoothing by two bins gives taller peaks but a shallower valley.
        self.assertEqual(record["sigma_bins"], 1)
        self.assertEqual(record["peaks"], [27, 36])
        self.assertGreater(record["scales"][1]["contrast_rms"], record["scales"][2]["contrast_rms"])

    def test_filtered_spectrum_preserves_mean_and_linear_slope(self):
        freqs = np.arange(400., 801., 100.)
        good = np.array([True, True, False, True, True])
        x = np.log(freqs[good]/600.)
        t = np.arange(64)
        pulse = 10*np.exp(-.5*((t-28)/5)**2)
        data = np.full((5, 64), np.nan)
        data[good] = np.outer(1 + 2*(x-x.mean()), pulse)
        data[good, :18] = np.tile([-1., 1.], 9) + 30*(x-x.mean())[:, None]
        obs = Observation(data, freqs, t, good, dict(dt_s=1., ref_freq=600.))
        p, s = automatic_parameters(obs, (0, 18))
        np.testing.assert_allclose(p["spectral_index"], [2.])
        h = np.exp(-.5*((t-s["peaks"][0])/s["sigma_bins"])**2)
        norm = np.exp(-.5*(np.arange(-63, 64)/s["sigma_bins"])**2).sum()
        height = pulse[18:] @ h[18:] / norm
        self.assertAlmostEqual(10**p["amplitude"][0] * np.exp(2*x).mean(), height)

    def test_manual_override_respects_offpulse_and_clock(self):
        data = np.tile([0., 0, 4, 0, 0, 0, 8, 0, 0, 0, 3, 0, 0], (3, 1))
        t = np.arange(data.shape[1]) * .001
        meta = dict(dt_s=.001, dm_incoherent=0., ref_freq=600.)
        for clock in (t, t + np.array([-.0001, 0., .0001])[:, None]):
            obs = Observation(data, np.arange(599., 602.), clock, np.ones(3, bool), meta)
            rms = np.sqrt(np.mean(data[:, :4]**2, axis=1))
            seed = initial_parameters(obs, rms, 2, [0, 4])
            np.testing.assert_allclose(seed["arrival_time"], [.006, .010])
            with self.assertRaises(ValueError):
                initial_parameters(obs, rms, 3, [0, 4])


class Scattering(unittest.TestCase):
    def test_band_averaged_moments(self):
        p = dict(amplitude=[1., -.3], arrival_time=[0., .003], burst_width=[.0003, .001],
                 ref_freq=[600.]*2, spectral_index=[-8., 3.], spectral_running=[-16., -20.],
                 scattering_index=[-4.])
        freqs = np.array([420., 590., 730.])
        q = scattering_seed(p, freqs)
        tau = q["scattering_timescale"][0]
        delay = tau * (freqs/600.)**-4
        x = np.log(freqs/600.)
        for i, w in enumerate(p["burst_width"]):
            weights = np.exp(p["spectral_index"][i]*x + p["spectral_running"][i]*x**2)
            centre = q["arrival_time"][i] + delay
            self.assertAlmostEqual(np.average(centre, weights=weights), p["arrival_time"][i])
            var = q["burst_width"][i]**2 + delay**2 + (centre - p["arrival_time"][i])**2
            self.assertAlmostEqual(np.average(var, weights=weights)/w**2, 1.)
        area = 10**np.array(p["amplitude"]) * np.sqrt(2*np.pi) * p["burst_width"]
        np.testing.assert_allclose(2*tau * 10**np.array(q["amplitude"]), area)

    def test_nominal_f_uses_the_larger_model_as_denominator(self):
        free = dict(chi2=100., dof=100, chi2_reduced=1., valid=True)
        self.assertEqual(compare(dict(chi2=95.), free)["selected"], "gaussian")
        self.assertEqual(compare(dict(chi2=120.), free)["selected"], "scattered")
        self.assertIsNone(compare(dict(chi2=120.), None)["nominal_p"])
        # F(1, 1) is a squared standard Cauchy, with median 1.
        free.update(chi2=3., dof=1, chi2_reduced=3.)
        self.assertAlmostEqual(compare(dict(chi2=6.), free)["nominal_p"], .5)


class CatalogReader(unittest.TestCase):
    def test_recorded_clock_and_partial_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"cutout.h5"
            t = 1000. + np.arange(12)*.001
            offsets = np.arange(5)*.0002
            with h5py.File(path, "w") as h:
                h.attrs.update(doi="10.11570/25.0066", stokes="I", is_dedispersed=True,
                               num_freq=5, num_time=12, tns_name="example", event_id=1,
                               start_time_unix_nano=0, res_time=.001, res_freq=1., ref_freq=600.,
                               dm_const=K, dm_index=-2., dm_incoherent=20.)
                h["index_map/freqs"] = np.arange(602., 597., -1.)
                h["index_map/times"] = t
                h["times"] = t + offsets[:, None]
                h["data"] = np.ones((5, 12))
                h["good_freq"] = np.array([1, 1, 1, 0, 1], dtype=bool)
                h["flag"] = np.ones((5, 12), dtype=bool)
                h["flag"][2, 4] = False
                for key, unit in [("index_map/freqs", "MHz"), ("index_map/times", "s"),
                                  ("times", "s"), ("data", "dimensionless")]:
                    h[key].attrs["unit"] = unit
            obs = read(path)
            obs.validate(None)
            np.testing.assert_array_equal(obs.good_freq, [True, True, False, False, True])
            np.testing.assert_allclose(obs.times[:, 6], offsets, atol=1e-12)
            self.assertEqual(obs.meta["origin_s"], t[6])


class Synthetic(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = inject(self.root/"example", "pair")
        self.obs = read(self.path)

    def test_invalid_inputs(self):
        self.obs.meta["clock"] = "recorded"
        with self.assertRaises(ValueError):
            self.obs.validate([0, 48])
        self.obs.meta["clock"] = "aligned"
        self.obs.freqs[3] += .02
        with self.assertRaises(ValueError):
            self.obs.validate([0, 48])
        self.obs = read(self.path)
        self.obs.data[1, 0] = np.nan
        with self.assertRaises(ValueError):
            self.obs.validate([0, 48])
        self.obs.data = self.obs.data.astype(complex)
        self.obs.save(self.path)
        with self.assertRaisesRegex(ValueError, "Complex voltages"):
            read(self.path)

    def test_missing_metadata(self):
        del self.obs.meta["dm_incoherent"]
        self.obs.save(self.path)
        with self.assertRaisesRegex(ValueError, "dm_incoherent"):
            fit(self.path)
        self.obs.meta = []
        self.obs.save(self.path)
        with self.assertRaisesRegex(ValueError, "JSON object"):
            fit(self.path)

    def test_choose_one_noise_convention(self):
        del self.obs.meta["offpulse"]
        self.obs.save(self.path)
        for kwargs in ({}, dict(unit_noise=True, offpulse=(0, 48))):
            with self.assertRaisesRegex(ValueError, "off-pulse interval or unit noise"):
                fit(self.path, self.root/"ambiguous", upsample=(8, 4), **kwargs)
        meta = self.obs.meta
        for fields in (dict(offpulse=[0, 48], unit_noise=True), dict(unit_noise="yes"),
                       dict(offpulse=[0., 48]), dict(offpulse=[0]), dict(offpulse="48")):
            self.obs.meta = meta | fields
            self.obs.save(self.path)
            with self.assertRaises(ValueError):
                fit(self.path)
        self.assertFalse((self.path.parent/"observation-fit").exists())

    def test_unfitted_pulse_train(self):
        folder = self.root/"raw"
        make_demo(folder, case="train", input_only=True)
        path = folder/"observation.npz"
        self.assertEqual(list(folder.iterdir()), [path])
        obs = read(path)
        _, selection = automatic_parameters(obs, obs.meta["offpulse"])
        self.assertEqual(len(selection["scales"][0]["peaks"]), 1)
        self.assertEqual(selection["count"], 5)

    def test_blend_has_two_injections_and_one_peak(self):
        path = inject(self.root/"blend", "blend")
        obs = read(path)
        obs.validate([0, 48])
        _, selection = automatic_parameters(obs, [0, 48])
        self.assertEqual(selection["count"], 1)
        truth = json.loads(path.with_name("truth.json").read_text())
        self.assertEqual(len(truth["arrival_time"]), 2)

    def test_no_detection_skips_optimizer(self):
        data = np.tile([-1., 1.], self.obs.data.shape[1] // 2)
        self.obs.data[self.obs.good_freq] = data
        self.obs.save(self.root/"blank.npz")
        folder = self.root/"blank"
        with patch.object(LSFitter, "fit") as solver:
            result = fit(self.root/"blank.npz", folder, offpulse=(0, 48), upsample=(8, 4))
            solver.assert_not_called()
        self.assertIsNone(result)
        self.assertEqual(json.loads((folder/"result.json").read_text())["status"], "no_detection")

    def test_unit_noise_metadata(self):
        del self.obs.meta["offpulse"]
        self.obs.meta["unit_noise"] = True
        self.obs.data[:] = 0.
        self.obs.save(self.path)
        self.assertIsNone(fit(self.path))
        settings = json.loads((self.path.parent/"observation-fit/settings.json").read_text())
        self.assertTrue(settings["unit_noise"])
        self.assertIsNone(settings["offpulse"])

    def test_saved_input_keeps_noise_override(self):
        self.obs.data[:] = np.tile([-.1, .1], self.obs.data.shape[1] // 2)
        self.obs.save(self.path)
        original = self.path.read_bytes()
        first, second = self.root/"first", self.root/"second"
        self.assertIsNone(fit(self.path, first, unit_noise=True))
        unit = read(first/"input.npz").meta
        self.assertTrue(unit["unit_noise"])
        self.assertIsNone(unit["offpulse"])
        self.assertIsNone(fit(first/"input.npz", second, offpulse=(0, 32)))
        measured = read(second/"input.npz").meta
        self.assertFalse(measured["unit_noise"])
        self.assertEqual(measured["offpulse"], [0, 32])
        self.assertEqual(self.path.read_bytes(), original)

    def test_edited_seed_validation(self):
        seed, _ = automatic_parameters(self.obs, [0, 48])
        validate_seed(seed, 2, 600.)
        with self.assertRaises(ValueError):
            validate_seed(seed, 1, 600.)
        seed["burst_width"][0] = -1.
        with self.assertRaises(ValueError):
            validate_seed(seed, 2, 600.)

    def test_equivalent_sample_clocks(self):
        # Ideal channel shifts give identical offsets on the two clock conventions.
        o = self.obs
        inc = 2.
        shift = K * inc * (o.freqs**-2 - 600.**-2)
        aligned = o.times
        recorded = aligned + shift[:, None]
        params = json.loads(self.path.with_name("truth.json").read_text())
        predictions = []
        for clock in (aligned, recorded):
            model = SpectrumModeler(o.freqs, clock, num_components=2, dm_incoherent=inc,
                                    is_dedispersed=True, factor_freq_upsample=4,
                                    factor_time_upsample=2)
            model.update_parameters(params)
            predictions.append(model.compute_model())
        np.testing.assert_allclose(*predictions, rtol=1e-10, atol=1e-12)
        o.times = recorded
        o.meta.update(clock="recorded", dm_incoherent=inc)
        o.validate([0, 48])
        np.testing.assert_allclose(o.aligned_times(), np.broadcast_to(aligned, recorded.shape),
                                   atol=1e-14)

    def test_incoherent_delay_is_removed_at_the_channel_centre(self):
        # Compare fitburst quadrature with explicit sub-pixels on recorded clocks.
        o = self.obs
        f, t = o.freqs[:3], o.times
        inc = 5.
        p = json.loads(self.path.with_name("truth.json").read_text())
        model = SpectrumModeler(f, t, num_components=2, dm_incoherent=inc, is_dedispersed=True,
                                factor_freq_upsample=4, factor_time_upsample=2)
        model.update_parameters(p)
        sub_f = f[:, None] + np.array([-.375, -.125, .125, .375]) * o.meta["df_mhz"]
        sub_t = t[:, None] + np.array([-.25, .25]) * o.meta["dt_s"]
        # Every sub-channel inherits the same shift as its parent channel.
        shift = K * inc * (f**-2 - 600.**-2)
        times = sub_t.ravel() + np.repeat(shift, 4)[:, None]
        fine = SpectrumModeler(sub_f.ravel(), times, num_components=2,
                               dm_incoherent=inc, is_dedispersed=True)
        fine.update_parameters(p)
        expected = fine.compute_model().reshape(len(f), 4, len(t), 2).mean(axis=(1, 3))
        np.testing.assert_allclose(model.compute_model(), expected, rtol=1e-10, atol=1e-12)

    def test_missing_solver_result(self):
        folder = self.root/"failed"
        with patch.object(LSFitter, "fit", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "no solver result"):
                fit(self.path, folder, offpulse=(0, 48), upsample=(8, 4))
        self.assertTrue((folder/"failure.json").is_file())
        self.assertFalse((folder/"result.json").exists())

    def test_failed_second_fit_cannot_establish_zero_scattering(self):
        folder = self.root/"partial"
        solve = LSFitter.fit

        def gaussian_only(fitter, **kwargs):
            if "scattering_timescale" not in fitter.fit_parameters:
                solve(fitter, **kwargs)

        with patch.object(LSFitter, "fit", gaussian_only):
            p = fit(self.path, folder)
        self.assertEqual(p, json.loads((folder/"result.json").read_text())["parameters"])
        self.assertTrue((folder/"scattered/failure.json").is_file())
        self.assertIsNone(json.loads((folder/"choice.json").read_text())["nominal_p"])

    def test_unit_weights_and_free_scattering_replay(self):
        path = inject(self.root/"tail", "tail")
        obs = read(path)
        obs.data /= np.linspace(.10, .20, len(obs.freqs))[:, None]
        obs.meta["dm_coherent"] = None
        obs.save(path)
        folder = self.root/"fit"
        p = fit(path, folder, unit_noise=True, upsample=(8, 4), scatter=True)
        self.assertGreater(p["scattering_timescale"][0], 0)
        self.assertEqual(json.loads((folder/"choice.json").read_text())["selected"], "scattered")
        result = json.loads((folder/"scattered"/"result.json").read_text())
        self.assertIsNone(result["dm_total"])
        self.assertTrue(np.isfinite(p["dm"][0]))
        with np.load(folder/"scattered"/"spectra.npz") as arrays:
            np.testing.assert_array_equal(arrays["weights"], obs.good_freq.astype(float))
        replay(folder/"scattered")

    def test_fast_keeps_the_integration_grid_and_replays(self):
        folder = self.root/"preview"
        with self.assertRaises(ValueError):
            fit(self.path, folder, fast="false")
        fit(self.path, folder, fast=True)
        for trial in (folder, folder/"scattered"):
            settings = json.loads((trial/"settings.json").read_text())
            self.assertTrue(settings["exact_jacobian"])
            self.assertEqual(settings["model"]["factor_freq_upsample"], 8)
            self.assertEqual(settings["model"]["factor_time_upsample"], 4)
        replay_run(folder)

    def test_automatic_pair_and_independent_replay(self):
        folder = self.path.parent/"observation-fit"
        self.path.with_name("truth.json").unlink()
        original = self.path.read_bytes()
        p = fit(self.path)
        self.assertEqual(self.path.read_bytes(), original)
        settings = json.loads((folder/"settings.json").read_text())
        self.assertEqual(settings["selection"]["method"], "automatic")
        self.assertEqual(settings["selection"]["count"], 2)
        self.assertEqual(settings["offpulse"], [0, 48])
        self.assertEqual(settings["model"]["factor_freq_upsample"], 8)
        self.assertEqual(settings["model"]["factor_time_upsample"], 4)
        self.assertEqual(json.loads((folder/"choice.json").read_text())["selected"], "scattered")
        result = json.loads((folder/"scattered/result.json").read_text())
        self.assertEqual(p, result["parameters"])
        self.assertAlmostEqual(result["dm_total"], 350. + p["dm"][0])
        self.assertEqual(len(p["burst_width"]), 2)
        good = self.obs.good_freq
        rms = self.obs.validate([0, 48])
        with np.load(folder/"spectra.npz") as arrays:
            np.testing.assert_allclose(arrays["weights"][good], 1/rms[good])
            self.assertTrue(np.all(arrays["weights"][~good] == 0))
            self.assertTrue(np.isnan(arrays["residual"][~good]).all())
        self.assertFalse(settings["exact_jacobian"])
        self.assertEqual(settings["sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(settings["numpy"], np.__version__)
        self.assertEqual(set(settings["seeder_sha256"]), {"fitting.py", "observation.py", "selection.py"})
        replay_run(folder)
        choice = json.loads((folder/"choice.json").read_text())
        choice["selected"] = "gaussian"
        (folder/"choice.json").write_text(json.dumps(choice))
        with patch("fitburst_seeder.__main__.replay") as checked:
            with self.assertRaisesRegex(ValueError, "Scattering choice"):
                replay_run(folder)
            self.assertEqual(checked.call_count, 2)
        (folder/"initial.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed since fitting"):
            replay(folder)
        with self.assertRaises(FileExistsError):
            fit(self.path, folder, offpulse=(0, 48), upsample=(8, 4))
