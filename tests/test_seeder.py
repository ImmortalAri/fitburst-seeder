"""Run with python -m unittest discover -s tests -v after installation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from fitburst.analysis.fitter import LSFitter
from fitburst.analysis.model import SpectrumModeler

from fitburst_seeder import fit
from fitburst_seeder.demo import inject
from fitburst_seeder.fit import automatic_parameters, initial_parameters, validate_seed
from fitburst_seeder.observation import K, Observation, read
from fitburst_seeder.replay import replay
from fitburst_seeder.selection import has_valley, select


class Selector(unittest.TestCase):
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
        with patch("fitburst_seeder.fit.LSFitter") as solver:
            result = fit(self.root/"blank.npz", folder, offpulse=(0, 48), upsample=(8, 4))
            solver.assert_not_called()
        self.assertIsNone(result)
        self.assertEqual(json.loads((folder/"result.json").read_text())["status"], "no_detection")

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

    def test_missing_solver_result(self):
        folder = self.root/"failed"
        with patch.object(LSFitter, "fit", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "no solver result"):
                fit(self.path, folder, offpulse=(0, 48), upsample=(8, 4))
        self.assertTrue((folder/"failure.json").is_file())
        self.assertFalse((folder/"result.json").exists())

    def test_automatic_pair_and_independent_replay(self):
        folder = self.root/"fit"
        p = fit(self.path, folder, offpulse=(0, 48), upsample=(8, 4))
        settings = json.loads((folder/"settings.json").read_text())
        self.assertEqual(settings["selection"]["method"], "automatic")
        self.assertEqual(settings["selection"]["count"], 2)
        self.assertEqual(len(p["burst_width"]), 2)
        good = self.obs.good_freq
        rms = self.obs.validate([0, 48])
        with np.load(folder/"spectra.npz") as arrays:
            np.testing.assert_allclose(arrays["weights"][good], 1/rms[good])
            self.assertTrue(np.all(arrays["weights"][~good] == 0))
            self.assertTrue(np.isnan(arrays["residual"][~good]).all())
        replay(folder)
        (folder/"initial.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed since fitting"):
            replay(folder)
        with self.assertRaises(FileExistsError):
            fit(self.path, folder, offpulse=(0, 48), upsample=(8, 4))
