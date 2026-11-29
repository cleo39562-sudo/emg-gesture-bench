import unittest

import numpy as np

from emg_bench import Record, windows
from emg_calibration import Alignment, bootstrap_mean_interval, split_recordings, unlabeled_prefix


class CalibrationTests(unittest.TestCase):
    @staticmethod
    def record(person, session, label=1):
        time = np.arange(0, 40_000, 5)
        samples = np.repeat((time // 100)[:, None], 8, axis=1).astype(float)
        return Record(person, session, time, samples, np.full(len(time), label, dtype=np.int8))

    def test_calibration_ignores_labels_and_samples_at_or_after_cutoff(self):
        labeled = self.record("a", 1, label=1)
        unmarked = self.record("a", 1, label=0)
        changed = unmarked.samples.copy()
        changed[unmarked.time >= 30_000] = 1e6
        x = unlabeled_prefix(labeled.time, labeled.samples)
        self.assertEqual(len(x), 149)
        np.testing.assert_array_equal(x, unlabeled_prefix(unmarked.time, changed))
        self.assertEqual(len(windows(unmarked, 200)), 0)

    def test_gappy_calibration_window_is_excluded(self):
        record = self.record("a", 1)
        mask = (record.time < 40) | (record.time >= 90)
        self.assertEqual(len(unlabeled_prefix(record.time[mask], record.samples[mask])), 148)

    def test_recording_split_never_uses_the_test_record_for_calibration(self):
        records = [self.record(person, session) for person in ("a", "b", "c") for session in (1, 2)]
        for person, source, pairs in split_recordings(records):
            self.assertEqual(len(source), 4)
            self.assertTrue(all(r.participant != person for r in source))
            self.assertEqual({(cal.session, test.session) for cal, test in pairs}, {(1, 2), (2, 1)})
            self.assertTrue(all(cal.participant == test.participant == person for cal, test in pairs))

    def test_alignment_moves_center_halfway_and_handles_zero_spread(self):
        target = np.column_stack((np.arange(40), np.zeros(40)))
        source = np.column_stack((4.0 * np.arange(40) + 20, np.ones(40)))
        alignment = Alignment.fit(target, source)
        np.testing.assert_allclose(alignment.gain, [2, 1])
        np.testing.assert_allclose(np.median(alignment.transform(target), axis=0),
                                   (np.median(target, axis=0) + np.median(source, axis=0)) / 2)

    def test_alignment_rejects_too_few_windows(self):
        with self.assertRaisesRegex(ValueError, "Too few"):
            Alignment.fit(np.ones((29, 2)), np.ones((80, 2)))

    def test_participant_bootstrap_is_deterministic(self):
        x = np.array([0.2, -0.1, 0.07])
        self.assertEqual(bootstrap_mean_interval(x), bootstrap_mean_interval(x))
        self.assertEqual(bootstrap_mean_interval(np.zeros(3)), [0.0, 0.0])
