import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from emg_bench import Record, batch, features, folds, read_records, windows


def fixture(person="01", session=1):
    time = np.arange(400)
    labels = np.repeat([1, 2, 0, 7], 100)
    samples = np.column_stack([time + c for c in range(8)])
    return Record(person, session, time, samples, labels)


class BenchTest(unittest.TestCase):
    def test_separates_holdout_subject_and_raw_recording(self):
        records = [fixture(p, i) for p in ("01", "02", "03") for i in (1, 2)]
        all_folds = list(folds(records))
        self.assertEqual(len(all_folds), 12)
        for protocol, train, test in all_folds:
            self.assertNotIn(test.key, {r.key for r in train})
            if protocol == "unseen_person":
                self.assertNotIn(test.participant, {r.participant for r in train})
            else:
                self.assertEqual({r.participant for r in train}, {test.participant})

    def test_timestamp_windows_do_not_mix_labels(self):
        record = fixture()
        x, y = batch(windows(record, 100))
        np.testing.assert_array_equal(y, [1, 2])
        self.assertEqual(x.shape, (2, 16))
        self.assertFalse(windows(record, 150))
        self.assertTrue(all(w.end_ms - w.start_ms == 100 for w in windows(record, 100)))

    def test_timestamp_gap_rejected(self):
        r = fixture()
        keep = (r.time < 20) | (r.time >= 50)
        gappy = Record(r.participant, r.session, r.time[keep], r.samples[keep], r.labels[keep])
        self.assertEqual([w.truth for w in windows(gappy, 100)], [2])

    def test_features_match_known_waveform(self):
        x = np.vstack([np.full(8, v) for v in (-2, 0, 2)])
        np.testing.assert_allclose(features(x), [4 / 3] * 8 + [2] * 8)

    def test_read_zip_by_record_not_extracting_paths(self):
        with TemporaryDirectory() as d:
            path = Path(d, "data.zip")
            header = "time " + " ".join(f"channel{i+1}" for i in range(8)) + " class\n"
            row = lambda i: f"{i} 0 0 0 0 0 0 0 0 1\n"
            with ZipFile(path, "w") as z:
                z.writestr("root/01/1_raw_data_test.txt", header + row(10) + row(11))
                z.writestr("../unsafe.txt", "not a supported dataset member")
            r, = read_records(path)
            self.assertEqual(r.key, ("01", 1))
            self.assertEqual(r.samples.shape, (2, 8))
            self.assertFalse(Path(d, "unsafe.txt").exists())


if __name__ == "__main__":
    unittest.main()
