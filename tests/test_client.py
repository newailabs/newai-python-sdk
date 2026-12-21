import json
import tempfile
import unittest
from pathlib import Path

from newai import QuantaClient


class TestQuantaClient(unittest.TestCase):
    def test_requires_api_key_when_not_dry_run(self) -> None:
        with self.assertRaises(ValueError):
            QuantaClient(api_key="", dry_run=False)

    def test_dry_run_trajectory_and_export(self) -> None:
        client = QuantaClient(dry_run=True)
        run = client.trajectories.create(
            direction="Volatility-adjusted orderflow skewness",
            universe="SP500",
            rounds=5,
        )
        factors = list(run.stream_validated_factors())
        self.assertEqual(len(factors), 1)
        f = factors[0]
        self.assertEqual(f.name, "alpha_vol_skew_04")
        self.assertGreater(f.ic, 0.1)

        with tempfile.TemporaryDirectory() as tmp:
            py_file = f.export_qlib(tmp)
            self.assertTrue(py_file.exists())
            meta_file = Path(tmp) / f"{f.name}.meta.json"
            self.assertTrue(meta_file.exists())
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            self.assertEqual(meta["universe"], "SP500")
            self.assertEqual(meta["generation"], 5)


if __name__ == "__main__":
    unittest.main()
