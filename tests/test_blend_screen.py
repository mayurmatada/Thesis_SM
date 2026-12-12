import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from thesis_sm.eval.blend_screen import run_blend_screen, ubrmse, within_ubrmse


def _synthetic(tmp: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(1)
    rows = []
    for s in range(10):
        bias, fold = rng.normal(0, 0.03), s % 5
        for t in range(60):
            truth = 0.25 + 0.05 * np.sin(t / 7 + s)
            rows.append(dict(time_idx=t, network="N", station_id=f"s{s}", fold=fold, row=s, col=0,
                             obs=truth, smap=truth + 0.04,
                             pred_cal=truth + bias + rng.normal(0, 0.02),
                             lgbm=truth + 2 * bias + rng.normal(0, 0.02)))
    df = pd.DataFrame(rows)
    champ = tmp / "champ"
    champ.mkdir()
    for k in range(5):
        df[df.fold == k].drop(columns="lgbm").to_parquet(champ / f"preds_fold_{k}.parquet")
    lg = tmp / "lgbm.parquet"
    df[["time_idx", "network", "station_id", "lgbm"]].rename(columns={"lgbm": "pred"}).to_parquet(lg)
    return champ, lg


class BlendScreenTests(unittest.TestCase):
    def test_metrics(self):
        e = np.array([1.0, 3.0, 1.0, 3.0])
        self.assertAlmostEqual(ubrmse(e), 1.0)
        self.assertAlmostEqual(within_ubrmse(e, np.array([0, 0, 1, 1])), 1.0)

    def test_screen_runs_nested(self):
        with tempfile.TemporaryDirectory() as tmp:
            champ, lg = _synthetic(Path(tmp))
            rep = run_blend_screen(champ, lg, n_boot=50)
        self.assertEqual(rep["rows"], 600)
        res = {r["model"]: r for r in rep["results"]}
        self.assertEqual(set(rep["weights"]), {"blend", "decomp", "shrink", "smap_shrink"})
        self.assertEqual(len(rep["weights"]["decomp"]), 5)
        # Independent anomaly noise -> averaging anomalies must reduce within-station error.
        self.assertLess(res["decomp"]["within_ubRMSE"], res["champ"]["within_ubRMSE"])


if __name__ == "__main__":
    unittest.main()
