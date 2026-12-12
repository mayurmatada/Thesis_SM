"""EXP-05A screen: nested U-Net / Pixel-Z LGBM blends on existing out-of-fold predictions.

No training. All weights are chosen on the other outer folds' rows and applied to the
held-out fold. Anomalies are taken relative to each model's *own* per-station prediction
mean, so the decomposed blend uses no observations at inference.

Usage:
    python -m thesis_sm.eval.blend_screen [--out Outputs/Step4B/diagnostics/exp05a_blend_screen.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["time_idx", "network", "station_id"]
GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
DEFAULT_CHAMP = "Outputs/Step4B/exp00_v2/local_unet/cv5_film_spca_sfam"
DEFAULT_LGBM = "Outputs/Step4B/exp00_v2/baselines/pixelz_lgbm_14d_station_preds.parquet"


def ubrmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean((e - e.mean()) ** 2)))


def within_ubrmse(e: np.ndarray, groups: np.ndarray) -> float:
    centred = e - pd.Series(e).groupby(groups).transform("mean").to_numpy()
    return float(np.sqrt(np.mean(centred**2)))


def load_matched(champ_dir: str | Path, lgbm_path: str | Path, n_folds: int = 5) -> pd.DataFrame:
    champ = pd.concat([pd.read_parquet(Path(champ_dir) / f"preds_fold_{k}.parquet") for k in range(n_folds)])
    lgbm = pd.read_parquet(lgbm_path)[KEY + ["pred"]].rename(columns={"pred": "lgbm"})
    d = champ.merge(lgbm, on=KEY, how="inner")
    d = d[np.isfinite(d[["obs", "pred_cal", "lgbm", "smap"]]).all(axis=1)].reset_index(drop=True)
    d["sta"] = d["network"] + ":" + d["station_id"]
    d["pix"] = d["row"].astype(str) + "_" + d["col"].astype(str)
    return d


def candidate_families(d: pd.DataFrame) -> dict:
    U, L, S = (d[c].to_numpy(np.float64) for c in ("pred_cal", "lgbm", "smap"))
    muU = d.groupby("sta")["pred_cal"].transform("mean").to_numpy(np.float64)
    muL = d.groupby("sta")["lgbm"].transform("mean").to_numpy(np.float64)
    aU, aL = U - muU, L - muL
    return {
        "blend": lambda w: (1 - w) * U + w * L,
        "decomp": lambda w: muU + (1 - w) * aU + w * aL,
        "shrink": lambda w: muU + w * aU,
        "smap_shrink": lambda w: S + w * (U - S),
    }


def nested_predictions(d: pd.DataFrame, families: dict) -> tuple[dict, dict]:
    y, fold = d["obs"].to_numpy(np.float64), d["fold"].to_numpy()
    preds, chosen = {}, {}
    for name, f in families.items():
        out = np.empty(len(d))
        chosen[name] = {}
        for k in np.unique(fold):
            tr, te = fold != k, fold == k
            best = min(GRID, key=lambda w: ubrmse((f(w) - y)[tr]))
            chosen[name][int(k)] = float(best)
            out[te] = f(best)[te]
        preds[name] = out
    return preds, chosen


def pixel_bootstrap_delta(d: pd.DataFrame, e_new: np.ndarray, e_ref: np.ndarray,
                          n_boot: int = 2000, seed: int = 0) -> list[float]:
    _, idx = np.unique(d["pix"].to_numpy(), return_inverse=True)
    n_pix = idx.max() + 1

    def suff(e):
        return np.bincount(idx, minlength=n_pix), np.bincount(idx, e, n_pix), np.bincount(idx, e * e, n_pix)

    def ub(b, n, s1, s2):
        N = (b * n).sum()
        m = (b * s1).sum() / N
        return np.sqrt(max((b * s2).sum() / N - m * m, 0.0))

    sn, sr = suff(e_new), suff(e_ref)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        b = np.bincount(rng.integers(0, n_pix, n_pix), minlength=n_pix)
        draws.append(ub(b, *sn) - ub(b, *sr))
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def run_blend_screen(champ_dir=DEFAULT_CHAMP, lgbm_path=DEFAULT_LGBM, n_boot: int = 2000) -> dict:
    d = load_matched(champ_dir, lgbm_path)
    y, fold, sta = d["obs"].to_numpy(np.float64), d["fold"].to_numpy(), d["sta"].to_numpy()
    U = d["pred_cal"].to_numpy(np.float64)
    preds, chosen = nested_predictions(d, candidate_families(d))
    preds = {"champ": U, "lgbm": d["lgbm"].to_numpy(np.float64), **preds}
    rows = []
    for name, p in preds.items():
        e = p - y
        per = [ubrmse(e[fold == k]) - ubrmse((U - y)[fold == k]) for k in np.unique(fold)]
        rows.append({
            "model": name,
            "ubRMSE": ubrmse(e),
            "within_ubRMSE": within_ubrmse(e, sta),
            "d_ubRMSE": ubrmse(e) - ubrmse(U - y),
            "per_fold_delta": [float(x) for x in per],
            "folds_improved": int(sum(x < 0 for x in per)),
            "folds_ge_0015": int(sum(x <= -0.0015 for x in per)),
            "ci95": None if name == "champ" else pixel_bootstrap_delta(d, e, U - y, n_boot),
        })
    st = d.assign(eu=(U - y) ** 2, es=(d["smap"] - y) ** 2).groupby("sta")[["eu", "es"]].mean()
    harm = st[st["eu"] > st["es"]].assign(ratio=lambda t: t["eu"] / t["es"]).sort_values("ratio", ascending=False)
    return {
        "rows": int(len(d)), "stations": int(d["sta"].nunique()), "pixels": int(d["pix"].nunique()),
        "results": rows, "weights": chosen,
        "do_no_harm": harm.reset_index().to_dict("records"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--champ-dir", default=DEFAULT_CHAMP)
    ap.add_argument("--lgbm", default=DEFAULT_LGBM)
    ap.add_argument("--out", default="Outputs/Step4B/diagnostics/exp05a_blend_screen.json")
    args = ap.parse_args()
    report = run_blend_screen(args.champ_dir, args.lgbm)
    table = pd.DataFrame(report["results"]).drop(columns="per_fold_delta")
    print(f"rows={report['rows']:,} stations={report['stations']} pixels={report['pixels']}")
    print(table.round(5).to_string(index=False))
    print(f"do-no-harm: {len(report['do_no_harm'])}/{report['stations']} stations with champion MSE > raw SMAP MSE")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
