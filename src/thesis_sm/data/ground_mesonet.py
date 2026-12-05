"""Optional Oklahoma Mesonet VWC/FWI/MP derivation from raw Mesonet parquet + geoinfo.csv."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

BAND_ORDER = [
    "DATE",
    "STID",
    "STNM",
    "TIME",
    "RELH",
    "TAIR",
    "WSPD",
    "WVEC",
    "WDIR",
    "WDSD",
    "WSSD",
    "WMAX",
    "RAIN",
    "PRES",
    "SRAD",
    "TA9M",
    "WS2M",
    "TS10",
    "TB10",
    "TS05",
    "TS25",
    "TS60",
    "TR05",
    "TR25",
    "TR60",
]
FLOAT32_BANDS = BAND_ORDER[4:]


def load_geoinfo(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    header_idx = 0
    for i, line in enumerate(lines[:15]):
        upper = line.upper()
        if "STID" in upper and ("NLAT" in upper or "WCR05" in upper or "STNM" in upper):
            header_idx = i
            break

    geo = pd.read_csv(path, sep=None, engine="python", skiprows=header_idx, encoding="utf-8-sig")
    geo.columns = geo.columns.astype(str).str.strip().str.upper()
    if "STID" not in geo.columns:
        raise KeyError(f"Column 'STID' not found in {path}. Found: {geo.columns.tolist()}")
    geo["STID"] = geo["STID"].astype("string").str.strip().str.upper()
    return geo


def derive_mesonet_parquet(
    input_parquet: Path,
    geoinfo_csv: Path,
    output_parquet: Path,
    overwrite: bool = False,
) -> Path:
    """Compute QA, FWI, matric potential, VWC, and VPD for Oklahoma Mesonet stations."""
    if not overwrite and output_parquet.exists() and output_parquet.stat().st_size > 0:
        print(f"[SKIP] {output_parquet} already exists.")
        return output_parquet
    if not input_parquet.exists():
        raise FileNotFoundError(f"Input Mesonet parquet not found: {input_parquet}")
    if not geoinfo_csv.exists():
        raise FileNotFoundError(f"Mesonet geoinfo CSV not found: {geoinfo_csv}")

    df = pd.read_parquet(input_parquet)[BAND_ORDER].copy()
    for col in FLOAT32_BANDS + ["STNM"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] <= -994, col] = np.nan

    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce").dt.date
    df["STID"] = df["STID"].astype("string").str.strip().str.upper()
    df["TIME"] = df["TIME"].astype("string").str.strip()
    df = df.dropna(subset=["DATE", "STID", "STNM"]).copy()
    df["STNM"] = df["STNM"].astype("int32")
    for col in FLOAT32_BANDS:
        df[col] = df[col].astype("float32")

    geo = load_geoinfo(geoinfo_csv)
    geo_num_cols = [
        "NLAT",
        "ELON",
        "ELEV",
        "WCR05",
        "WCS05",
        "A05",
        "N05",
        "WCR25",
        "WCS25",
        "A25",
        "N25",
        "WCR60",
        "WCS60",
        "A60",
        "N60",
    ]
    for col in geo_num_cols:
        if col in geo.columns:
            geo[col] = pd.to_numeric(geo[col], errors="coerce")
            geo.loc[geo[col] <= -990, col] = np.nan

    keep_geo = ["STID", "NLAT", "ELON", "ELEV", "CDIV", "TEXT5", "TEXT25", "TEXT60"] + [
        c for c in geo_num_cols if c not in ("NLAT", "ELON", "ELEV")
    ]
    keep_geo = [c for c in keep_geo if c in geo.columns]
    df = df.merge(geo[keep_geo].drop_duplicates(subset=["STID"]), on="STID", how="left")

    for col in ("NLAT", "ELON", "ELEV"):
        if col in df.columns:
            df[col] = df[col].astype("float32")
    for col in ("CDIV", "TEXT5", "TEXT25", "TEXT60"):
        if col in df.columns:
            df[col] = df[col].astype("string")

    delta_td = np.float32(3.96)
    delta_tw = np.float32(1.38)
    for depth in ("05", "25", "60"):
        tr_col = f"TR{depth}"
        ts_col = f"TS{depth}"
        qa_col = f"SM_QA_PASS_{depth}"
        in_range = df[tr_col].between(1.0, 4.1, inclusive="both")
        non_frozen = df[ts_col].isna() | (df[ts_col] >= 1.25)
        df[qa_col] = (in_range & non_frozen).astype("bool")
        tr_valid = df[tr_col].where(df[qa_col])
        df[f"FWI_{depth}"] = ((delta_td - tr_valid) / (delta_td - delta_tw)).clip(0.0, 1.0).astype("float32")
        mp = -2083.0 / (1.0 + np.exp(-3.35 * (tr_valid - 3.17)))
        df[f"MP_{depth}_kPa"] = mp.astype("float32")
        df[f"WT_{depth}_kPa"] = (-mp).astype("float32")
        if all(c in df.columns for c in (f"WCR{depth}", f"WCS{depth}", f"A{depth}", f"N{depth}")):
            wcr = df[f"WCR{depth}"]
            wcs = df[f"WCS{depth}"]
            alpha = df[f"A{depth}"]
            n_val = df[f"N{depth}"]
            valid_vg = (n_val > 1.0) & (wcs > wcr) & (alpha > 0) & mp.notna()
            denom = np.where(valid_vg, (1.0 + (alpha * (-mp)) ** n_val) ** (1.0 - (1.0 / n_val)), np.nan)
            vwc = np.where(valid_vg, wcr + (wcs - wcr) / denom, np.nan)
            df[f"VWC_{depth}"] = pd.Series(vwc, index=df.index).astype("float32")

    es_kpa = 0.6108 * np.exp((17.27 * df["TAIR"]) / (df["TAIR"] + 237.3))
    ea_kpa = es_kpa * (df["RELH"].clip(0.0, 100.0) / 100.0)
    df["VPD_kPa"] = (es_kpa - ea_kpa).clip(lower=0.0).astype("float32")

    rh_safe = df["RELH"].clip(lower=0.1, upper=100.0)
    gamma = np.log(rh_safe / 100.0) + (17.27 * df["TAIR"]) / (237.3 + df["TAIR"])
    df["TDEW_C"] = ((237.3 * gamma) / (17.27 - gamma)).astype("float32")

    df["DT_AIR_SOIL05_C"] = (df["TAIR"] - df["TS05"]).astype("float32")
    df["DT_9M_1P5M_C"] = (df["TA9M"] - df["TAIR"]).astype("float32")
    wdir_rad = np.deg2rad(df["WDIR"])
    df["U_10M_ms"] = (-df["WSPD"] * np.sin(wdir_rad)).astype("float32")
    df["V_10M_ms"] = (-df["WSPD"] * np.cos(wdir_rad)).astype("float32")

    vg_cols = ["WCR05", "WCS05", "A05", "N05", "WCR25", "WCS25", "A25", "N25", "WCR60", "WCS60", "A60", "N60"]
    df = df.drop(columns=[c for c in vg_cols if c in df.columns])
    df = df.sort_values(["DATE", "STID"], kind="mergesort").reset_index(drop=True)

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_parquet.with_name(output_parquet.name + ".tmp")
    df.to_parquet(tmp_path, index=False, compression="zstd")
    os.replace(tmp_path, output_parquet)
    print(f"Saved enriched Mesonet Parquet: {output_parquet} | Shape: {df.shape}")
    return output_parquet
