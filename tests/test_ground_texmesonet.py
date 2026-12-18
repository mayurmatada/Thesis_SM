"""Targeted unit tests for Phase 1B TexMesonet public-S3 scraper."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pandas as pd
import polars as pl

from thesis_sm.cli import build_parser
from thesis_sm.data.ground_texmesonet import (
    BY_STATION_PREFIX,
    BY_VARIABLE_PREFIX,
    METADATA_KEYS,
    S3_BUCKET_URL,
    STANDARDIZED_SCHEMA,
    fetch_texmesonet_metadata,
    list_s3_prefix,
    probe_texmesonet_schema,
    scrape_texmesonet_5cm,
)


class _FakeResponse:
    def __init__(self, content: bytes, status_code: int = 200) -> None:
        self.content = content
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _MockS3Session:
    """In-memory mock for S3 ListObjectsV2 XML and CSV object downloads."""

    def __init__(self, objects: dict[str, bytes], page_size: int = 2) -> None:
        self.objects = objects
        self.page_size = page_size
        self.requested_urls: list[str] = []
        self.range_headers: list[str | None] = []

    def get(
        self,
        url: str,
        params: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> _FakeResponse:
        self.requested_urls.append(url)
        self.range_headers.append((headers or {}).get("Range"))

        if params and params.get("list-type") == "2":
            prefix = params.get("prefix", "")
            delimiter = params.get("delimiter")
            token = params.get("continuation-token")
            offset = int(token) if token else 0

            matching = sorted(k for k in self.objects if k.startswith(prefix))
            if delimiter:
                prefixes_set: set[str] = set()
                direct_keys: list[str] = []
                for k in matching:
                    rest = k[len(prefix) :]
                    if delimiter in rest:
                        sub = prefix + rest.split(delimiter, 1)[0] + delimiter
                        prefixes_set.add(sub)
                    else:
                        direct_keys.append(k)
                entries = [("prefix", p) for p in sorted(prefixes_set)] + [("key", k) for k in direct_keys]
            else:
                entries = [("key", k) for k in matching]

            page = entries[offset : offset + self.page_size]
            is_trunc = (offset + self.page_size) < len(entries)
            next_tok = str(offset + self.page_size) if is_trunc else ""

            xml_parts = [
                '<?xml version="1.0" encoding="UTF-8"?>',
                '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">',
                f"<IsTruncated>{'true' if is_trunc else 'false'}</IsTruncated>",
            ]
            if next_tok:
                xml_parts.append(f"<NextContinuationToken>{next_tok}</NextContinuationToken>")
            for kind, val in page:
                if kind == "prefix":
                    xml_parts.append(f"<CommonPrefixes><Prefix>{val}</Prefix></CommonPrefixes>")
                else:
                    size = len(self.objects[val])
                    xml_parts.append(
                        f"<Contents><Key>{val}</Key><Size>{size}</Size><ETag>\"etag-{hash(val)}\"</ETag></Contents>"
                    )
            xml_parts.append("</ListBucketResult>")
            return _FakeResponse("".join(xml_parts).encode("utf-8"))

        rel = unquote(url[len(S3_BUCKET_URL) + 1 :])
        if rel not in self.objects:
            return _FakeResponse(b"Not Found", status_code=404)
        data = self.objects[rel]
        if headers and "Range" in headers:
            # Support bytes=0-N
            end_byte = int(headers["Range"].split("-")[1])
            data = data[: end_byte + 1]
        return _FakeResponse(data)

    def close(self) -> None:
        pass


def _build_mock_objects() -> dict[str, bytes]:
    twdb_meta = (
        "Station ID,Station Name,Latitude,Longitude,Elevation (ft),Sensor\n"
        "TWDB01,Austin Test,30.2672,-97.7431,500,CS655\n"
    ).encode("utf-8")
    wtm_meta = (
        "Station ID,Station Name,Latitude,Longitude,Elevation (m)\n"
        "WTM01,Lubbock Test,33.5779,-101.8552,975.0\n"
    ).encode("utf-8")

    # TWDB uses ByVariable with CST/CDT timestamps, % VWC, and °F soil temp
    # 2020-06-15 07:30 America/Chicago == 2020-06-15 12:30 UTC (inside 10:00-16:00 UTC)
    # 2020-06-15 15:00 America/Chicago == 2020-06-15 20:00 UTC (outside 10:00-16:00 UTC)
    twdb_vwc = (
        "Station ID,Timestamp (America/Chicago),Soil Volumetric Water Content 5 cm (%)\n"
        "TWDB01,2020-06-15 07:30:00,25.0\n"
        "TWDB01,2020-06-15 08:00:00,-999\n"
        "TWDB01,2020-06-15 15:00:00,30.0\n"
    ).encode("utf-8")
    twdb_ts = (
        "Station ID,Timestamp (America/Chicago),Soil Temperature 5 cm (degF)\n"
        "TWDB01,2020-06-15 07:30:00,68.0\n"
        "TWDB01,2020-06-15 08:00:00,77.0\n"
        "TWDB01,2020-06-15 15:00:00,86.0\n"
    ).encode("utf-8")

    # WTM falls back to ByStation with UTC timestamps, m3/m3 VWC, and °C soil temp
    wtm_station_csv = (
        "Timestamp (UTC),Soil Volumetric Water Content 5 cm (m3/m3),Soil Temperature 5 cm (degC),Flag\n"
        "2020-06-15 12:30:00,0.18,22.5,OK\n"
        "2020-06-15 22:00:00,0.19,24.0,OK\n"
    ).encode("utf-8")

    return {
        METADATA_KEYS["TWDB"]: twdb_meta,
        METADATA_KEYS["WTM"]: wtm_meta,
        f"{BY_VARIABLE_PREFIX}TWDB/Soil Volumetric Water Content 5 cm/2020/06/TWDB_VWC_2020_06.csv": twdb_vwc,
        f"{BY_VARIABLE_PREFIX}TWDB/Soil Temperature 5 cm/2020/06/TWDB_TS_2020_06.csv": twdb_ts,
        f"{BY_STATION_PREFIX}WTM/WTM01/2020/06/WTM01_2020_06.csv": wtm_station_csv,
    }


class TestGroundTexMesonet(unittest.TestCase):
    def test_s3_pagination_and_probe(self) -> None:
        sess = _MockS3Session(_build_mock_objects(), page_size=1)
        prefixes, objs = list_s3_prefix(f"{BY_VARIABLE_PREFIX}TWDB/", delimiter="/", session=sess)  # type: ignore[arg-type]
        self.assertEqual(len(prefixes), 2)
        self.assertEqual(objs, [])

        report = probe_texmesonet_schema(networks=("TWDB", "WTM"), session=sess)  # type: ignore[arg-type]
        self.assertIn("TWDB", report)
        self.assertEqual(report["TWDB"]["samples"]["vwc"]["vwc_unit"], "%")
        self.assertEqual(report["TWDB"]["samples"]["soil_temp"]["temp_unit"], "F")
        self.assertEqual(report["TWDB"]["samples"]["vwc"]["timezone"], "America/Chicago")
        self.assertIn("by_station", report["WTM"]["samples"])
        self.assertTrue(any(h == "bytes=0-10239" for h in sess.range_headers))

    def test_metadata_harmonization(self) -> None:
        sess = _MockS3Session(_build_mock_objects())
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            meta = fetch_texmesonet_metadata(out_dir, networks=("TWDB", "WTM"), session=sess)  # type: ignore[arg-type]
            self.assertEqual(len(meta), 2)
            self.assertTrue((out_dir / "texmesonet_stations.parquet").exists())
            self.assertTrue((out_dir / "texmesonet_stations.csv").exists())

            twdb = meta[meta["network"] == "TWDB"].iloc[0]
            wtm = meta[meta["network"] == "WTM"].iloc[0]
            self.assertAlmostEqual(float(twdb["elevation_m"]), 500.0 * 0.3048, places=3)
            self.assertEqual(twdb["sensor"], "CS655")
            self.assertEqual(wtm["sensor"], "WTM_Dielectric")

    def test_scrape_units_overpass_manifest_and_schema(self) -> None:
        sess = _MockS3Session(_build_mock_objects())
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            out_pq = scrape_texmesonet_5cm(
                out_dir=out_dir,
                networks=("TWDB", "WTM"),
                start_date="2020-01-01",
                end_date="2020-12-31",
                overpass_window_utc=("10:00", "16:00"),
                workers=2,
                session=sess,  # type: ignore[arg-type]
            )
            self.assertTrue(out_pq.exists())
            df = pl.read_parquet(out_pq)
            self.assertEqual(dict(df.schema), STANDARDIZED_SCHEMA)

            # 15:00 CDT (20:00 UTC) and 22:00 UTC should be filtered out by overpass window
            self.assertEqual(df.height, 3)

            twdb_good = df.filter((pl.col("network") == "TWDB") & pl.col("qa_pass")).row(0, named=True)
            self.assertAlmostEqual(twdb_good["soil_moisture"], 0.25, places=4)
            self.assertAlmostEqual(twdb_good["soil_temp_c"], 20.0, places=3)
            self.assertAlmostEqual(twdb_good["minutes_from_1230_utc"], 0.0, places=3)

            twdb_missing = df.filter((pl.col("network") == "TWDB") & (~pl.col("qa_pass"))).row(0, named=True)
            self.assertIsNone(twdb_missing["soil_moisture"])
            self.assertAlmostEqual(twdb_missing["soil_temp_c"], 25.0, places=3)

            wtm_row = df.filter(pl.col("network") == "WTM").row(0, named=True)
            self.assertAlmostEqual(wtm_row["soil_moisture"], 0.18, places=4)
            self.assertAlmostEqual(wtm_row["soil_temp_c"], 22.5, places=3)

            manifest = json.loads((out_dir / "scrape_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["completed_keys"]), 3)

            # Resumable skip: remove final parquet but keep yearly + manifest, ensure no CSV re-downloads
            out_pq.unlink()
            sess.requested_urls.clear()
            scrape_texmesonet_5cm(
                out_dir=out_dir,
                networks=("TWDB", "WTM"),
                start_date="2020-01-01",
                end_date="2020-12-31",
                overpass_window_utc=("10:00", "16:00"),
                workers=2,
                session=sess,  # type: ignore[arg-type]
            )
            csv_downloads = [u for u in sess.requested_urls if u.endswith(".csv") and "Metadata" not in u]
            self.assertEqual(csv_downloads, [])

            # Full-day mode keeps all rows
            full_pq = scrape_texmesonet_5cm(
                out_dir=out_dir,
                networks=("TWDB", "WTM"),
                start_date="2020-01-01",
                end_date="2020-12-31",
                overpass_window_utc=None,
                workers=1,
                overwrite=True,
                session=sess,  # type: ignore[arg-type]
            )
            self.assertEqual(pl.read_parquet(full_pq).height, 5)

    def test_cli_parser_scrape_texmesonet(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["scrape-texmesonet", "--probe-only", "--networks", "TWDB", "--full-day"])
        self.assertTrue(args.probe_only)
        self.assertTrue(args.full_day)
        self.assertEqual(args.networks, ["TWDB"])

    def test_by_variable_real_s3_schema_uses_utc_and_station_name_join(self) -> None:
        import numpy as np
        import pandas as pd
        from thesis_sm.data.ground_texmesonet import _parse_by_variable_csv, _to_standardized_polars

        csv_bytes = (
            "NAME,STATE,COUNTY,LATITUDE,LONGITUDE,DATE_TIME_CST,DATE_TIME_UTC,"
            "Soil Volumetric Water Content 5 cm (Centimeters Cubed per Centimeters Cubed)\n"
            "Alamito Ranch,TX,Presidio,30.0309,-103.9954,2020-06-01 07:30:00,2020-06-01 12:30:00,0.245\n"
            "Unknown Site,TX,Lubbock,33.58,-101.85,2020-06-01 08:00:00,2020-06-01 13:00:00,0.310\n"
        ).encode("utf-8")

        parsed = _parse_by_variable_csv(csv_bytes, "soil_moisture", "TWDB", (10 * 60, 16 * 60))
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed["timestamp"].dt.hour.tolist(), [12, 13])

        meta_df = pd.DataFrame(
            {
                "network": ["TWDB"],
                "station_id": ["93"],
                "station_name": ["Alamito Ranch"],
                "latitude": [30.030899],
                "longitude": [-103.995399],
                "elevation_m": [4137.0],
                "sensor": ["CS655"],
            }
        )
        out = _to_standardized_polars(parsed.assign(soil_temp_c=np.float32(np.nan)), meta_df)
        self.assertEqual(out.height, 2)
        row_93 = out.filter(pl.col("station_id") == "93")
        self.assertEqual(row_93.height, 1)
        self.assertAlmostEqual(float(row_93["soil_moisture"][0]), 0.245, places=3)

    def test_by_variable_2023_offset_utc_parses_natively_in_polars(self) -> None:
        from unittest.mock import patch
        from thesis_sm.data.ground_texmesonet import _parse_by_variable_csv_polars

        csv_bytes = (
            "NAME,STATE,COUNTY,LATITUDE,LONGITUDE,DATE_TIME_CST,DATE_TIME_UTC,"
            "Soil Volumetric Water Content 5 cm (Centimeters Cubed per Centimeters Cubed)\n"
            "Alamito Ranch,TX,Presidio,30.0309,-103.9954,2023-01-01T00:00:00-06:00,2023-01-01T12:30:00+00:00,0.11\n"
        ).encode("utf-8")
        with patch("thesis_sm.data.ground_texmesonet._parse_timestamps_utc", side_effect=AssertionError("Should not fall back")):
            out = _parse_by_variable_csv_polars(csv_bytes, "soil_moisture", "TWDB", (10 * 60, 16 * 60))
        self.assertEqual(out.height, 1)
        self.assertEqual(out["timestamp"].dt.hour().to_list(), [12])


if __name__ == "__main__":
    unittest.main()
