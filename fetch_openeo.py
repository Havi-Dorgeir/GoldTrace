"""
GoldTrace — Copernicus Sentinel-2 L2A composite fetcher via openEO (CDSE).

Downloads cloud-masked median composites (B02, B03, B04, B08, B11, B12)
for gold processing hubs in Sudan.

Contains modified Copernicus Sentinel data 2019–2026.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import openeo

CDSE_OPENEO_URL = "https://openeo.dataspace.copernicus.eu"

HUBS: dict[str, dict] = {
    "abidiya": {
        "name": "Souq Al-Abidiya (El-Obeidiya)",
        "region": "River Nile State, Sudan",
        "center": (18.270, 34.011),  # lat, lon
        # ~6.7 km x 6.6 km box around 18.270 N, 34.011 E
        "spatial_extent": {
            "west": 33.979,
            "south": 18.240,
            "east": 34.043,
            "north": 18.300,
        },
    },
    "jebel_amer": {
        "name": "Jebel Amer",
        "region": "North Darfur, Sudan",
        "center": (13.998, 23.628),
        "spatial_extent": {
            "west": 23.595,
            "south": 13.968,
            "east": 23.661,
            "north": 14.028,
        },
    },
}

BANDS_OUT = ["B02", "B03", "B04", "B08", "B11", "B12"]
BANDS_LOAD = BANDS_OUT + ["SCL"]


def build_periods(mode: str, start_year: int, end_year: int) -> list[tuple[str, str, str]]:
    """Return list of (label, start_date, end_date)."""
    periods: list[tuple[str, str, str]] = []
    if mode == "yearly":
        # Dry-season November window matching the pitch baseline (Nov 2019..Nov 2026)
        for year in range(start_year, end_year + 1):
            end_d = f"{year}-11-28" if year == 2026 else f"{year}-12-01"
            periods.append((f"{year}", f"{year}-10-20", end_d))
    elif mode == "quarterly":
        q_defs = [
            ("Q1", "01-01", "03-31"),
            ("Q2", "04-01", "06-30"),
            ("Q3", "07-01", "09-30"),
            ("Q4", "10-01", "12-31"),
        ]
        for year in range(start_year, end_year + 1):
            for q_name, s_md, e_md in q_defs:
                if year == 2026 and q_name == "Q4":
                    e_md = "11-28"
                periods.append((f"{year}_{q_name}", f"{year}-{s_md}", f"{year}-{e_md}"))
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return periods


def fetch_composite(
    connection: openeo.Connection,
    spatial_extent: dict[str, float],
    start_date: str,
    end_date: str,
    out_path: Path,
    max_cloud_cover: int = 35,
) -> None:
    cube = connection.load_collection(
        "SENTINEL2_L2A",
        spatial_extent=spatial_extent,
        temporal_extent=[start_date, end_date],
        bands=BANDS_LOAD,
        max_cloud_cover=max_cloud_cover,
    )

    scl = cube.band("SCL")
    # Mask no-data (0), saturated (1), cloud shadows (3), clouds (8, 9), cirrus (10)
    bad_pixels = (
        (scl == 0) | (scl == 1) | (scl == 3) | (scl == 8) | (scl == 9) | (scl == 10)
    )
    clean = cube.filter_bands(BANDS_OUT).mask(bad_pixels)
    median_cube = clean.reduce_dimension(dimension="t", reducer="median")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    median_cube.download(str(out_path), format="GTiff")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch Sentinel-2 L2A composites via CDSE openEO")
    parser.add_argument("--hub", choices=list(HUBS.keys()), default="abidiya")
    parser.add_argument("--mode", choices=["yearly", "quarterly"], default="yearly")
    parser.add_argument("--start-year", type=int, default=2019)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--force", action="store_true", help="Re-download existing GeoTIFFs")
    args = parser.parse_args()

    hub = HUBS[args.hub]
    periods = build_periods(args.mode, args.start_year, args.end_year)
    target_dir = args.out_dir / args.hub / args.mode
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"[GoldTrace] Connecting to {CDSE_OPENEO_URL} ...")
    connection = openeo.connect(CDSE_OPENEO_URL).authenticate_oidc()
    print(f"[GoldTrace] Authenticated. Hub: {hub['name']} ({args.mode}, {len(periods)} periods)")

    failed: list[str] = []
    for idx, (label, start_d, end_d) in enumerate(periods, start=1):
        out_file = target_dir / f"{label}.tif"
        if out_file.exists() and not args.force:
            print(f"  [{idx}/{len(periods)}] {label}: already exists, skipping.")
            continue

        t0 = time.time()
        print(f"  [{idx}/{len(periods)}] {label} ({start_d} .. {end_d}) -> {out_file} ...", flush=True)
        try:
            fetch_composite(
                connection=connection,
                spatial_extent=hub["spatial_extent"],
                start_date=start_d,
                end_date=end_d,
                out_path=out_file,
            )
            dt = time.time() - t0
            size_kb = out_file.stat().st_size / 1024
            print(f"      OK ({size_kb:.0f} KB in {dt:.1f}s)")
        except Exception as exc:
            print(f"      ERROR on {label}: {exc}", file=sys.stderr)
            failed.append(label)

    if failed:
        print(f"\n[GoldTrace] Completed with {len(failed)} failures: {failed}", file=sys.stderr)
        return 1

    print(f"\n[GoldTrace] All {len(periods)} composites saved to {target_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
