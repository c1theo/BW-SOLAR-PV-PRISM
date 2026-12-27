"""Fetch official NASA Langley POWER hourly solar irradiance & meteorology corpus (2020-2024)
across all 7 canonical NOAA SURFRAD US Solar Radiation Reference Sites and pin SHA-256 digests.

Data Source:
    NASA Langley Research Center (LaRC) POWER Project (CERES SYN1deg Ed. 4.1 + MERRA-2)
    Community: Renewable Energy (RE), Public Domain (US Federal Government)
    Endpoint: https://power.larc.nasa.gov/api/temporal/hourly/point (UTC standard)

Site Design (5 In-Site Train/Val/Test + 2 Zero-Shot Spatial-OOD Held-Out Climate Zones):
    In-Site (Train 2020-2022, Cal 2023, In-Site Future Test 2024):
        BON - Bondville, IL (40.0519N, -88.3731W, 230m, Humid Continental Midwest)
        DRA - Desert Rock, NV (36.6237N, -116.0195W, 1007m, Arid Mojave Desert)
        FPK - Fort Peck, MT (48.3078N, -105.1017W, 634m, Cold Semi-Arid Northern Plains)
        PSU - Penn State, PA (40.7201N, -77.9309W, 376m, Appalachian Humid Continental)
        SXF - Sioux Falls, SD (43.7340N, -96.6233W, 473m, Upper Midwest Plains)
    Spatial-OOD (Zero-Shot Unseen Climate Zones, Evaluated ONLY on Locked Test 2024):
        TBL - Table Mountain, Boulder, CO (40.1250N, -105.2368W, 1689m, High-Altitude Alpine)
        GWN - Goodwin Creek, MS (34.2547N, -89.8729W, 98m, Humid Subtropical Convective)
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import concurrent.futures
import datetime as dt
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = DATA_DIR / "manifest_solar_pv_sha256.json"
CACHE_PATH = DATA_DIR / "solar_pv_7site_2020_2024.npz"

YEARS = (2020, 2021, 2022, 2023, 2024)

PARAMETERS = [
    "ALLSKY_SFC_SW_DWN",   # GHI (W/m^2)
    "CLRSKY_SFC_SW_DWN",   # NASA reference clear-sky GHI (audit only, never used as future input)
    "ALLSKY_SFC_SW_DNI",   # DNI (W/m^2)
    "ALLSKY_SFC_SW_DIFF",  # DHI (W/m^2)
    "SZA",                 # NASA reported solar zenith angle (deg, audit only)
    "T2M",                 # 2m air temperature (C)
    "RH2M",                # 2m relative humidity (%)
    "WS10M",               # 10m wind speed (m/s)
    "PS",                  # Surface pressure (kPa)
]

SITES = [
    {"code": "BON", "name": "Bondville_IL", "lat": 40.05192, "lon": -88.37309, "elev_m": 230.0, "climate": "Humid_Continental_Midwest", "role": "in_site"},
    {"code": "DRA", "name": "Desert_Rock_NV", "lat": 36.62373, "lon": -116.01947, "elev_m": 1007.0, "climate": "Arid_Mojave_Desert", "role": "in_site"},
    {"code": "FPK", "name": "Fort_Peck_MT", "lat": 48.30783, "lon": -105.10170, "elev_m": 634.0, "climate": "SemiArid_Northern_Plains", "role": "in_site"},
    {"code": "PSU", "name": "Penn_State_PA", "lat": 40.72012, "lon": -77.93085, "elev_m": 376.0, "climate": "Appalachian_Continental", "role": "in_site"},
    {"code": "SXF", "name": "Sioux_Falls_SD", "lat": 43.73403, "lon": -96.62328, "elev_m": 473.0, "climate": "Upper_Midwest_Plains", "role": "in_site"},
    {"code": "TBL", "name": "Table_Mountain_CO", "lat": 40.12498, "lon": -105.23680, "elev_m": 1689.0, "climate": "High_Altitude_Alpine", "role": "spatial_ood"},
    {"code": "GWN", "name": "Goodwin_Creek_MS", "lat": 34.25470, "lon": -89.87290, "elev_m": 98.0, "climate": "Humid_Subtropical_Convective", "role": "spatial_ood"},
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_url(lat: float, lon: float, year: int) -> str:
    p_str = ",".join(PARAMETERS)
    return (
        "https://power.larc.nasa.gov/api/temporal/hourly/point"
        f"?parameters={p_str}&community=RE"
        f"&longitude={lon:.5f}&latitude={lat:.5f}"
        f"&start={year}0101&end={year}1231&time-standard=UTC&format=JSON"
    )


def fetch_site_year_json(site: dict, year: int) -> Path:
    fname = f"nasa_power_{site['code'].lower()}_{year}.json"
    out_path = DATA_DIR / fname
    if out_path.exists() and out_path.stat().st_size > 500_000:
        return out_path
    url = build_url(site["lat"], site["lon"], year)
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "BespokeWorks-SolarPV-PRISM/1.0"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
            parsed = json.loads(raw.decode("utf-8"))
            if "properties" not in parsed or "parameter" not in parsed["properties"]:
                raise RuntimeError(f"Unexpected payload for {site['code']} {year}")
            out_path.write_bytes(raw)
            print(f"[OK] {fname}: {len(raw):,} bytes", flush=True)
            return out_path
        except Exception as exc:
            print(f"[RETRY {attempt+1}] {site['code']} {year}: {exc}", flush=True)
            time.sleep(2.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch NASA POWER for {site['code']} {year}")


def parse_and_pin() -> dict:
    tasks = [(s, yr) for s in SITES for yr in YEARS]
    print(f"[FETCH] Downloading/verifying {len(tasks)} official NASA POWER yearly files...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_site_year_json, s, yr) for s, yr in tasks]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    raw_manifest = {}
    site_arrays = []
    common_keys = None

    for site in SITES:
        site_keys = []
        site_mats = []
        for yr in YEARS:
            fpath = DATA_DIR / f"nasa_power_{site['code'].lower()}_{yr}.json"
            payload = json.loads(fpath.read_text(encoding="utf-8"))
            pmap = payload["properties"]["parameter"]
            keys = sorted(pmap[PARAMETERS[0]].keys())
            mat = np.zeros((len(keys), len(PARAMETERS)), dtype=np.float64)
            missing_counts = {}
            for j, p in enumerate(PARAMETERS):
                vals = np.array([float(pmap[p][k]) for k in keys], dtype=np.float64)
                bad = (vals <= -900.0) | ~np.isfinite(vals)
                missing_counts[p] = int(np.sum(bad))
                mat[:, j] = np.where(bad, np.nan, vals)
            raw_manifest[fpath.name] = {
                "site_code": site["code"],
                "site_name": site["name"],
                "year": yr,
                "lat": site["lat"],
                "lon": site["lon"],
                "elev_m": site["elev_m"],
                "climate": site["climate"],
                "role": site["role"],
                "url": build_url(site["lat"], site["lon"], yr),
                "bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
                "n_hours": len(keys),
                "missing_fill_values": missing_counts,
            }
            site_keys.extend(keys)
            site_mats.append(mat)

        full_mat = np.vstack(site_mats)
        # Strictly causal forward-fill if any isolated NASA fill value exists
        for j in range(len(PARAMETERS)):
            col = full_mat[:, j]
            bad = ~np.isfinite(col)
            if np.any(bad):
                good_idx = np.where(~bad)[0]
                for idx in np.where(bad)[0]:
                    prev = good_idx[good_idx < idx]
                    col[idx] = col[prev[-1]] if len(prev) > 0 else col[good_idx[0]]
                full_mat[:, j] = col

        if common_keys is None:
            common_keys = site_keys
        else:
            assert site_keys == common_keys, f"Timestamp key mismatch for {site['code']}"

        site_arrays.append(full_mat.astype(np.float32))
        print(
            f"  Parsed {site['code']} (2020-2024): T={len(site_keys)}, "
            f"GHI max={full_mat[:,0].max():.1f} W/m^2, mean={full_mat[:,0].mean():.1f} W/m^2",
            flush=True,
        )

    assert common_keys is not None
    n_t = len(common_keys)
    years_arr = np.zeros(n_t, dtype=np.int16)
    months = np.zeros(n_t, dtype=np.int8)
    days = np.zeros(n_t, dtype=np.int8)
    hours = np.zeros(n_t, dtype=np.int8)
    doys = np.zeros(n_t, dtype=np.int16)
    epoch_sec = np.zeros(n_t, dtype=np.int64)

    for i, k in enumerate(common_keys):
        yr = int(k[0:4])
        mo = int(k[4:6])
        dy = int(k[6:8])
        hr = int(k[8:10])
        t_utc = dt.datetime(yr, mo, dy, hr, 0, 0, tzinfo=dt.timezone.utc)
        years_arr[i] = yr
        months[i] = mo
        days[i] = dy
        hours[i] = hr
        doys[i] = int(t_utc.timetuple().tm_yday)
        epoch_sec[i] = int(t_utc.timestamp())

    diffs = np.diff(epoch_sec)
    assert np.all(diffs == 3600), f"Non-hourly gap detected: min={diffs.min()}, max={diffs.max()}"

    data_tensor = np.stack(site_arrays, axis=0)  # (7, 43848, 9)
    site_codes = np.array([s["code"] for s in SITES])
    site_roles = np.array([0 if s["role"] == "in_site" else 1 for s in SITES], dtype=np.int8)
    lats = np.array([s["lat"] for s in SITES], dtype=np.float64)
    lons = np.array([s["lon"] for s in SITES], dtype=np.float64)
    elevs = np.array([s["elev_m"] for s in SITES], dtype=np.float64)

    np.savez_compressed(
        CACHE_PATH,
        data=data_tensor,
        param_names=np.array(PARAMETERS),
        site_codes=site_codes,
        site_roles=site_roles,
        lats=lats,
        lons=lons,
        elevs=elevs,
        years=years_arr,
        months=months,
        days=days,
        hours=hours,
        doys=doys,
        epoch_sec=epoch_sec,
        timestamps=np.array(common_keys),
    )

    manifest = {
        "benchmark": "BW-SOLAR-PV-PRISM",
        "source": "NASA Langley Research Center POWER Project (CERES SYN1deg Ed. 4.1 + MERRA-2)",
        "license": "US Federal Public Domain (NASA POWER Open Data)",
        "time_standard": "UTC",
        "date_span": "20200101..20241231",
        "parameters": PARAMETERS,
        "counts": {
            "n_sites": len(SITES),
            "n_in_site": int(np.sum(site_roles == 0)),
            "n_spatial_ood_sites": int(np.sum(site_roles == 1)),
            "n_hours_per_site": int(n_t),
            "total_site_hours": int(len(SITES) * n_t),
            "n_raw_files": len(raw_manifest),
            "train_years": [2020, 2021, 2022],
            "calibration_year": 2023,
            "locked_test_year": 2024,
        },
        "cache_file": {
            "filename": CACHE_PATH.name,
            "bytes": CACHE_PATH.stat().st_size,
            "sha256": sha256_file(CACHE_PATH),
        },
        "raw_files": raw_manifest,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {CACHE_PATH.name} ({CACHE_PATH.stat().st_size:,} bytes) & {MANIFEST_PATH.name}")
    return manifest


if __name__ == "__main__":
    parse_and_pin()
