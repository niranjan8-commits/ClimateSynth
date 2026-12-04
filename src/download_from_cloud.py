"""
download_from_cloud.py

Streams CMIP6 data directly from the public Pangeo/Google Cloud Zarr
archive — no manual ESGF browsing or file downloads required. Selects the
requested variables/model/experiment/time range, pulls just that subset,
and writes it to data/raw/ as NetCDF files, so it plugs straight into the
existing data_preprocessing.py without any other changes.

How this works under the hood:
  - Google Cloud hosts the entire CMIP6 archive as cloud-native Zarr stores
    (a chunked, cloud-friendly array format), publicly and anonymously
    readable.
  - A single CSV catalog (https://storage.googleapis.com/cmip6/pangeo-cmip6.csv)
    lists every available (model, experiment, variable, ...) combination
    and the corresponding Zarr store path ("zstore").
  - We filter that catalog to what you asked for, then open the matching
    Zarr store(s) with xarray — this streams data on demand rather than
    downloading the whole multi-decade file up front — slice out the time
    range you want, and only THAT gets pulled over the network.

Usage:
    # Default: MIROC6 historical, tas + pr, full available time range
    python -m src.download_from_cloud

    # Specific model/experiment/time range
    python -m src.download_from_cloud \\
        --source_id CanESM5 \\
        --experiment_id historical \\
        --variables tas pr \\
        --start_date 2000-01-01 \\
        --end_date 2014-12-31

Requires: pandas, xarray, zarr, gcsfs, fsspec (already in requirements.txt)
"""

import argparse
import os

import pandas as pd
import xarray as xr

CATALOG_URL = "https://storage.googleapis.com/cmip6/pangeo-cmip6.csv"


def load_catalog(cache_path: str = "data/raw/.pangeo_cmip6_catalog.csv") -> pd.DataFrame:
    """Downloads (and locally caches) the Pangeo CMIP6 catalog CSV. It's a
    few hundred MB with 5M+ rows, so caching it avoids re-downloading on
    every run. Written atomically (temp file + rename) so a network drop
    mid-download never leaves a corrupt cache file behind — on retry,
    load_catalog() will cleanly re-attempt the full download rather than
    silently loading a truncated catalog."""
    if os.path.exists(cache_path):
        print(f"Using cached catalog: {cache_path}")
        return pd.read_csv(cache_path)

    print(f"Downloading CMIP6 catalog from {CATALOG_URL} (this is a one-time, "
          f"largeish download — subsequent runs use the local cache; if this "
          f"gets interrupted, just re-run the command)...")
    df = pd.read_csv(CATALOG_URL)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp_path = cache_path + ".tmp"
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, cache_path)
    print(f"Cached catalog to {cache_path} ({len(df)} rows)")
    return df


def find_zstore(
    catalog: pd.DataFrame,
    source_id: str,
    experiment_id: str,
    variable_id: str,
    table_id: str = "Amon",
    member_id: str = "r1i1p1f1",
) -> str:
    """Filters the catalog for one variable and returns its Zarr store path.
    Falls back to any available member_id (printing a warning) if the
    requested one isn't present, since not every model publishes every
    ensemble member for every variable."""
    matches = catalog[
        (catalog.source_id == source_id)
        & (catalog.experiment_id == experiment_id)
        & (catalog.variable_id == variable_id)
        & (catalog.table_id == table_id)
    ]

    if matches.empty:
        available_models = catalog[catalog.variable_id == variable_id].source_id.unique()
        raise ValueError(
            f"No match for source_id='{source_id}', experiment_id='{experiment_id}', "
            f"variable_id='{variable_id}', table_id='{table_id}'.\n"
            f"Models that DO have '{variable_id}' data: {sorted(available_models)[:15]}..."
        )

    exact = matches[matches.member_id == member_id]
    if exact.empty:
        fallback_member = matches.member_id.iloc[0]
        print(f"[warn] member_id '{member_id}' not found for {variable_id}, "
              f"using '{fallback_member}' instead.")
        return matches.iloc[0].zstore

    return exact.iloc[0].zstore


def stream_variable(
    zstore: str,
    variable_id: str,
    start_date: str = None,
    end_date: str = None,
) -> xr.Dataset:
    """Opens a Zarr store lazily (no data pulled yet) and slices the
    requested time range — only that slice gets pulled over the network
    when we actually save it to disk."""
    import gcsfs

    fs = gcsfs.GCSFileSystem(token="anon")
    mapper = fs.get_mapper(zstore)
    ds = xr.open_zarr(mapper, consolidated=True)

    if start_date or end_date:
        ds = ds.sel(time=slice(start_date, end_date))

    print(f"  {variable_id}: {ds[variable_id].shape} over "
          f"{ds.time.values[0]} to {ds.time.values[-1]}")
    return ds


def download_experiment(catalog, source_id, experiment_id, variables, table_id,
                         member_id, start_date, end_date, output_dir, overwrite):
    """Downloads one or more variables for a single experiment/date range.
    Returns total bytes actually downloaded this call (excludes skipped,
    already-present files)."""
    total_bytes = 0
    for variable_id in variables:
        out_path = os.path.join(
            output_dir, f"{variable_id}_{table_id}_{source_id}_{experiment_id}.nc",
        )

        if os.path.exists(out_path) and not overwrite:
            print(f"\n{variable_id}: '{out_path}' already exists — skipping "
                  f"(use --overwrite to force re-download).")
            continue

        print(f"\nLooking up {variable_id} for {source_id}/{experiment_id}...")
        try:
            zstore = find_zstore(
                catalog, source_id, experiment_id, variable_id,
                table_id=table_id, member_id=member_id,
            )
            print(f"  Found: {zstore}")

            ds = stream_variable(zstore, variable_id, start_date, end_date)

            print(f"  Writing subset to {out_path} (this is where the actual network "
                  f"transfer happens — only the sliced time range, not the full record)...")
            tmp_path = out_path + ".tmp"
            ds[[variable_id]].to_netcdf(tmp_path)
            os.replace(tmp_path, out_path)
            size_mb = os.path.getsize(out_path) / (1024 ** 2)
            print(f"  Saved: {out_path} ({size_mb:.1f} MB)")
            total_bytes += os.path.getsize(out_path)
        except Exception as e:
            print(f"  [error] Failed to download {variable_id}: {e}")
            print(f"  Re-run the same command to retry — variables already "
                  f"saved to '{output_dir}' will be skipped automatically.")
            raise
    return total_bytes


# CMIP6's "historical" experiment ends here by definition — anything after
# this date requires a scenario experiment (a simulated future projection,
# not observed climate), which is why a request spanning both needs two
# separate downloads stitched together.
HISTORICAL_END = "2014-12-31"
SCENARIO_START = "2015-01-01"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_id", default="MIROC6",
                         help="CMIP6 model name, e.g. MIROC6, CanESM5, NorESM2-LM")
    parser.add_argument("--experiment_id", default="historical",
                         help="e.g. historical, ssp245, ssp585")
    parser.add_argument("--scenario", default="ssp245",
                         help="Scenario experiment used automatically for any part of the "
                              "requested range after 2014-12-31, when --experiment_id is "
                              "'historical'. Common choices: ssp126 (low emissions), "
                              "ssp245 (middle-of-the-road, default), ssp585 (high emissions). "
                              "This is model-projected future data, not observed climate.")
    parser.add_argument("--variables", nargs="+", default=["tas", "pr"])
    parser.add_argument("--table_id", default="Amon", help="Amon = monthly atmosphere")
    parser.add_argument("--member_id", default="r1i1p1f1")
    parser.add_argument("--start_date", default=None, help="e.g. 1980-01-01")
    parser.add_argument("--end_date", default=None, help="e.g. 2014-12-31")
    parser.add_argument("--output_dir", default="data/raw")
    parser.add_argument("--overwrite", action="store_true",
                         help="Re-download a variable even if its output file already exists. "
                              "By default, already-downloaded variables are skipped — this is "
                              "what makes re-running the same command after a network drop "
                              "'resume' instead of starting over.")
    args = parser.parse_args()

    catalog = load_catalog()
    os.makedirs(args.output_dir, exist_ok=True)

    # Decide whether this request needs just 'historical', just a scenario,
    # or both stitched together.
    needs_historical = True
    needs_scenario = False
    hist_start, hist_end = args.start_date, args.end_date
    scen_start, scen_end = None, None

    if args.experiment_id == "historical" and args.end_date and args.end_date > HISTORICAL_END:
        needs_scenario = True
        hist_end = HISTORICAL_END
        scen_start = SCENARIO_START
        scen_end = args.end_date
        if args.start_date and args.start_date > HISTORICAL_END:
            needs_historical = False
            scen_start = args.start_date
        print(
            f"Requested range extends past {HISTORICAL_END}, where CMIP6's "
            f"'historical' experiment ends by definition. Automatically also "
            f"pulling '{args.scenario}' scenario data for "
            f"{scen_start} to {scen_end} to cover the rest.\n"
            f"IMPORTANT: unlike the historical portion, the '{args.scenario}' "
            f"portion is a simulated future PROJECTION from a climate model, "
            f"not observed/measured climate — state this clearly if you "
            f"report results using this data."
        )

    total_bytes = 0
    if needs_historical:
        print(f"\n=== Downloading '{args.experiment_id}' "
              f"({hist_start or 'earliest available'} to {hist_end or 'latest available'}) ===")
        total_bytes += download_experiment(
            catalog, args.source_id, args.experiment_id, args.variables,
            args.table_id, args.member_id, hist_start, hist_end,
            args.output_dir, args.overwrite,
        )
    if needs_scenario:
        print(f"\n=== Downloading '{args.scenario}' ({scen_start} to {scen_end}) ===")
        total_bytes += download_experiment(
            catalog, args.source_id, args.scenario, args.variables,
            args.table_id, args.member_id, scen_start, scen_end,
            args.output_dir, args.overwrite,
        )

    print(f"\nDone. Downloaded files are in '{args.output_dir}' "
          f"(this run: {total_bytes / (1024 ** 2):.1f} MB). You can now run:")
    print("  python -m src.data_preprocessing --config configs/config.yaml")


if __name__ == "__main__":
    main()
