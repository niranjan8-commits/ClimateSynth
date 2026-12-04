"""
export.py

Dynamic, self-documenting CSV exporter for ClimateSynth synthetic climate fields.
Generates descriptive CSV files whose headers explicitly specify what each column
represents (variable, physical quantity, unit, statistic/spatial coordinate, and
source model architecture), adapting dynamically to any configured variables and
normalization stats.
"""

import json
import os
import re

import numpy as np
import pandas as pd
import yaml

from src.evaluate import morans_i

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

SEASONS = {
    0: "DJF", 1: "DJF", 11: "DJF",
    2: "MAM", 3: "MAM", 4: "MAM",
    5: "JJA", 6: "JJA", 7: "JJA",
    8: "SON", 9: "SON", 10: "SON",
}


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text.strip()).strip("_").lower()


def load_norm_stats(processed_dir: str) -> dict:
    stats_path = os.path.join(processed_dir, "norm_stats.yaml")
    if os.path.exists(stats_path):
        with open(stats_path, "r") as f:
            return yaml.safe_load(f) or {}
    return {}


def resolve_variable_specs(variables: list, cfg: dict, norm_stats: dict) -> list:
    """
    Build rich, dynamic per-variable metadata from norm_stats.yaml + config.yaml.
    Works for standard CMIP6 variables (tas, pr) as well as any custom variable.
    """
    var_meta_cfg = cfg.get("data", {}).get("variable_metadata", {})
    specs = []
    for idx, var in enumerate(variables):
        ns = norm_stats.get(var, {})
        mc = var_meta_cfg.get(var, {})
        long_name = ns.get("long_name") or mc.get("long_name") or var
        units = ns.get("units") or mc.get("units") or "norm"
        vmin = ns.get("min", mc.get("default_min"))
        vmax = ns.get("max", mc.get("default_max"))
        has_physical = vmin is not None and vmax is not None and (float(vmax) > float(vmin))
        specs.append({
            "index": idx,
            "name": var,
            "long_name": str(long_name),
            "slug": _slug(long_name),
            "units": str(units),
            "unit_slug": _slug(str(units)) if units != "norm" else "norm",
            "min": float(vmin) if has_physical else None,
            "max": float(vmax) if has_physical else None,
            "has_physical": has_physical,
            "cmap": mc.get("cmap", "RdBu_r" if "tas" in var.lower() else ("YlGnBu" if "pr" in var.lower() else "viridis")),
        })
    return specs


def denormalize_channel(arr: np.ndarray, spec: dict) -> np.ndarray:
    """Convert normalized [-1, 1] values back to original physical units."""
    if not spec["has_physical"]:
        return arr.astype(np.float32)
    vmin, vmax = spec["min"], spec["max"]
    return ((arr + 1.0) * 0.5 * (vmax - vmin) + vmin).astype(np.float32)


def _derived_unit_info(spec: dict):
    """Provide intuitive secondary physical units (e.g. K -> degC, kg m-2 s-1 -> mm/day)."""
    u = spec["units"].strip().lower()
    if u in ("k", "kelvin"):
        return "degC", lambda x: x - 273.15, "degrees Celsius"
    if "kg" in u and "m-2" in u and "s-1" in u:
        return "mm_per_day", lambda x: np.maximum(0.0, x * 86400.0), "millimeters per day"
    return None, None, None


def build_summary_dataframe(
    samples: np.ndarray,
    labels: np.ndarray,
    variables: list,
    cfg: dict,
    norm_stats: dict,
    model_type: str = "wgan",
    include_physical_units: bool = True,
) -> tuple:
    """
    Build a 1-row-per-sample summary CSV DataFrame with self-documenting column
    headers specifying variable name, physical meaning, statistic, and unit.
    Returns (df, column_dictionary).
    """
    specs = resolve_variable_specs(variables, cfg, norm_stats)
    n_samples = samples.shape[0]
    arch_label = "WGAN-GP" if model_type.lower() == "wgan" else "GAN"

    col_dict = [
        {"column": "sample_id", "represents": "Zero-based index of generated synthetic sample", "units": "index", "variable": "metadata"},
        {"column": "model_architecture", "represents": "Generative model architecture used (GAN or WGAN-GP)", "units": "category", "variable": "metadata"},
        {"column": "month_index_0_to_11", "represents": "Conditioned calendar month index (0=Jan .. 11=Dec)", "units": "month_idx", "variable": "metadata"},
        {"column": "month_name", "represents": "Conditioned calendar month name", "units": "category", "variable": "metadata"},
        {"column": "season", "represents": "Meteorological season (DJF, MAM, JJA, SON)", "units": "category", "variable": "metadata"},
    ]

    data = {
        "sample_id": np.arange(n_samples, dtype=np.int64),
        "model_architecture": [arch_label] * n_samples,
        "month_index_0_to_11": labels.astype(np.int64),
        "month_name": [MONTH_NAMES[int(m) % 12] for m in labels],
        "season": [SEASONS[int(m) % 12] for m in labels],
    }

    for spec in specs:
        c = spec["index"]
        if c >= samples.shape[1]:
            continue
        ch_norm = samples[:, c]  # (N, H, W)
        prefix = f"{spec['name']}_{spec['slug']}"

        if include_physical_units and spec["has_physical"]:
            ch_phys = denormalize_channel(ch_norm, spec)
            d_unit, d_fn, d_desc = _derived_unit_info(spec)
            if d_fn is not None:
                ch_disp = d_fn(ch_phys)
                unit_tag = d_unit
                unit_desc = d_desc
            else:
                ch_disp = ch_phys
                unit_tag = spec["unit_slug"]
                unit_desc = spec["units"]
        else:
            ch_disp = ch_norm
            unit_tag = "norm_minus1_to_1"
            unit_desc = "normalized [-1, 1]"

        flat = ch_disp.reshape(n_samples, -1)
        stats_map = [
            ("spatial_mean", np.mean(flat, axis=1), "Spatial mean across grid"),
            ("spatial_std", np.std(flat, axis=1), "Spatial standard deviation across grid"),
            ("spatial_min", np.min(flat, axis=1), "Spatial minimum across grid"),
            ("spatial_p05", np.percentile(flat, 5, axis=1), "5th spatial percentile"),
            ("spatial_median", np.percentile(flat, 50, axis=1), "50th spatial percentile (median)"),
            ("spatial_p95", np.percentile(flat, 95, axis=1), "95th spatial percentile"),
            ("spatial_p99", np.percentile(flat, 99, axis=1), "99th spatial percentile (extreme)"),
            ("spatial_max", np.max(flat, axis=1), "Spatial maximum across grid"),
        ]

        for stat_key, values, stat_desc in stats_map:
            col_name = f"{prefix}_{stat_key}_{unit_tag}"
            data[col_name] = np.round(values, 6)
            col_dict.append({
                "column": col_name,
                "represents": f"{spec['long_name']} ({spec['name']}): {stat_desc}",
                "units": unit_desc,
                "variable": spec["name"],
            })

        # Normalized mean + spatial autocorrelation (Moran's I)
        norm_col = f"{prefix}_mean_normalized_minus1_to_1"
        data[norm_col] = np.round(ch_norm.reshape(n_samples, -1).mean(axis=1), 6)
        col_dict.append({
            "column": norm_col,
            "represents": f"{spec['long_name']} ({spec['name']}): Normalized spatial mean in [-1, 1]",
            "units": "normalized [-1, 1]",
            "variable": spec["name"],
        })

        moran_col = f"{prefix}_spatial_morans_i"
        data[moran_col] = np.round([morans_i(ch_norm[i]) for i in range(n_samples)], 5)
        col_dict.append({
            "column": moran_col,
            "represents": f"{spec['long_name']} ({spec['name']}): Rook Moran's I spatial autocorrelation",
            "units": "dimensionless [-1, 1]",
            "variable": spec["name"],
        })

    return pd.DataFrame(data), col_dict


def export_grid_csv_streaming(
    samples: np.ndarray,
    labels: np.ndarray,
    variables: list,
    cfg: dict,
    norm_stats: dict,
    csv_path: str,
    model_type: str = "wgan",
    grid_stride: int = 2,
    max_samples: int = 250,
    include_physical_units: bool = True,
    chunk_samples: int = 25,
) -> tuple:
    """
    Stream a tidy spatiotemporal grid CSV (1 row per grid cell per sample) to
    disk with bounded memory and self-documenting column headers.
    Returns (rows_written, column_dictionary).
    """
    specs = resolve_variable_specs(variables, cfg, norm_stats)
    arch_label = "WGAN-GP" if model_type.lower() == "wgan" else "GAN"

    n_total, _, h, w = samples.shape
    n_export = min(n_total, max_samples) if max_samples and max_samples > 0 else n_total
    stride = max(1, int(grid_stride))

    spatial_meta = norm_stats.get("_spatial", {})
    lat_range = spatial_meta.get("lat_range", cfg.get("data", {}).get("lat_range", [-90.0, 90.0]))
    lon_range = spatial_meta.get("lon_range", cfg.get("data", {}).get("lon_range", [0.0, 360.0]))

    lat_coords = np.linspace(float(lat_range[0]), float(lat_range[1]), h)[::stride]
    lon_coords = np.linspace(float(lon_range[0]), float(lon_range[1]), w)[::stride]

    rows_idx = np.arange(0, h, stride)
    cols_idx = np.arange(0, w, stride)
    rr, cc = np.meshgrid(rows_idx, cols_idx, indexing="ij")
    ll_lat, ll_lon = np.meshgrid(lat_coords, lon_coords, indexing="ij")
    rr_flat = rr.ravel()
    cc_flat = cc.ravel()
    lat_flat = np.round(ll_lat.ravel(), 4)
    lon_flat = np.round(ll_lon.ravel(), 4)
    cells_per_sample = len(rr_flat)

    col_dict = [
        {"column": "sample_id", "represents": "Zero-based index of generated synthetic sample", "units": "index", "variable": "metadata"},
        {"column": "model_architecture", "represents": "Generative model architecture used (GAN or WGAN-GP)", "units": "category", "variable": "metadata"},
        {"column": "month_index_0_to_11", "represents": "Conditioned calendar month index (0=Jan .. 11=Dec)", "units": "month_idx", "variable": "metadata"},
        {"column": "month_name", "represents": "Conditioned calendar month name", "units": "category", "variable": "metadata"},
        {"column": "season", "represents": "Meteorological season (DJF, MAM, JJA, SON)", "units": "category", "variable": "metadata"},
        {"column": "grid_row", "represents": "Spatial grid latitude index (0-based)", "units": "pixel_y", "variable": "spatial"},
        {"column": "grid_col", "represents": "Spatial grid longitude index (0-based)", "units": "pixel_x", "variable": "spatial"},
        {"column": "latitude_deg", "represents": "Grid cell latitude coordinate in degrees", "units": "degrees_north", "variable": "spatial"},
        {"column": "longitude_deg", "represents": "Grid cell longitude coordinate in degrees", "units": "degrees_east", "variable": "spatial"},
    ]

    var_col_specs = []
    for spec in specs:
        if spec["index"] >= samples.shape[1]:
            continue
        prefix = f"{spec['name']}_{spec['slug']}"
        d_unit, d_fn, d_desc = _derived_unit_info(spec)

        phys_col = None
        disp_col = None
        if include_physical_units and spec["has_physical"]:
            phys_col = f"{prefix}_{spec['unit_slug']}"
            col_dict.append({
                "column": phys_col,
                "represents": f"{spec['long_name']} ({spec['name']}) physical grid value",
                "units": spec["units"],
                "variable": spec["name"],
            })
            if d_fn is not None:
                disp_col = f"{prefix}_{d_unit}"
                col_dict.append({
                    "column": disp_col,
                    "represents": f"{spec['long_name']} ({spec['name']}) converted to {d_desc}",
                    "units": d_desc,
                    "variable": spec["name"],
                })

        norm_col = f"{prefix}_normalized_minus1_to_1"
        col_dict.append({
            "column": norm_col,
            "represents": f"{spec['long_name']} ({spec['name']}) raw generator output in [-1, 1]",
            "units": "normalized [-1, 1]",
            "variable": spec["name"],
        })
        var_col_specs.append((spec, phys_col, disp_col, d_fn, norm_col))

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    rows_written = 0
    first_chunk = True

    for start in range(0, n_export, chunk_samples):
        end = min(start + chunk_samples, n_export)
        k = end - start

        s_ids = np.repeat(np.arange(start, end, dtype=np.int64), cells_per_sample)
        m_ids = np.repeat(labels[start:end].astype(np.int64), cells_per_sample)

        chunk_data = {
            "sample_id": s_ids,
            "model_architecture": [arch_label] * (k * cells_per_sample),
            "month_index_0_to_11": m_ids,
            "month_name": [MONTH_NAMES[int(m) % 12] for m in m_ids],
            "season": [SEASONS[int(m) % 12] for m in m_ids],
            "grid_row": np.tile(rr_flat, k),
            "grid_col": np.tile(cc_flat, k),
            "latitude_deg": np.tile(lat_flat, k),
            "longitude_deg": np.tile(lon_flat, k),
        }

        sub = samples[start:end, :, ::stride, ::stride]
        for spec, phys_col, disp_col, d_fn, norm_col in var_col_specs:
            c = spec["index"]
            vals_norm = sub[:, c].reshape(-1)
            if phys_col is not None:
                vals_phys = denormalize_channel(vals_norm, spec)
                chunk_data[phys_col] = np.round(vals_phys, 7)
                if disp_col is not None and d_fn is not None:
                    chunk_data[disp_col] = np.round(d_fn(vals_phys), 5)
            chunk_data[norm_col] = np.round(vals_norm, 6)

        df_chunk = pd.DataFrame(chunk_data)
        df_chunk.to_csv(csv_path, mode="w" if first_chunk else "a", header=first_chunk, index=False)
        first_chunk = False
        rows_written += len(df_chunk)

    return rows_written, col_dict


def export_synthetic_csvs(
    samples: np.ndarray,
    labels: np.ndarray,
    cfg: dict,
    base_output_path: str,
    model_type: str = "wgan",
    csv_mode: str = "both",
    grid_stride: int = 2,
    max_grid_samples: int = 250,
    include_physical_units: bool = True,
) -> dict:
    """
    Export generated synthetic climate data to descriptive CSV file(s) and
    save a JSON column-definition schema alongside them.
    """
    if csv_mode == "none":
        return {}

    variables = cfg["data"]["variables"]
    norm_stats = load_norm_stats(cfg["data"]["processed_dir"])
    stem = os.path.splitext(base_output_path)[0]
    outputs = {}

    if csv_mode in ("summary", "both"):
        summary_csv = f"{stem}_summary.csv"
        os.makedirs(os.path.dirname(os.path.abspath(summary_csv)), exist_ok=True)
        df_sum, sum_dict = build_summary_dataframe(
            samples, labels, variables, cfg, norm_stats, model_type=model_type,
            include_physical_units=include_physical_units,
        )
        df_sum.to_csv(summary_csv, index=False)
        outputs["summary_csv"] = summary_csv
        outputs["summary_rows"] = len(df_sum)
        outputs["summary_schema"] = sum_dict

    if csv_mode in ("grid", "both"):
        grid_csv = f"{stem}_grid.csv"
        grid_rows, grid_dict = export_grid_csv_streaming(
            samples, labels, variables, cfg, norm_stats, grid_csv,
            model_type=model_type, grid_stride=grid_stride, max_samples=max_grid_samples,
            include_physical_units=include_physical_units,
        )
        outputs["grid_csv"] = grid_csv
        outputs["grid_rows"] = grid_rows
        outputs["grid_schema"] = grid_dict

    schema_path = f"{stem}_csv_schema.json"
    os.makedirs(os.path.dirname(os.path.abspath(schema_path)), exist_ok=True)
    with open(schema_path, "w") as f:
        json.dump(
            {
                "model_architecture": "WGAN-GP" if model_type.lower() == "wgan" else "GAN",
                "variables": variables,
                "num_samples": int(samples.shape[0]),
                "spatial_shape": [int(samples.shape[2]), int(samples.shape[3])],
                "summary_columns": outputs.get("summary_schema", []),
                "grid_columns": outputs.get("grid_schema", []),
            },
            f,
            indent=2,
        )
    outputs["schema_json"] = schema_path
    return outputs
