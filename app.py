"""
app.py

ClimateSynth — Clean, dynamic, climate-themed studio for conditional GAN &
WGAN-GP synthetic climate generation, real-vs-synthetic diagnostics, and
self-documenting CSV export.

Run:
    streamlit run app.py
"""

import glob
import json
import os
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import yaml

from src.create_dummy_data import generate_dummy_dataset
from src.evaluate import average_morans_i, distribution_similarity, pearson_corr, rmse
from src.evaluate_advanced import compare_extremes, compare_power_spectra, compare_seasonal_cycle
from src.export import (
    MONTH_NAMES,
    denormalize_channel,
    export_synthetic_csvs,
    load_norm_stats,
    resolve_variable_specs,
)
from src.generate import MAX_SAMPLES, MIN_SAMPLES, build_labels
from src.models import build_generator
from src.train import train_single_model
from src.utils import batched_generate, load_checkpoint

CONFIG_PATH = "configs/config.yaml"
METRIC_SUBSAMPLE = 1500

THEMES = {
    "Aurora Climate (Dual)": {
        "bg": "#06111e",
        "card": "rgba(13, 28, 46, 0.78)",
        "border": "rgba(56, 189, 248, 0.24)",
        "accent": "#22d3ee",
        "accent2": "#34d399",
        "glow": "radial-gradient(circle at 12% 10%, rgba(34, 211, 238, 0.14), transparent 42%), radial-gradient(circle at 88% 15%, rgba(52, 211, 153, 0.10), transparent 38%)",
    },
    "Thermal Anomaly (Temperature)": {
        "bg": "#120b12",
        "card": "rgba(33, 18, 28, 0.78)",
        "border": "rgba(251, 146, 60, 0.28)",
        "accent": "#fb923c",
        "accent2": "#f43f5e",
        "glow": "radial-gradient(circle at 15% 12%, rgba(251, 146, 60, 0.16), transparent 44%), radial-gradient(circle at 85% 18%, rgba(244, 63, 94, 0.11), transparent 38%)",
    },
    "Hydrological Cycle (Precipitation)": {
        "bg": "#04141d",
        "card": "rgba(10, 31, 44, 0.78)",
        "border": "rgba(45, 212, 191, 0.26)",
        "accent": "#2dd4bf",
        "accent2": "#38bdf8",
        "glow": "radial-gradient(circle at 14% 12%, rgba(45, 212, 191, 0.16), transparent 44%), radial-gradient(circle at 86% 18%, rgba(56, 189, 248, 0.12), transparent 40%)",
    },
}

st.set_page_config(page_title="ClimateSynth", page_icon="🌍", layout="wide")


def apply_theme(theme_name: str):
    t = THEMES.get(theme_name, THEMES["Aurora Climate (Dual)"])
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {t["bg"]};
            background-image: {t["glow"]};
            color: #e2e8f0;
        }}
        [data-testid="stSidebar"] {{
            background-color: rgba(7, 16, 29, 0.92);
            border-right: 1px solid {t["border"]};
        }}
        .cs-card {{
            background: {t["card"]};
            border: 1px solid {t["border"]};
            border-radius: 14px;
            padding: 1rem 1.2rem;
            backdrop-filter: blur(10px);
            margin-bottom: 0.75rem;
        }}
        .cs-hero {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
            padding: 0.9rem 1.25rem;
            border-radius: 16px;
            background: {t["card"]};
            border: 1px solid {t["border"]};
            margin-bottom: 1rem;
        }}
        .cs-title {{
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, {t["accent"]}, {t["accent2"]});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }}
        .cs-sub {{
            font-size: 0.85rem;
            color: #94a3b8;
            margin: 0.15rem 0 0 0;
        }}
        .cs-pill {{
            display: inline-block;
            padding: 0.28rem 0.72rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            border: 1px solid {t["border"]};
            background: rgba(15, 23, 42, 0.65);
            color: {t["accent"]};
            margin-left: 0.4rem;
        }}
        div[data-testid="stMetric"] {{
            background: {t["card"]};
            border: 1px solid {t["border"]};
            border-radius: 12px;
            padding: 0.75rem 1rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def discover_checkpoints(checkpoint_dir: str) -> dict:
    """Auto-discover available GAN and WGAN-GP checkpoints."""
    found = {"wgan": [], "gan": []}
    if not os.path.isdir(checkpoint_dir):
        return found

    for path in sorted(glob.glob(os.path.join(checkpoint_dir, "*.pt"))):
        name = os.path.basename(path).lower()
        if name.startswith("gan_"):
            found["gan"].append(path)
        elif name.startswith("wgan_") or name.startswith("generator_"):
            found["wgan"].append(path)

    # Prioritize *_best.pt then *_final.pt
    for k in found:
        found[k].sort(key=lambda p: (0 if "best" in p else (1 if "final" in p else 2), p))
    return found


@st.cache_resource(show_spinner=False)
def load_generator_cached(checkpoint_path: str, mtime: float, use_ema: bool):
    cfg = load_config(CONFIG_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_meta = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_type = ckpt_meta.get("model_type", "wgan")
    model_cfg = ckpt_meta.get("model_cfg", cfg["model"])
    data_cfg = ckpt_meta.get("data_cfg", cfg["data"])

    gen = build_generator(model_cfg, data_cfg, device)
    load_checkpoint(checkpoint_path, gen, device=device, use_ema=use_ema)
    gen.eval()
    return gen, model_type, model_cfg, data_cfg, device


@st.cache_data
def load_real_test(processed_dir: str):
    dp = os.path.join(processed_dir, "test", "data.npy")
    lp = os.path.join(processed_dir, "test", "labels.npy")
    if not os.path.exists(dp):
        return None, None
    return np.load(dp), (np.load(lp) if os.path.exists(lp) else None)


def to_display_field(arr_2d: np.ndarray, spec: dict, physical: bool) -> tuple:
    if not physical or not spec["has_physical"]:
        return arr_2d, "normalized [-1, 1]"
    phys = denormalize_channel(arr_2d, spec)
    u = spec["units"].lower()
    if u in ("k", "kelvin"):
        return phys - 273.15, "°C"
    if "kg" in u and "m-2" in u and "s-1" in u:
        return np.maximum(0.0, phys * 86400.0), "mm/day"
    return phys, spec["units"]


def plotly_spatial_map(field_2d: np.ndarray, title: str, cmap: str, unit_label: str, lat_range, lon_range):
    h, w = field_2d.shape
    lats = np.round(np.linspace(lat_range[0], lat_range[1], h), 1)
    lons = np.round(np.linspace(lon_range[0], lon_range[1], w), 1)
    colorscale = "RdBu_r" if cmap == "RdBu_r" else ("YlGnBu" if cmap == "YlGnBu" else "Viridis")

    fig = px.imshow(
        field_2d,
        x=lons,
        y=lats,
        origin="lower",
        color_continuous_scale=colorscale,
        aspect="auto",
        labels={"x": "Longitude (°E)", "y": "Latitude (°N)", "color": unit_label},
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1", size=11),
        margin=dict(l=10, r=10, t=36, b=10),
        height=330,
        coloraxis_colorbar=dict(title=unit_label, thickness=12, len=0.85),
    )
    return fig


def run_generation_for_checkpoint(ckpt_path, use_ema, labels, inf_batch, seed, cfg):
    gen, mtype, mcfg, dcfg, device = load_generator_cached(ckpt_path, os.path.getmtime(ckpt_path), use_ema)
    t0 = time.time()
    prog = st.progress(0.0, text=f"Generating {len(labels):,} {mtype.upper()} fields...")
    samples = batched_generate(
        gen,
        mcfg["latent_dim"],
        labels,
        batch_size=int(inf_batch),
        device=device,
        progress_callback=lambda done, tot: prog.progress(done / tot, text=f"{mtype.upper()}: {done:,} / {tot:,}"),
        seed=int(seed),
    )
    prog.empty()
    elapsed = time.time() - t0

    gen_dir = cfg["paths"]["generated_dir"]
    os.makedirs(gen_dir, exist_ok=True)
    ts = int(time.time())
    npy_path = os.path.join(gen_dir, f"{mtype}_synth_{len(labels)}_{ts}.npy")
    np.save(npy_path, samples)
    np.save(npy_path.replace(".npy", "_labels.npy"), labels)

    exp_cfg = cfg.get("export", {})
    csv_info = export_synthetic_csvs(
        samples,
        labels,
        cfg,
        npy_path,
        model_type=mtype,
        csv_mode=exp_cfg.get("csv_mode", "both"),
        grid_stride=exp_cfg.get("grid_stride", 2),
        max_grid_samples=exp_cfg.get("max_grid_samples", 250),
        include_physical_units=exp_cfg.get("include_physical_units", True),
    )
    return {
        "model_type": mtype,
        "samples": samples,
        "labels": labels,
        "elapsed": elapsed,
        "npy_path": npy_path,
        "csv_info": csv_info,
    }


def main():
    if not os.path.exists(CONFIG_PATH):
        st.error(f"Missing `{CONFIG_PATH}`.")
        return

    cfg = load_config(CONFIG_PATH)
    data_cfg = cfg["data"]
    ckpt_dir = cfg["paths"]["checkpoint_dir"]
    ckpts = discover_checkpoints(ckpt_dir)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    # ---- Sidebar ----
    with st.sidebar:
        st.markdown("### 🌍 ClimateSynth")
        theme_choice = st.selectbox("Visual Theme", list(THEMES.keys()), index=0)
        apply_theme(theme_choice)

        avail_modes = []
        if ckpts["wgan"]:
            avail_modes.append("WGAN-GP")
        if ckpts["gan"]:
            avail_modes.append("GAN")
        if ckpts["wgan"] and ckpts["gan"]:
            avail_modes.append("Compare Both (GAN vs WGAN-GP)")

        if avail_modes:
            mode = st.radio("Generative Model", avail_modes)
            wgan_ckpt = st.selectbox("WGAN-GP Checkpoint", ckpts["wgan"], format_func=os.path.basename) if ckpts["wgan"] else None
            gan_ckpt = st.selectbox("GAN Checkpoint", ckpts["gan"], format_func=os.path.basename) if ckpts["gan"] else None
        else:
            mode = None
            wgan_ckpt = gan_ckpt = None
            st.warning("No trained checkpoints found yet. Use the **Training Hub** tab.")

        st.divider()
        month_mode = st.radio("Seasonality", ["Balanced Annual", "Specific Month", "Random Months"])
        specific_month = st.selectbox("Month", MONTH_NAMES) if month_mode == "Specific Month" else None

        num_samples = st.number_input(
            f"Samples ({MIN_SAMPLES:,}–{MAX_SAMPLES:,})",
            min_value=MIN_SAMPLES,
            max_value=MAX_SAMPLES,
            value=1000,
            step=500,
        )
        physical_units = st.toggle("Display Physical Units", value=True)
        use_ema = st.toggle("EMA Weights", value=True)

        with st.expander("Generation & CSV Options"):
            seed = st.number_input("Seed", value=42, step=1)
            inf_batch = st.select_slider("Batch Size", options=[64, 128, 256, 512, 1024], value=512)
            grid_stride = st.select_slider("Grid CSV Stride", options=[1, 2, 4], value=cfg.get("export", {}).get("grid_stride", 2))
            cfg.setdefault("export", {})["grid_stride"] = int(grid_stride)

        generate_btn = st.button(
            "Generate Synthetic Climate",
            type="primary",
            use_container_width=True,
            disabled=(mode is None),
        )

    # ---- Header Banner ----
    avail_badges = "".join(
        f'<span class="cs-pill">{lbl}</span>'
        for lbl in (
            [f"Device: {gpu_name}"]
            + (["WGAN-GP Ready"] if ckpts["wgan"] else [])
            + (["GAN Ready"] if ckpts["gan"] else [])
        )
    )
    st.markdown(
        f"""
        <div class="cs-hero">
            <div>
                <p class="cs-title">ClimateSynth Generative Studio</p>
                <p class="cs-sub">Conditional GAN &amp; WGAN-GP for Spatiotemporal Climate Fields + Structured CSV Export</p>
            </div>
            <div>{avail_badges}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- Trigger Generation ----
    if generate_btn and mode is not None:
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        month_idx = MONTH_NAMES.index(specific_month) if specific_month else None
        labels = build_labels(
            int(num_samples),
            cfg["model"].get("num_classes", 12),
            month=month_idx,
            even_months=(month_mode == "Balanced Annual"),
        )
        runs = {}
        if mode in ("WGAN-GP", "Compare Both (GAN vs WGAN-GP)") and wgan_ckpt:
            runs["wgan"] = run_generation_for_checkpoint(wgan_ckpt, use_ema, labels, inf_batch, seed, cfg)
        if mode in ("GAN", "Compare Both (GAN vs WGAN-GP)") and gan_ckpt:
            runs["gan"] = run_generation_for_checkpoint(gan_ckpt, use_ema, labels, inf_batch, seed, cfg)
        st.session_state["runs"] = runs

    runs = st.session_state.get("runs", {})
    norm_stats = load_norm_stats(data_cfg["processed_dir"])
    var_specs = resolve_variable_specs(data_cfg["variables"], cfg, norm_stats)
    spatial_meta = norm_stats.get("_spatial", {})
    lat_range = spatial_meta.get("lat_range", data_cfg.get("lat_range", [-90.0, 90.0]))
    lon_range = spatial_meta.get("lon_range", data_cfg.get("lon_range", [0.0, 360.0]))
    real_test, real_labels = load_real_test(data_cfg["processed_dir"])

    tab_studio, tab_analytics, tab_csv, tab_train = st.tabs(
        ["Spatial Explorer", "Diagnostics & GAN vs WGAN", "CSV Data & Schema", "Training Hub"]
    )

    # =========================================================================
    # TAB 1: SPATIAL EXPLORER
    # =========================================================================
    with tab_studio:
        if not runs:
            st.info("Configure generation settings in the sidebar and click **Generate Synthetic Climate**.")
        else:
            primary_key = "wgan" if "wgan" in runs else list(runs.keys())[0]
            primary = runs[primary_key]
            samples = primary["samples"]
            labels = primary["labels"]

            # Top KPIs
            k_cols = st.columns(4)
            k_cols[0].metric("Samples Generated", f"{samples.shape[0]:,}")
            k_cols[1].metric("Throughput", f"{samples.shape[0] / max(primary['elapsed'], 1e-4):,.0f} / sec")
            for i, spec in enumerate(var_specs[:2]):
                disp, unit_lbl = to_display_field(samples[:, spec["index"]], spec, physical_units)
                k_cols[2 + i].metric(f"Mean {spec['name']}", f"{disp.mean():.2f} {unit_lbl}")

            # Interactive Sample & Variable Inspector
            ctrl_cols = st.columns([2, 1, 1])
            sample_idx = ctrl_cols[0].slider("Inspect Sample Index", 0, samples.shape[0] - 1, 0)
            var_names = [s["name"] for s in var_specs]
            sel_var_name = ctrl_cols[1].selectbox("Climate Variable", var_names)
            sel_spec = next(s for s in var_specs if s["name"] == sel_var_name)
            sel_month = int(labels[sample_idx])
            ctrl_cols[2].metric("Conditioned Month", MONTH_NAMES[sel_month])

            if len(runs) == 2:
                # Side-by-side GAN vs WGAN-GP vs Real
                cols = st.columns(3 if real_test is not None else 2)
                for c_idx, mkey in enumerate(["gan", "wgan"]):
                    field, u_lbl = to_display_field(runs[mkey]["samples"][sample_idx, sel_spec["index"]], sel_spec, physical_units)
                    fig = plotly_spatial_map(
                        field, f"{mkey.upper()} — {sel_var_name} ({MONTH_NAMES[sel_month]})",
                        sel_spec["cmap"], u_lbl, lat_range, lon_range
                    )
                    cols[c_idx].plotly_chart(fig, use_container_width=True)

                if real_test is not None:
                    matches = np.where(real_labels == sel_month)[0] if real_labels is not None else np.array([0])
                    r_idx = matches[0] if len(matches) > 0 else 0
                    r_field, u_lbl = to_display_field(real_test[r_idx, sel_spec["index"]], sel_spec, physical_units)
                    fig_r = plotly_spatial_map(
                        r_field, f"Real CMIP6/Test — {sel_var_name} ({MONTH_NAMES[sel_month]})",
                        sel_spec["cmap"], u_lbl, lat_range, lon_range
                    )
                    cols[2].plotly_chart(fig_r, use_container_width=True)
            else:
                # Single model vs Real side-by-side
                cols = st.columns(2 if real_test is not None else 1)
                field, u_lbl = to_display_field(samples[sample_idx, sel_spec["index"]], sel_spec, physical_units)
                fig = plotly_spatial_map(
                    field, f"{primary_key.upper()} — {sel_var_name} ({MONTH_NAMES[sel_month]})",
                    sel_spec["cmap"], u_lbl, lat_range, lon_range
                )
                cols[0].plotly_chart(fig, use_container_width=True)

                if real_test is not None:
                    matches = np.where(real_labels == sel_month)[0] if real_labels is not None else np.array([0])
                    r_idx = matches[0] if len(matches) > 0 else 0
                    r_field, u_lbl = to_display_field(real_test[r_idx, sel_spec["index"]], sel_spec, physical_units)
                    fig_r = plotly_spatial_map(
                        r_field, f"Real Reference — {sel_var_name} ({MONTH_NAMES[sel_month]})",
                        sel_spec["cmap"], u_lbl, lat_range, lon_range
                    )
                    cols[1].plotly_chart(fig_r, use_container_width=True)

    # =========================================================================
    # TAB 2: DIAGNOSTICS & GAN VS WGAN
    # =========================================================================
    with tab_analytics:
        if not runs or real_test is None:
            st.info("Generate samples (with test data available) to view quantitative diagnostics.")
        else:
            bench_rows = []
            for mkey, rdata in runs.items():
                s_arr = rdata["samples"]
                lbl_arr = rdata["labels"]
                if s_arr.shape[0] > METRIC_SUBSAMPLE:
                    sub_idx = np.random.choice(s_arr.shape[0], METRIC_SUBSAMPLE, replace=False)
                    s_eval, l_eval = s_arr[sub_idx], lbl_arr[sub_idx]
                else:
                    s_eval, l_eval = s_arr, lbl_arr

                for spec in var_specs:
                    idx = spec["index"]
                    psd = compare_power_spectra(real_test, s_eval, idx)
                    ext = compare_extremes(real_test, s_eval, idx)
                    bench_rows.append({
                        "Model": "WGAN-GP" if mkey == "wgan" else "GAN",
                        "Variable": spec["name"],
                        "RMSE ↓": round(rmse(s_eval[:, idx:idx + 1], real_test[:, idx:idx + 1]), 4),
                        "Pearson r ↑": round(pearson_corr(s_eval[:, idx:idx + 1], real_test[:, idx:idx + 1]), 4),
                        "Wasserstein ↓": round(distribution_similarity(s_eval, real_test, idx), 4),
                        "Moran's I (Gen)": round(average_morans_i(s_eval, idx, 25), 4),
                        "Moran's I (Real)": round(average_morans_i(real_test, idx, 25), 4),
                        "PSD Log Err ↓": round(psd["mean_log_spectral_error"], 4),
                        "p99 Rel Err ↓": round(ext["p99"]["relative_error"], 4),
                    })

            st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)

            # Interactive diagnostic plots for selected variable
            diag_var = st.selectbox("Diagnostic Variable", [s["name"] for s in var_specs], key="diag_var")
            d_spec = next(s for s in var_specs if s["name"] == diag_var)
            d_idx = d_spec["index"]

            c1, c2 = st.columns(2)
            # Seasonal Cycle Fidelity
            fig_season = go.Figure()
            if real_labels is not None:
                r_months = [float(real_test[real_labels == m, d_idx].mean()) for m in range(12) if (real_labels == m).any()]
                m_axis = [MONTH_NAMES[m][:3] for m in range(12) if (real_labels == m).any()]
                fig_season.add_trace(go.Scatter(x=m_axis, y=r_months, mode="lines+markers", name="Real", line=dict(width=3, color="#f8fafc")))
            for mkey, rdata in runs.items():
                cyc = compare_seasonal_cycle(real_test, real_labels, rdata["samples"], rdata["labels"], d_idx) if real_labels is not None else {}
                if cyc:
                    fig_season.add_trace(go.Scatter(
                        x=[MONTH_NAMES[m][:3] for m in sorted(cyc)],
                        y=[cyc[m]["generated_mean"] for m in sorted(cyc)],
                        mode="lines+markers",
                        name=mkey.upper(),
                    ))
            fig_season.update_layout(
                title=f"Seasonal Cycle Fidelity — {diag_var}",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.4)",
                font=dict(color="#cbd5e1"),
                height=340,
            )
            c1.plotly_chart(fig_season, use_container_width=True)

            # Power Spectral Density
            fig_psd = go.Figure()
            first_run = list(runs.values())[0]
            psd0 = compare_power_spectra(real_test, first_run["samples"], d_idx)
            freqs = np.arange(1, len(psd0["real_spectrum"]))
            fig_psd.add_trace(go.Scatter(x=freqs, y=psd0["real_spectrum"][1:], mode="lines", name="Real PSD", line=dict(width=3, color="#f8fafc")))
            for mkey, rdata in runs.items():
                psdm = compare_power_spectra(real_test, rdata["samples"], d_idx)
                fig_psd.add_trace(go.Scatter(x=freqs, y=psdm["generated_spectrum"][1:], mode="lines", name=f"{mkey.upper()} PSD"))
            fig_psd.update_yaxes(type="log")
            fig_psd.update_xaxes(type="log", title="Spatial Wavenumber")
            fig_psd.update_layout(
                title=f"Radial Power Spectrum (Spatial Texture) — {diag_var}",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.4)",
                font=dict(color="#cbd5e1"),
                height=340,
            )
            c2.plotly_chart(fig_psd, use_container_width=True)

            # Training benchmark summary if saved on disk
            summary_json = os.path.join(ckpt_dir, "training_summary.json")
            if os.path.exists(summary_json):
                with open(summary_json, "r") as f:
                    tsum = json.load(f)
                if tsum:
                    st.markdown("#### Saved Training Benchmark")
                    st.dataframe(pd.DataFrame([
                        {
                            "Architecture": k.upper(),
                            "Epochs": v.get("epochs_completed"),
                            "Train Time (s)": v.get("elapsed_sec"),
                            "Best Val RMSE": v.get("best_rmse"),
                            "Best Val Corr": v.get("best_corr"),
                            "Final G Loss": v.get("final_g_loss"),
                        }
                        for k, v in tsum.items()
                    ]), use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 3: CSV DATA & SCHEMA
    # =========================================================================
    with tab_csv:
        if not runs:
            st.info("Generate synthetic climate fields first to inspect and download structured CSV exports.")
        else:
            sel_csv_model = st.selectbox("Model Output", list(runs.keys()), format_func=lambda x: x.upper())
            csv_info = runs[sel_csv_model]["csv_info"]

            dl_cols = st.columns(3)
            if "summary_csv" in csv_info and os.path.exists(csv_info["summary_csv"]):
                with open(csv_info["summary_csv"], "rb") as f:
                    dl_cols[0].download_button(
                        f"Download Summary CSV ({csv_info['summary_rows']:,} rows)",
                        data=f.read(),
                        file_name=os.path.basename(csv_info["summary_csv"]),
                        mime="text/csv",
                        use_container_width=True,
                    )
            if "grid_csv" in csv_info and os.path.exists(csv_info["grid_csv"]):
                with open(csv_info["grid_csv"], "rb") as f:
                    dl_cols[1].download_button(
                        f"Download Spatial Grid CSV ({csv_info['grid_rows']:,} rows)",
                        data=f.read(),
                        file_name=os.path.basename(csv_info["grid_csv"]),
                        mime="text/csv",
                        use_container_width=True,
                    )
            if "schema_json" in csv_info and os.path.exists(csv_info["schema_json"]):
                with open(csv_info["schema_json"], "rb") as f:
                    dl_cols[2].download_button(
                        "Download Column Schema JSON",
                        data=f.read(),
                        file_name=os.path.basename(csv_info["schema_json"]),
                        mime="application/json",
                        use_container_width=True,
                    )

            csv_view = st.radio("Preview Table", ["Sample Summary CSV", "Spatiotemporal Grid CSV"], horizontal=True)
            if csv_view == "Sample Summary CSV" and "summary_csv" in csv_info:
                st.dataframe(pd.read_csv(csv_info["summary_csv"], nrows=200), use_container_width=True, hide_index=True)
                st.markdown("##### Column Header Specification")
                st.dataframe(pd.DataFrame(csv_info.get("summary_schema", [])), use_container_width=True, hide_index=True)
            elif "grid_csv" in csv_info:
                st.dataframe(pd.read_csv(csv_info["grid_csv"], nrows=300), use_container_width=True, hide_index=True)
                st.markdown("##### Column Header Specification")
                st.dataframe(pd.DataFrame(csv_info.get("grid_schema", [])), use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 4: TRAINING HUB
    # =========================================================================
    with tab_train:
        t_col1, t_col2 = st.columns([1, 1])
        with t_col1:
            st.markdown("#### Dataset Preparation")
            dummy_n = st.number_input("Synthetic CMIP6-like Samples", min_value=240, max_value=5000, value=1200, step=240)
            if st.button("Build / Refresh Processed Dataset", use_container_width=True):
                with st.spinner("Generating structured climate tensors + norm_stats.yaml..."):
                    full_d, full_l, ns = generate_dummy_dataset(
                        int(dummy_n), tuple(data_cfg["spatial_size"]),
                        data_cfg["variables"], data_cfg.get("variable_metadata", {}),
                        cfg["model"].get("num_classes", 12), cfg["train"].get("seed", 42),
                    )
                    ns["_spatial"] = {
                        "lat_range": list(data_cfg.get("lat_range", [-90.0, 90.0])),
                        "lon_range": list(data_cfg.get("lon_range", [0.0, 360.0])),
                    }
                    n = full_d.shape[0]
                    nt = int(n * data_cfg["train_split"])
                    nv = int(n * data_cfg["val_split"])
                    for sp, (sd, sl) in {
                        "train": (full_d[:nt], full_l[:nt]),
                        "val": (full_d[nt:nt + nv], full_l[nt:nt + nv]),
                        "test": (full_d[nt + nv:], full_l[nt + nv:]),
                    }.items():
                        sp_dir = os.path.join(data_cfg["processed_dir"], sp)
                        os.makedirs(sp_dir, exist_ok=True)
                        np.save(os.path.join(sp_dir, "data.npy"), sd)
                        np.save(os.path.join(sp_dir, "labels.npy"), sl)
                    with open(os.path.join(data_cfg["processed_dir"], "norm_stats.yaml"), "w") as f:
                        yaml.safe_dump(ns, f, sort_keys=False)
                st.cache_data.clear()
                st.success(f"Dataset ready ({dummy_n} samples).")

        with t_col2:
            st.markdown("#### Train GAN & WGAN-GP")
            train_arch = st.selectbox("Architecture(s)", ["both", "wgan", "gan"], format_func=lambda x: {"both": "Both (GAN + WGAN-GP)", "wgan": "WGAN-GP", "gan": "GAN (Spectral Hinge)"}[x])
            train_epochs = st.slider("Epochs", 10, 200, 40, step=10)
            if st.button("Start Fast Training", type="primary", use_container_width=True):
                targets = ["gan", "wgan"] if train_arch == "both" else [train_arch]
                for mtype in targets:
                    prog = st.progress(0.0, text=f"Training {mtype.upper()}...")
                    res = train_single_model(
                        cfg,
                        model_type=mtype,
                        epochs_override=int(train_epochs),
                        progress_callback=lambda ep, tot, gl, al: prog.progress(
                            ep / tot, text=f"{mtype.upper()} Epoch {ep}/{tot} | G={gl:.3f} | Adv={al:.3f}"
                        ),
                    )
                    prog.empty()
                    st.success(f"{mtype.upper()} trained in {res['elapsed_sec']}s — Val RMSE={res['best_rmse']}, Corr={res['best_corr']}")
                st.cache_resource.clear()
                st.rerun()


if __name__ == "__main__":
    main()
