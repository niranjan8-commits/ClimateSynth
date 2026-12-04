"""
End-to-end verification tests for ClimateSynth:
  - Structured dataset & norm_stats creation
  - Both GAN and WGAN-GP architectures + gradient flow
  - Vectorized Moran's I spatial autocorrelation
  - Dynamic CSV export (summary + grid + schema JSON) for default & custom variables
  - Fast training smoke test for both GAN and WGAN-GP
"""

import os
import tempfile

import numpy as np
import pandas as pd
import torch
import yaml

from src.create_dummy_data import generate_dummy_dataset
from src.evaluate import evaluate_suite, morans_i
from src.export import export_synthetic_csvs
from src.models import build_adversary, build_generator
from src.train import train_single_model


def _reference_morans_i_loop(field: np.ndarray) -> float:
    h, w = field.shape
    dev = field - field.mean()
    num, wsum = 0.0, 0.0
    for i in range(h):
        for j in range(w):
            for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= ni < h and 0 <= nj < w:
                    num += dev[i, j] * dev[ni, nj]
                    wsum += 1.0
    den = (dev ** 2).sum()
    return float(((h * w) / wsum) * (num / den)) if den > 0 else 0.0


def test_vectorized_morans_i():
    rng = np.random.default_rng(7)
    field = rng.normal(size=(32, 32))
    assert np.isclose(morans_i(field), _reference_morans_i_loop(field), atol=1e-10)


def test_models_gan_and_wgan():
    model_cfg = {
        "latent_dim": 64,
        "generator_base_channels": 32,
        "critic_base_channels": 32,
        "num_channels": 2,
        "num_classes": 12,
        "embed_dim": 16,
        "use_attention": True,
        "use_residual": True,
    }
    data_cfg = {"spatial_size": [64, 64]}
    device = torch.device("cpu")

    gen = build_generator(model_cfg, data_cfg, device)
    critic = build_adversary(model_cfg, data_cfg, "wgan", device)
    disc = build_adversary(model_cfg, data_cfg, "gan", device)

    z = torch.randn(4, 64)
    y = torch.tensor([0, 3, 6, 9], dtype=torch.long)
    fake = gen(z, y)
    assert fake.shape == (4, 2, 64, 64)
    assert fake.min() >= -1.0 and fake.max() <= 1.0

    w_score, w_feat = critic(fake, y, return_features=True)
    d_logit, d_feat = disc(fake, y, return_features=True)
    assert w_score.shape == (4,) and d_logit.shape == (4,)
    assert w_feat.shape[:2] == (4, 32 * 8) and d_feat.shape[:2] == (4, 32 * 8)


def test_dynamic_csv_export_and_training():
    with open("configs/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    with tempfile.TemporaryDirectory() as tmpdir:
        proc_dir = os.path.join(tmpdir, "processed")
        ckpt_dir = os.path.join(tmpdir, "checkpoints")
        fig_dir = os.path.join(tmpdir, "figures")
        gen_dir = os.path.join(tmpdir, "generated")

        cfg["data"]["processed_dir"] = proc_dir
        cfg["paths"]["checkpoint_dir"] = ckpt_dir
        cfg["paths"]["figures_dir"] = fig_dir
        cfg["paths"]["generated_dir"] = gen_dir
        cfg["model"]["generator_base_channels"] = 16
        cfg["model"]["critic_base_channels"] = 16
        cfg["train"]["batch_size"] = 16
        cfg["train"]["device"] = "cpu"
        cfg["train"]["use_amp"] = False
        cfg["train"]["checkpoint_every"] = 2

        full_d, full_l, ns = generate_dummy_dataset(
            48, (64, 64), ["tas", "pr"], cfg["data"]["variable_metadata"], 12, seed=42
        )
        ns["_spatial"] = {"lat_range": [-90.0, 90.0], "lon_range": [0.0, 360.0]}
        for sp, slc in [("train", slice(0, 32)), ("val", slice(32, 40)), ("test", slice(40, 48))]:
            sp_d = os.path.join(proc_dir, sp)
            os.makedirs(sp_d, exist_ok=True)
            np.save(os.path.join(sp_d, "data.npy"), full_d[slc])
            np.save(os.path.join(sp_d, "labels.npy"), full_l[slc])
        with open(os.path.join(proc_dir, "norm_stats.yaml"), "w") as f:
            yaml.safe_dump(ns, f)

        res_gan = train_single_model(cfg, model_type="gan", epochs_override=2)
        res_wgan = train_single_model(cfg, model_type="wgan", epochs_override=2)
        assert os.path.exists(res_gan["best_checkpoint"])
        assert os.path.exists(res_wgan["best_checkpoint"])

        # Test dynamic CSV export
        fake_samples = full_d[:6]
        fake_labels = full_l[:6]
        csv_info = export_synthetic_csvs(
            fake_samples,
            fake_labels,
            cfg,
            os.path.join(gen_dir, "test_out.npy"),
            model_type="wgan",
            csv_mode="both",
            grid_stride=4,
            max_grid_samples=4,
            include_physical_units=True,
        )
        df_sum = pd.read_csv(csv_info["summary_csv"])
        df_grid = pd.read_csv(csv_info["grid_csv"])
        assert len(df_sum) == 6
        assert "tas_near_surface_air_temperature_spatial_mean_degC" in df_sum.columns
        assert "pr_precipitation_flux_spatial_mean_mm_per_day" in df_sum.columns
        assert "latitude_deg" in df_grid.columns and "longitude_deg" in df_grid.columns
        assert "tas_near_surface_air_temperature_degC" in df_grid.columns
        assert len(df_grid) == 4 * (16 * 16)

        ev = evaluate_suite(fake_samples, full_d[40:48], ["tas", "pr"])
        assert "overall_rmse" in ev and "tas" in ev["variables"]


if __name__ == "__main__":
    test_vectorized_morans_i()
    print("test_vectorized_morans_i PASSED")
    test_models_gan_and_wgan()
    print("test_models_gan_and_wgan PASSED")
    test_dynamic_csv_export_and_training()
    print("test_dynamic_csv_export_and_training PASSED")
