# ClimateSynth: Conditional GAN & WGAN-GP for Synthetic Climate Datasets

ClimateSynth is an end-to-end deep generative framework that trains **both Conditional WGAN-GP** and **Conditional Spectral-Norm GAN (Hinge/BCE)** models on CMIP6 climate grids (`tas`, `pr`, or custom variables) to generate realistic, seasonally conditioned synthetic climate fields and export them in **self-documenting CSV** and tensor formats.

## Key Capabilities

- **Dual Generative Architectures (`GAN` & `WGAN-GP`)**:
  - **Conditional WGAN-GP (`src/models/critic.py`)**: Residual downsampling Critic with Spectral Normalization, SAGAN Self-Attention (`16x16`), Projection Conditioning, and lazy FP32 Gradient Penalty.
  - **Conditional GAN (`src/models/discriminator.py`)**: Residual Spectral-Norm Discriminator supporting Hinge-GAN / BCE loss with Projection Conditioning and lazy R1 regularization.
  - **Conditional Residual Generator (`src/models/generator.py`)**: Upsample + Conv2d residual blocks with Conditional BatchNorm at every scale (eliminates checkerboard artifacts) and Self-Attention.
- **High-Speed Training (`src/train.py`)**:
  - CUDA Automatic Mixed Precision (AMP) with `GradScaler`
  - `FastTensorBatcher` (in-memory / GPU-resident batching, eliminating Windows DataLoader worker overhead)
  - Vectorized Moran's I spatial autocorrelation (~200x faster)
  - EMA generator weight averaging + validation-based early stopping
- **Dynamic, Self-Documenting CSV Export (`src/export.py`)**:
  - Automatically denormalizes fields into physical units (`K`, `°C`, `kg m-2 s-1`, `mm/day`) using `norm_stats.yaml`.
  - Exports **Sample Summary CSV** (`*_summary.csv`) and **Spatiotemporal Grid CSV** (`*_grid.csv`) with explicit descriptive column headers (e.g. `tas_near_surface_air_temperature_spatial_mean_degC`, `latitude_deg`, `longitude_deg`) plus a companion `*_csv_schema.json`.
- **Dynamic Climate-Themed Studio (`app.py`)**:
  - Interactive Spatial Explorer (GAN vs. WGAN-GP vs. Real), Quantitative Diagnostics & Benchmarks, Live CSV Data & Schema Explorer, and an integrated Training Hub.

## Project Structure

```text
ClimateSynth/
├── app.py                     # Dynamic, climate-themed Streamlit studio
├── configs/config.yaml        # Model, training, AMP, and CSV export configuration
├── data/
│   ├── raw/                   # Raw CMIP6 .nc files
│   └── processed/             # Normalized train/val/test tensors + norm_stats.yaml
├── src/
│   ├── create_dummy_data.py   # Physically structured synthetic CMIP6-like dataset
│   ├── data_preprocessing.py  # CMIP6 NetCDF merging, NaN handling, regridding & normalization
│   ├── download_from_cloud.py # Pangeo/GCS CMIP6 Zarr streaming downloader
│   ├── dataset.py             # ClimateDataset + FastTensorBatcher
│   ├── models/
│   │   ├── attention.py       # SelfAttention2d & ConditionalBatchNorm2d
│   │   ├── generator.py       # Conditional Residual Self-Attention Generator
│   │   ├── critic.py          # Conditional WGAN-GP Critic
│   │   └── discriminator.py   # Conditional GAN Discriminator
│   ├── train.py               # Dual GAN / WGAN-GP trainer (--model_type gan|wgan|both)
│   ├── export.py              # Dynamic CSV & column-schema exporter
│   ├── generate.py            # Large-scale generation (100–100,000 samples) + CSV export
│   ├── evaluate.py            # Vectorized RMSE, Pearson r, Wasserstein, Moran's I
│   ├── evaluate_advanced.py   # PSD, extreme percentiles, seasonal cycle, Frechet distance
│   └── utils.py               # AMP-safe GP/R1, EMA, checkpointing, plotting
└── tests/
    └── test_pipeline.py       # End-to-end verification tests
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Generate structured synthetic climate dataset (or preprocess real CMIP6 .nc files)
python -m src.create_dummy_data --config configs/config.yaml --num_samples 1200

# 2. Train both Conditional GAN and Conditional WGAN-GP
python -m src.train --config configs/config.yaml --model_type both

# 3. Generate synthetic samples + descriptive CSVs
python -m src.generate --checkpoint outputs/checkpoints/wgan_best.pt --num_samples 1000 --even_months
python -m src.generate --checkpoint outputs/checkpoints/gan_best.pt --num_samples 1000 --even_months

# 4. Launch the interactive UI
python -m streamlit run app.py
```
