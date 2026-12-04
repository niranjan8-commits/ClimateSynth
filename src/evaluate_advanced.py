"""
evaluate_advanced.py

Advanced diagnostics for ClimateSynth:
  1. Radially averaged Power Spectral Density (PSD) comparison
  2. Extreme-value tail statistics (95th, 99th, 99.9th percentiles)
  3. Seasonal cycle fidelity across calendar months
  4. Frechet Distance in the trained Critic/Discriminator penultimate feature space
"""

import argparse
import numpy as np
from scipy import linalg

from src.utils import radial_power_spectrum


def compare_power_spectra(real: np.ndarray, generated: np.ndarray, channel_idx: int, n_samples: int = 50) -> dict:
    n_real = min(n_samples, real.shape[0])
    n_gen = min(n_samples, generated.shape[0])

    real_spectra = [radial_power_spectrum(real[i, channel_idx]) for i in range(n_real)]
    gen_spectra = [radial_power_spectrum(generated[i, channel_idx]) for i in range(n_gen)]

    min_len = min(min(len(s) for s in real_spectra), min(len(s) for s in gen_spectra))
    real_mean = np.mean([s[:min_len] for s in real_spectra], axis=0)
    gen_mean = np.mean([s[:min_len] for s in gen_spectra], axis=0)

    eps = 1e-8
    log_rel_error = np.abs(np.log(gen_mean[1:] + eps) - np.log(real_mean[1:] + eps))
    return {
        "real_spectrum": real_mean,
        "generated_spectrum": gen_mean,
        "mean_log_spectral_error": float(log_rel_error.mean()),
    }


def compare_extremes(real: np.ndarray, generated: np.ndarray, channel_idx: int) -> dict:
    real_flat = real[:, channel_idx].ravel()
    gen_flat = generated[:, channel_idx].ravel()

    results = {}
    for p in (95, 99, 99.9):
        real_val = float(np.percentile(real_flat, p))
        gen_val = float(np.percentile(gen_flat, p))
        rel_error = abs(gen_val - real_val) / (abs(real_val) + 1e-8)
        results[f"p{p}"] = {
            "real": real_val,
            "generated": gen_val,
            "relative_error": float(rel_error),
        }
    return results


def compare_seasonal_cycle(
    real: np.ndarray,
    real_labels: np.ndarray,
    generated: np.ndarray,
    generated_labels: np.ndarray,
    channel_idx: int,
    num_classes: int = 12,
) -> dict:
    results = {}
    for month in range(num_classes):
        real_mask = real_labels == month
        gen_mask = generated_labels == month
        if real_mask.sum() == 0 or gen_mask.sum() == 0:
            continue
        real_mean = float(real[real_mask, channel_idx].mean())
        gen_mean = float(generated[gen_mask, channel_idx].mean())
        results[month] = {
            "real_mean": real_mean,
            "generated_mean": gen_mean,
            "abs_error": abs(real_mean - gen_mean),
        }
    return results


def frechet_distance_from_features(feats_real: np.ndarray, feats_gen: np.ndarray) -> float:
    mu1, mu2 = feats_real.mean(axis=0), feats_gen.mean(axis=0)
    sigma1 = np.cov(feats_real, rowvar=False) + 1e-6 * np.eye(feats_real.shape[1])
    sigma2 = np.cov(feats_gen, rowvar=False) + 1e-6 * np.eye(feats_gen.shape[1])

    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return float(max(0.0, fid))


def extract_critic_features(checkpoint_path, config_path, real, real_labels, generated, generated_labels):
    import torch
    import yaml
    from src.models import build_adversary

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_type = checkpoint.get("model_type", cfg["model"].get("architecture", "wgan"))
    model_cfg = checkpoint.get("model_cfg", cfg["model"])
    data_cfg = checkpoint.get("data_cfg", cfg["data"])

    adversary = build_adversary(model_cfg, data_cfg, model_type=model_type, device=device)
    adversary.load_state_dict(checkpoint["critic_state_dict"])
    adversary.eval()

    def get_features(data, labels, batch_size=256):
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(data), batch_size):
                end = min(start + batch_size, len(data))
                x_t = torch.from_numpy(data[start:end]).float().to(device)
                y_t = torch.from_numpy(labels[start:end]).long().to(device)
                _, features = adversary(x_t, y_t, return_features=True)
                chunks.append(features.mean(dim=[2, 3]).cpu().numpy())
        return np.concatenate(chunks, axis=0)

    return get_features(real, real_labels), get_features(generated, generated_labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated", required=True)
    parser.add_argument("--real", required=True)
    parser.add_argument("--generated_labels", default=None)
    parser.add_argument("--real_labels", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--variables", nargs="+", default=["tas", "pr"])
    args = parser.parse_args()

    generated = np.load(args.generated)
    real = np.load(args.real)
    generated_labels = np.load(args.generated_labels) if args.generated_labels else None
    real_labels = np.load(args.real_labels) if args.real_labels else None

    print(f"Generated shape: {generated.shape}, Real shape: {real.shape}")
    print("\n=== ClimateSynth Advanced Evaluation Report ===\n")

    for idx, var in enumerate(args.variables):
        if idx >= generated.shape[1]:
            continue
        print(f"--- Variable: {var} ---")
        psd_result = compare_power_spectra(real, generated, idx)
        print(f"  Mean log-spectral error: {psd_result['mean_log_spectral_error']:.4f}")

        extremes = compare_extremes(real, generated, idx)
        for p_key, p_val in extremes.items():
            print(f"  {p_key}: real={p_val['real']:.4f}, generated={p_val['generated']:.4f}, "
                  f"rel_err={p_val['relative_error']:.4f}")

        if generated_labels is not None and real_labels is not None:
            seasonal = compare_seasonal_cycle(real, real_labels, generated, generated_labels, idx)
            if seasonal:
                mean_abs_err = np.mean([v["abs_error"] for v in seasonal.values()])
                print(f"  Seasonal cycle mean abs error: {mean_abs_err:.4f}")
        print()

    if args.checkpoint and real_labels is not None and generated_labels is not None:
        feats_real, feats_gen = extract_critic_features(
            args.checkpoint, args.config, real, real_labels, generated, generated_labels
        )
        fid = frechet_distance_from_features(feats_real, feats_gen)
        print(f"Frechet distance (feature space): {fid:.4f}")

    print("\n=== End of Advanced Report ===")


if __name__ == "__main__":
    main()
