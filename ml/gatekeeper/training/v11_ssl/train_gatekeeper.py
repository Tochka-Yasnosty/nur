"""Stage 2: Fit GMM one-class models on latent representations from trained encoder.

Usage:
    python ml/gatekeeper/training/v11_ssl/train_gatekeeper.py \
        --pretext_run /data/experiments/v11_ssl/pretext/nnclr-resnet18/default/version_0 \
        --patch_manifest /data/patches_v11/patch_manifest.csv \
        --target_specificity 0.95

GMM models and thresholds saved under {pretext_run}/gatekeeper/{model_name}/.
"""
import argparse
import os

import numpy as np
import torch
from tqdm import tqdm

from ml.gatekeeper.training.v11_ssl.dataset_ssl import BrainDataModule4ch
from ml.gatekeeper.training.v11_ssl.latent_gen.gmm_gatekeeper import (
    MODEL_CONFIGS,
    GaussianMixtureOOD,
    save_gatekeeper_threshold,
)
import yaml

from ml.gatekeeper.training.v11_ssl.models.contrastive import NNCLR_ContextAware
from ml.gatekeeper.training.v11_ssl.models.encoders import build_encoder


def load_best_encoder(pretext_run: str, device: str) -> NNCLR_ContextAware:
    ckpt_dir = os.path.join(pretext_run, "checkpoints")
    candidates = []
    if os.path.isdir(ckpt_dir):
        for f in os.listdir(ckpt_dir):
            if f.endswith(".ckpt"):
                candidates.append(os.path.join(ckpt_dir, f))
    if not candidates:
        raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")

    # Prefer best (epoch=N) over last
    best = sorted(candidates, key=lambda p: ("last" in p, p))
    ckpt_path = best[0]
    print(f"Loading checkpoint: {ckpt_path}")

    # Load hparams to determine encoder type and dims
    hparams_path = os.path.join(pretext_run, "hparams.yaml")
    with open(hparams_path) as f:
        hparams = yaml.safe_load(f)

    # Infer model_type from checkpoint path (version dir name contains model type)
    # Fall back to resnet18 if not determinable
    model_type = "resnet18"
    for part in pretext_run.split(os.sep):
        if "cnn3d" in part:
            model_type = "cnn3d"
            break

    encoder = build_encoder(model_type, in_channels=4, z_dim=hparams.get("z_dim", 512))
    model = NNCLR_ContextAware.load_from_checkpoint(
        ckpt_path, map_location=device, encoder=encoder
    )
    model.eval()
    model.to(device)
    return model


@torch.no_grad()
def extract_latents(model: NNCLR_ContextAware, loader, device: str) -> tuple[np.ndarray, np.ndarray]:
    all_latents, all_labels = [], []
    for batch in tqdm(loader, desc="Extracting latents"):
        # batch['data'] is a tuple (view_a, view_b) in pretext mode
        # In fitting_gmm mode it's a plain tensor
        x = batch["data"]
        if isinstance(x, (list, tuple)):
            x = x[0]
        x = x.float().to(device)
        z = model.encode(x)  # (B, z_dim)
        all_latents.append(z.cpu().numpy())
        all_labels.append(batch["label"].numpy())
    return np.concatenate(all_latents), np.concatenate(all_labels)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pretext_run", required=True, help="Path to pretext training log dir (version_X)")
    p.add_argument("--patch_manifest", required=True)
    p.add_argument("--target_specificity", type=float, default=0.95)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--resave", action="store_true", default=False)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── load encoder ────────────────────────────────────────────────────────
    model = load_best_encoder(args.pretext_run, device)

    # ── data (fitting_gmm mode: healthy only, no augmentation) ──────────────
    dm = BrainDataModule4ch(
        patch_manifest=args.patch_manifest,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        step="fitting_gmm",
    )
    dm.setup()

    # ── extract latents (cache to avoid re-running) ──────────────────────────
    cache_dir = os.path.join(args.pretext_run, "latent_cache")
    train_cache = os.path.join(cache_dir, "train_latents.npz")
    val_cache = os.path.join(cache_dir, "val_latents.npz")

    if not (os.path.exists(train_cache) and os.path.exists(val_cache)) or args.resave:
        os.makedirs(cache_dir, exist_ok=True)
        print("Extracting train latents...")
        z_train, y_train = extract_latents(model, dm.train_dataloader(), device)
        np.savez_compressed(train_cache, latent=z_train, labels=y_train)

        print("Extracting val latents...")
        z_val, y_val = extract_latents(model, dm.val_dataloader(), device)
        np.savez_compressed(val_cache, latent=z_val, labels=y_val)
    else:
        print("Loading cached latents...")
        z_train = np.load(train_cache)["latent"]
        y_train = np.load(train_cache)["labels"]
        z_val = np.load(val_cache)["latent"]
        y_val = np.load(val_cache)["labels"]

    print(f"Train latents: {z_train.shape}, Val latents: {z_val.shape}")
    n_feat = z_train.shape[1]

    # Val healthy only (for threshold computation)
    val_healthy_mask = y_val == 0
    z_val_healthy = z_val[val_healthy_mask] if val_healthy_mask.any() else z_val
    print(f"Val healthy patches: {len(z_val_healthy)}")

    # ── fit GMM models ──────────────────────────────────────────────────────
    gk_dir = os.path.join(args.pretext_run, "gatekeeper")
    for cfg in MODEL_CONFIGS:
        ood = GaussianMixtureOOD(n_components=cfg["n_components"], n_features=n_feat)
        print(f"\nFitting {ood.name} ...")
        ood.fit(z_train)

        save_path = os.path.join(gk_dir, ood.name)
        os.makedirs(save_path, exist_ok=True)
        ood.save_model(save_path)

        threshold = save_gatekeeper_threshold(ood, z_val_healthy, save_path, args.target_specificity)
        print(f"  {ood.name}: threshold={threshold['threshold']:.4f}, "
              f"FRR={threshold['estimated_false_reject_rate_on_validation_healthy']:.3f}")

    print(f"\nAll models saved to: {gk_dir}")


if __name__ == "__main__":
    main()
