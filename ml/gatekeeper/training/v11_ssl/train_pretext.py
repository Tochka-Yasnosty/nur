"""Stage 1: Train self-supervised NNCLR encoder on 4-channel healthy CT patches.

Usage:
    python ml/gatekeeper/training/v11_ssl/train_pretext.py \
        --patch_manifest /data/patches_v11/patch_manifest.csv \
        --experiment nnclr \
        --model_type resnet18 \
        --batch_size 8 \
        --max_epochs 100 \
        --log_dir artifacts/experiments/v11_ssl

Checkpoints saved to: {log_dir}/pretext/{experiment}-{model_type}/{name}/version_*/
"""
import argparse
import os

import lightning.pytorch as pl
import torch

from ml.gatekeeper.training.v11_ssl.dataset_ssl import BrainDataModule4ch
from ml.gatekeeper.training.v11_ssl.models.contrastive import NNCLR_ContextAware
from ml.gatekeeper.training.v11_ssl.models.encoders import build_encoder


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--patch_manifest", required=True)
    p.add_argument("--experiment", choices=["nnclr"], default="nnclr")
    p.add_argument("--model_type", choices=["resnet18", "cnn3d"], default="resnet18")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_epochs", type=int, default=100)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-6)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--z_dim", type=int, default=512)
    p.add_argument("--queue_size", type=int, default=64)
    p.add_argument("--context_aware", action="store_true", default=True)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--log_dir", type=str, default="artifacts/experiments/v11_ssl")
    p.add_argument("--name", type=str, default="default")
    p.add_argument("--fast_dev_run", action="store_true", default=False)
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    p.add_argument("--precision", type=str, default="bf16-mixed")
    p.add_argument("--limit_train_batches", type=int, default=None,
                   help="Max batches per epoch (use to cap epoch length, e.g. 500)")
    p.add_argument("--limit_val_batches", type=int, default=None,
                   help="Max val batches per epoch (e.g. 50 for fast validation)")
    return p.parse_args()


def main(args):
    # ── data ────────────────────────────────────────────────────────────────
    dm = BrainDataModule4ch(
        patch_manifest=args.patch_manifest,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        step="pretext",
    )
    dm.setup()
    num_train = dm.get_num_train_samples()
    # If batches are capped, use actual batches × batch_size as effective num_samples
    if args.limit_train_batches:
        effective_samples = args.limit_train_batches * args.batch_size
    else:
        effective_samples = num_train
    print(f"Train patches: {num_train}, batch size: {args.batch_size}, effective samples/epoch: {effective_samples}")

    # ── model ────────────────────────────────────────────────────────────────
    encoder = build_encoder(args.model_type, in_channels=4, z_dim=args.z_dim)
    model = NNCLR_ContextAware(
        encoder=encoder,
        z_dim=encoder.z_dim,
        proj_dim=args.z_dim,
        temperature=args.temperature,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        num_samples=effective_samples,
        queue_size=args.queue_size,
        context_aware=args.context_aware,
    )

    # ── trainer ─────────────────────────────────────────────────────────────
    exp_name = f"{args.experiment}-{args.model_type}"
    logdir = os.path.join(args.log_dir, "pretext", exp_name)
    logger = pl.loggers.TensorBoardLogger(logdir, name=args.name)
    ckpt_callback = pl.callbacks.ModelCheckpoint(monitor="val/loss", mode="min", save_last=True)
    lr_monitor = pl.callbacks.LearningRateMonitor(logging_interval="epoch")

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="auto",
        devices="auto",
        precision=args.precision,
        logger=logger,
        callbacks=[ckpt_callback, lr_monitor],
        fast_dev_run=args.fast_dev_run,
        enable_model_summary=True,
        gradient_clip_val=1.0,
        limit_train_batches=args.limit_train_batches or 1.0,
        limit_val_batches=args.limit_val_batches or 1.0,
    )

    trainer.fit(
        model=model,
        train_dataloaders=dm.train_dataloader(),
        val_dataloaders=dm.val_dataloader(),
        ckpt_path=args.resume,
    )

    print(f"\nBest checkpoint: {ckpt_callback.best_model_path}")
    print(f"Log dir: {logger.log_dir}")
    return logger.log_dir


if __name__ == "__main__":
    args = get_args()
    main(args)
