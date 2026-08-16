"""
Benchmark CTPipeline on 1000 SinoCT studies.

Measures:
  - Per-study and per-stage wall-clock time
  - GPU VRAM peak per study (torch.cuda)
  - GPU utilization via nvidia-smi (sampled every 2s in background thread)
  - Exit-stage distribution
  - Gatekeeper accuracy vs ground-truth labels
  - Quality flags distribution
  - Throughput (studies/hour)

Usage:
    DISABLE_ADDMM_CUDA_LT=1 uv run python -m ml.pipeline.benchmark_sinoct \
        --data-root /data/sinoct \
        --n 1000 \
        --seed 42 \
        --output ml/pipeline/benchmark_results/
"""

import argparse
import json
import logging
import os
import random
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# Ensure stdout is unbuffered when piped
os.environ.setdefault("PYTHONUNBUFFERED", "1")


def print_flush(*args, **kwargs):
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger("benchmark")

BATCH_DIRS = [f"batch_{i}" for i in range(1, 10)]
SUBTYPES = ["epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]


# ─── GPU utilization sampler ─────────────────────────────────────────────────

class GpuUtilSampler(threading.Thread):
    """Background thread sampling GPU util% via nvidia-smi every 2s."""

    def __init__(self, gpu_idx: int = 0):
        super().__init__(daemon=True)
        self.gpu_idx = gpu_idx
        self.samples: List[float] = []
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            try:
                r = subprocess.run(
                    [
                        "nvidia-smi",
                        f"--id={self.gpu_idx}",
                        "--query-gpu=utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
                util = float(r.stdout.strip())
                self.samples.append(util)
            except Exception:
                pass
            self._stop.wait(timeout=2.0)

    def stop(self):
        self._stop.set()

    def stats(self) -> Dict[str, float]:
        if not self.samples:
            return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
        s = np.array(self.samples)
        return {
            "mean": float(s.mean()),
            "p50": float(np.percentile(s, 50)),
            "p95": float(np.percentile(s, 95)),
            "max": float(s.max()),
        }


# ─── Data loading ─────────────────────────────────────────────────────────────

def build_series_index(data_root: Path) -> Dict[str, Path]:
    """Map series_id → path to reconstructed_image DICOM dir."""
    index: Dict[str, Path] = {}
    for batch in BATCH_DIRS:
        batch_dir = data_root / batch
        if not batch_dir.exists():
            continue
        for series_dir in batch_dir.iterdir():
            dicom_dir = series_dir / "reconstructed_image"
            if dicom_dir.exists():
                index[series_dir.name] = dicom_dir
    return index


def load_labels(data_root: Path) -> Dict[str, int]:
    """Returns series_id → 0 (NORMAL) or 1 (PATHOLOGY). Format: '0,1' or '1,0'."""
    labels: Dict[str, int] = {}
    with open(data_root / "labels.csv") as f:
        next(f)  # header
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 3:
                continue
            # patient_id,v0,v1  (quoted: series_0,"0,1")
            series_id = parts[0].strip('"')
            v0 = parts[1].strip('"')
            # v0=0 → PATHOLOGY (second=1), v0=1 → NORMAL (second=0)
            labels[series_id] = 0 if v0 == "1" else 1
    return labels


# ─── Per-study result record ──────────────────────────────────────────────────

@dataclass
class StudyRecord:
    series_id: str
    gt_label: int  # 0=NORMAL, 1=PATHOLOGY
    exit_stage: Optional[str]
    gatekeeper_prob: float
    is_pathology: bool
    hemorrhage_subtypes: Optional[Dict[str, float]]
    quality_score: float
    quality_flags: List[str]
    total_elapsed_s: float
    error: Optional[str] = None
    vram_before_mb: float = 0.0
    vram_peak_mb: float = 0.0


# ─── Main benchmark ──────────────────────────────────────────────────────────

def run_benchmark(
    data_root: Path,
    n: int,
    seed: int,
    output_dir: Path,
    device: str = "cuda:0",
):
    import torch
    from ml.pipeline import CTPipeline, default_config

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Building series index...")
    index = build_series_index(data_root)
    labels = load_labels(data_root)
    print(f"  Found {len(index)} series, {len(labels)} labels")

    # Only keep series with known labels
    known = [sid for sid in index if sid in labels]
    print(f"  Series with labels: {len(known)}")

    rng = random.Random(seed)
    sample = rng.sample(known, min(n, len(known)))
    print(f"  Sampling {len(sample)} studies (seed={seed})")

    # Load pipeline
    print("Loading pipeline (warmup)...")
    config = default_config()
    config.device = device
    config.keep_npy = False
    pipeline = CTPipeline(config)
    pipeline.warmup()
    print("  Pipeline ready.")

    # GPU utilization sampler
    gpu_idx = int(device.split(":")[-1]) if ":" in device else 0
    util_sampler = GpuUtilSampler(gpu_idx=gpu_idx)
    util_sampler.start()

    records: List[StudyRecord] = []
    t_bench_start = time.monotonic()

    for i, series_id in enumerate(sample):
        dicom_dir = index[series_id]
        gt = labels[series_id]

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            vram_before = torch.cuda.memory_allocated() / 1024**2
        else:
            vram_before = 0.0

        try:
            result = pipeline.run(str(dicom_dir), study_id=series_id)

            if torch.cuda.is_available():
                vram_peak = torch.cuda.max_memory_allocated() / 1024**2
            else:
                vram_peak = 0.0

            rec = StudyRecord(
                series_id=series_id,
                gt_label=gt,
                exit_stage=result.exit_stage,
                gatekeeper_prob=result.gatekeeper_prob,
                is_pathology=result.is_pathology,
                hemorrhage_subtypes=result.hemorrhage_subtypes,
                quality_score=result.quality_score,
                quality_flags=result.quality_flags,
                total_elapsed_s=result.total_elapsed_s,
                vram_before_mb=vram_before,
                vram_peak_mb=vram_peak,
            )
        except Exception as exc:
            logger.warning(f"[{series_id}] exception: {exc}")
            rec = StudyRecord(
                series_id=series_id,
                gt_label=gt,
                exit_stage="exception",
                gatekeeper_prob=0.0,
                is_pathology=False,
                hemorrhage_subtypes=None,
                quality_score=0.0,
                quality_flags=[],
                total_elapsed_s=0.0,
                error=str(exc),
                vram_before_mb=0.0,
                vram_peak_mb=0.0,
            )

        records.append(rec)

        if (i + 1) % 50 == 0 or (i + 1) == len(sample):
            elapsed = time.monotonic() - t_bench_start
            rate = (i + 1) / elapsed * 3600
            print(f"  [{i+1}/{len(sample)}] {elapsed:.0f}s elapsed | {rate:.0f} studies/h", flush=True)

    util_sampler.stop()
    total_bench_s = time.monotonic() - t_bench_start

    _print_and_save_report(records, util_sampler, total_bench_s, output_dir, config)


def _print_and_save_report(
    records: List[StudyRecord],
    util_sampler: GpuUtilSampler,
    total_bench_s: float,
    output_dir: Path,
    config,
):
    n = len(records)
    ok = [r for r in records if r.error is None]
    errors = [r for r in records if r.error is not None]

    # ── Throughput ────────────────────────────────────────────────────────────
    times = [r.total_elapsed_s for r in ok if r.total_elapsed_s > 0]
    throughput_per_h = n / total_bench_s * 3600

    # ── Exit stage distribution ───────────────────────────────────────────────
    from collections import Counter
    exit_counts = Counter(r.exit_stage for r in records)

    # ── Studies that reached gatekeeper ──────────────────────────────────────
    reached_gk = [r for r in ok if r.exit_stage in ("gatekeeper", None) or r.exit_stage == "hemorrhage"]
    # actually exit_stage=None means completed fully (is_pathology=True + hemorrhage done)
    reached_gk = [r for r in ok if r.exit_stage is not None or r.is_pathology]
    # Simpler: gatekeeper ran if gatekeeper_prob > 0 or exit_stage in (gatekeeper, None)
    gk_ran = [r for r in ok if r.gatekeeper_prob > 0 or r.exit_stage is None]

    # ── Gatekeeper accuracy ───────────────────────────────────────────────────
    # Only evaluate on studies that completed preprocessing + quality
    gk_eval = [r for r in ok if r.exit_stage not in ("preprocessing", "quality", "exception") and r.error is None]
    if gk_eval:
        gt = np.array([r.gt_label for r in gk_eval])
        pred_prob = np.array([r.gatekeeper_prob for r in gk_eval])
        pred_class = np.array([1 if r.is_pathology else 0 for r in gk_eval])

        from sklearn.metrics import (
            roc_auc_score, average_precision_score,
            confusion_matrix, classification_report,
        )
        try:
            auc_roc = roc_auc_score(gt, pred_prob)
        except Exception:
            auc_roc = float("nan")
        try:
            auc_pr = average_precision_score(gt, pred_prob)
        except Exception:
            auc_pr = float("nan")

        tn, fp, fn, tp = confusion_matrix(gt, pred_class, labels=[0, 1]).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        accuracy = (tp + tn) / len(gt)
    else:
        auc_roc = auc_pr = sensitivity = specificity = ppv = accuracy = float("nan")
        tn = fp = fn = tp = 0

    # ── VRAM ─────────────────────────────────────────────────────────────────
    vram_peaks = [r.vram_peak_mb for r in ok if r.vram_peak_mb > 0]

    # ── Quality flags ─────────────────────────────────────────────────────────
    all_flags: List[str] = []
    for r in ok:
        all_flags.extend(r.quality_flags)
    flag_counts = Counter(f.split("=")[0] for f in all_flags)

    # ── Print report ──────────────────────────────────────────────────────────
    line = "=" * 64
    print(f"\n{line}")
    print("  PIPELINE BENCHMARK — SinoCT")
    print(line)
    print(f"  Studies sampled:         {n}")
    print(f"  Errors/exceptions:       {len(errors)}")
    print(f"  Total wall time:         {total_bench_s:.1f}s  ({total_bench_s/60:.1f} min)")
    print(f"  Throughput:              {throughput_per_h:.0f} studies/hour")
    print()
    print("  Per-study timing (successful):")
    if times:
        print(f"    mean  {np.mean(times):.2f}s")
        print(f"    p50   {np.percentile(times, 50):.2f}s")
        print(f"    p95   {np.percentile(times, 95):.2f}s")
        print(f"    max   {np.max(times):.2f}s")
    print()
    print("  Exit stage distribution:")
    for stage, cnt in sorted(exit_counts.items(), key=lambda x: -x[1]):
        pct = cnt / n * 100
        print(f"    {str(stage):<20} {cnt:>5}  ({pct:.1f}%)")
    print()
    print("  Gatekeeper metrics (on studies reaching GK stage):")
    print(f"    Evaluated:             {len(gk_eval)}")
    print(f"    AUC-ROC:               {auc_roc:.4f}")
    print(f"    AUC-PR:                {auc_pr:.4f}")
    print(f"    Accuracy:              {accuracy:.4f}")
    print(f"    Sensitivity (TPR):     {sensitivity:.4f}")
    print(f"    Specificity (TNR):     {specificity:.4f}")
    print(f"    PPV:                   {ppv:.4f}")
    print(f"    TP={tp}  FP={fp}  TN={tn}  FN={fn}")
    print()
    print("  GPU VRAM peak (per study):")
    if vram_peaks:
        print(f"    mean  {np.mean(vram_peaks):.0f} MB")
        print(f"    p95   {np.percentile(vram_peaks, 95):.0f} MB")
        print(f"    max   {np.max(vram_peaks):.0f} MB")
    print()
    gpu_stats = util_sampler.stats()
    print("  GPU Utilization (%):")
    print(f"    mean  {gpu_stats['mean']:.1f}%")
    print(f"    p50   {gpu_stats['p50']:.1f}%")
    print(f"    p95   {gpu_stats['p95']:.1f}%")
    print(f"    max   {gpu_stats['max']:.1f}%")
    print()
    print("  Quality flags (across all studies):")
    for flag, cnt in sorted(flag_counts.items(), key=lambda x: -x[1]):
        print(f"    {flag:<35} {cnt}")
    print(line)

    # ── Save JSON ─────────────────────────────────────────────────────────────
    report = {
        "n_studies": n,
        "n_errors": len(errors),
        "total_bench_s": total_bench_s,
        "throughput_per_h": throughput_per_h,
        "timing": {
            "mean_s": float(np.mean(times)) if times else 0,
            "p50_s": float(np.percentile(times, 50)) if times else 0,
            "p95_s": float(np.percentile(times, 95)) if times else 0,
            "max_s": float(np.max(times)) if times else 0,
        },
        "exit_stages": dict(exit_counts),
        "gatekeeper": {
            "n_evaluated": len(gk_eval),
            "auc_roc": auc_roc,
            "auc_pr": auc_pr,
            "accuracy": accuracy,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "ppv": ppv,
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        },
        "vram_peak_mb": {
            "mean": float(np.mean(vram_peaks)) if vram_peaks else 0,
            "p95": float(np.percentile(vram_peaks, 95)) if vram_peaks else 0,
            "max": float(np.max(vram_peaks)) if vram_peaks else 0,
        },
        "gpu_util_pct": gpu_stats,
        "quality_flags": dict(flag_counts),
    }

    report_path = output_dir / "benchmark_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report saved → {report_path}")

    # Save per-study records
    records_path = output_dir / "benchmark_records.jsonl"
    with open(records_path, "w") as f:
        for r in records:
            d = asdict(r)
            f.write(json.dumps(d) + "\n")
    print(f"  Records saved → {records_path}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark CTPipeline on SinoCT")
    parser.add_argument("--data-root", type=Path, default=Path("/data/sinoct"))
    parser.add_argument("--n", type=int, default=1000, help="Number of studies to sample")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("ml/pipeline/benchmark_results"))
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    run_benchmark(
        data_root=args.data_root,
        n=args.n,
        seed=args.seed,
        output_dir=args.output,
        device=args.device,
    )


if __name__ == "__main__":
    main()
