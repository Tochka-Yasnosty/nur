"""Unified RSNA + SinoCT → NPY preprocessing pipeline with skull stripping.

RSNA:    SynthStrip BET, standard resampling pipeline (1.5mm isotropic)
SinoCT:  Classical BET, crop+resize pipeline (thin coverage, 30-40 slices)

Output:
    /data/unified_npy/   — NPY files [4, 128, 256, 256] uint8
    unified_manifest.csv            — patient_id, image, label, source, split

Usage:
    python -m ml.gatekeeper.preprocessing.preprocess_unified \\
        --output_dir /data/unified_npy \\
        --workers 4

Time estimate: ~28h on RTX 5090 (31.5k volumes, SynthStrip ~4.5s + classical ~0.5s)
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

# ─── Paths ────────────────────────────────────────────────────────────────────
RSNA_DICOM_DIR   = Path("/data/rsna/stage_2_train")
RSNA_MAP_CSV     = Path("/workspace/clearbrain_ct/ml/gatekeeper/dataset_review/rsna_study_map.csv")
RSNA_LABELS_CSV  = Path("/data/rsna/stage_2_train.csv")

SINOCT_DIR       = Path("/data/sinoct")
SINOCT_LABELS    = Path("/data/sinoct/labels.csv")

MIN_RSNA_SLICES  = 30   # skip RSNA studies with too few slices for SynthStrip
MIN_SINOCT_SLICES = 10  # skip empty/corrupted SinoCT series


# ─── RSNA helpers ─────────────────────────────────────────────────────────────

def build_rsna_tasks(output_dir: Path, rsna_labels: pd.DataFrame,
                     rsna_map: pd.DataFrame, limit: int | None) -> list[dict]:
    """Build list of RSNA processing tasks."""
    # labels CSV: ID = "ID_12cadc6af_epidural" → slice_id = "ID_12cadc6af"
    # rsna_map: filename = "ID_12cadc6af.dcm", StudyID = "ID_30ea2b02d4"
    # Join: slice_id → StudyID to get study-level labels
    rsna_labels = rsna_labels.copy()
    rsna_labels["slice_id"] = rsna_labels["ID"].str.extract(r"^(ID_[a-f0-9]+)")
    rsna_map = rsna_map.copy()
    rsna_map["slice_id"] = rsna_map["filename"].str.replace(".dcm", "", regex=False)

    # Merge labels with map to get StudyID per slice
    merged = rsna_labels.merge(rsna_map[["slice_id", "StudyID"]], on="slice_id", how="inner")
    # Study-level: any hemorrhage across all subtypes
    study_labels = merged.groupby("StudyID")["Label"].max().reset_index()
    study_labels.columns = ["study_id", "label"]

    # Group slices by study
    grouped = rsna_map.groupby("StudyID")["filename"].apply(list).to_dict()

    tasks = []
    for row in study_labels.itertuples(index=False):
        study_id = row.study_id
        label = int(row.label)
        files = grouped.get(study_id, [])
        if len(files) < MIN_RSNA_SLICES:
            continue
        full_paths = [str(RSNA_DICOM_DIR / f) for f in files]
        existing = [p for p in full_paths if os.path.exists(p)]
        if len(existing) < MIN_RSNA_SLICES:
            continue
        out_path = output_dir / "rsna" / f"{study_id}.npy"
        tasks.append({
            "dataset": "rsna",
            "study_id": study_id,
            "patient_id": study_id,   # 1 study = 1 patient in RSNA
            "dicom_files": existing,  # flat list of slice paths
            "output_path": str(out_path),
            "label": label,
            "source": "rsna",
        })

    if limit:
        tasks = tasks[:limit]
    return tasks


def build_sinoct_tasks(output_dir: Path, limit: int | None) -> list[dict]:
    """Build list of SinoCT processing tasks."""
    labels_df = pd.read_csv(SINOCT_LABELS)

    # Parse "0,1" → 1 (pathological), "1,0" → 0 (normal)
    def parse_label(val: str) -> int:
        v = str(val).strip()
        if v == "0,1":
            return 1
        if v == "1,0":
            return 0
        try:
            return int(float(v))
        except Exception:
            return 0

    labels_df["label_int"] = labels_df["label"].apply(parse_label)

    tasks = []
    for row in labels_df.itertuples(index=False):
        series_id = str(row.patient_id)
        label = int(row.label_int)
        # Find which batch contains this series
        dicom_dir = None
        for batch_dir in sorted(SINOCT_DIR.glob("batch_*")):
            candidate = batch_dir / series_id / "reconstructed_image"
            if candidate.exists() and len(list(candidate.iterdir())) >= MIN_SINOCT_SLICES:
                dicom_dir = candidate
                break
        if dicom_dir is None:
            continue
        out_path = output_dir / "sinoct" / f"{series_id}.npy"
        tasks.append({
            "dataset": "sinoct",
            "study_id": series_id,
            "patient_id": series_id,
            "dicom_dir": str(dicom_dir),
            "output_path": str(out_path),
            "label": label,
            "source": "sinoct",
        })

    if limit:
        tasks = tasks[:limit]
    return tasks


# ─── Worker functions (run in subprocess) ─────────────────────────────────────

def _process_rsna(task: dict) -> dict:
    """Process one RSNA study: flat DICOM slices → NPY with classical BET."""
    import SimpleITK as sitk
    # Local import to avoid pickling issues with the pipeline
    sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
    from ml.gatekeeper.preprocessing.dicom_to_npy import DicomToNpyPipeline

    out_path = task["output_path"]
    if os.path.exists(out_path):
        return {**task, "success": True, "skipped": True}

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Sort slices by Z position
    files = sorted(task["dicom_files"])

    try:
        import tempfile
        pipeline = DicomToNpyPipeline(skull_strip="classical", verbose=False)

        # Use a temp dir with symlinks so read_dicom_series() applies
        # Rescale Slope/Intercept correctly via GDCM series reader.
        with tempfile.TemporaryDirectory() as tmpdir:
            for path in task["dicom_files"]:
                dst = os.path.join(tmpdir, os.path.basename(path))
                if not os.path.exists(dst):
                    os.symlink(path, dst)
            image = pipeline.read_dicom_series(tmpdir)

        # Validate Z coverage
        sp = image.GetSpacing()
        sz = image.GetSize()
        z_mm = sz[2] * sp[2]
        if z_mm < 80:
            return {**task, "success": False, "error": f"Z coverage too small: {z_mm:.0f}mm"}

        result = _run_pipeline_on_image(pipeline, image, out_path)
        return {**task, **result}

    except Exception as e:
        return {**task, "success": False, "error": str(e)}


def _run_pipeline_on_image(pipeline, image, out_path: str) -> dict:
    """Run the resampling + BET + windowing part of DicomToNpyPipeline on a pre-loaded image."""
    import SimpleITK as sitk

    # Manual pipeline execution (image already loaded)
    try:
        pipeline.stats = {
            'original_spacing': image.GetSpacing(),
            'original_size': image.GetSize(),
            'z_coverage_mm': image.GetSize()[2] * image.GetSpacing()[2],
            'resampled_size': None,
            'final_size': None,
        }

        image_resampled = pipeline.resample_isotropic(image)
        image_stripped = pipeline._apply_skull_strip(image_resampled)
        image_normalized = pipeline.normalize_spatial_geometry(image_stripped)
        array = pipeline.multi_window(image_normalized)
        pipeline.save_npy(array, out_path)
        return {"success": True, "skipped": False}
    except Exception as e:
        return {"success": False, "error": str(e)}


def _process_sinoct(task: dict) -> dict:
    """Process one SinoCT series: DICOM dir → NPY with classical BET."""
    sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
    from ml.gatekeeper.preprocessing.dicom_to_npy import DicomToNpyPipeline

    out_path = task["output_path"]
    if os.path.exists(out_path):
        return {**task, "success": True, "skipped": True}

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # SinoCT has thin Z coverage (30-40mm) → crop+resize pipeline
    # Classical BET: removes air + bone, keeps brain + any pathological tissue
    pipeline = DicomToNpyPipeline(
        skull_strip="classical",
        use_crop_pipeline=True,
        verbose=False,
    )
    result = pipeline.process(task["dicom_dir"], out_path)
    return {**task, "success": result["success"], "error": result.get("error")}


def _worker(task: dict) -> dict:
    try:
        if task["dataset"] == "rsna":
            return _process_rsna(task)
        else:
            return _process_sinoct(task)
    except Exception as e:
        return {**task, "success": False, "error": f"Worker exception: {e}"}


# ─── Manifest creation ─────────────────────────────────────────────────────────

def build_manifest(records: list[dict], output_dir: Path) -> pd.DataFrame:
    """Create unified manifest with patient-level GroupShuffleSplit."""
    rows = []
    for r in records:
        if r.get("success") and not r.get("skipped") or (
            r.get("success") and r.get("skipped") and os.path.exists(r["output_path"])
        ):
            if os.path.exists(r["output_path"]):
                rows.append({
                    "patient_id": r["patient_id"],
                    "study_id": r["study_id"],
                    "image": r["output_path"],
                    "label": r["label"],
                    "source": r["source"],
                })

    if not rows:
        print("No successful records to build manifest.")
        return pd.DataFrame()

    df = pd.DataFrame(rows).drop_duplicates(subset=["image"])

    # Patient-level split: 80/15/5 train/val/test
    df["split"] = "train"
    n_patients = df["patient_id"].nunique()
    if n_patients >= 20:
        gss_test = GroupShuffleSplit(n_splits=1, test_size=0.05, random_state=42)
        trainval_idx, test_idx = next(gss_test.split(df, groups=df["patient_id"]))
        df_trainval = df.iloc[trainval_idx]
        gss_val = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.95, random_state=42)
        train_idx, val_idx = next(gss_val.split(df_trainval, groups=df_trainval["patient_id"]))
        df.iloc[trainval_idx[val_idx], df.columns.get_loc("split")] = "val"
        df.iloc[test_idx, df.columns.get_loc("split")] = "test"
    else:
        print(f"  WARNING: only {n_patients} patients, skipping split (all → train)")

    manifest_path = output_dir / "unified_manifest.csv"
    df.to_csv(manifest_path, index=False)

    print(f"\nManifest saved: {manifest_path}")
    print(f"Total: {len(df)} volumes")
    print(df.groupby(["source", "label", "split"]).size().to_string())
    return df


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Unified RSNA + SinoCT → NPY with skull stripping")
    p.add_argument("--output_dir", default="/data/unified_npy")
    p.add_argument("--workers", type=int, default=4,
                   help="Parallel workers. SynthStrip uses GPU so keep low (2-4).")
    p.add_argument("--limit_rsna", type=int, default=None, help="Limit RSNA volumes (testing)")
    p.add_argument("--limit_sinoct", type=int, default=None, help="Limit SinoCT volumes (testing)")
    p.add_argument("--skip_rsna", action="store_true", default=False)
    p.add_argument("--skip_sinoct", action="store_true", default=False)
    p.add_argument("--manifest_only", action="store_true", default=False,
                   help="Skip processing, just rebuild manifest from existing NPY files")
    args = p.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "rsna").mkdir(exist_ok=True)
    (output_dir / "sinoct").mkdir(exist_ok=True)

    all_tasks = []
    all_results = []

    if not args.skip_rsna:
        print("Building RSNA task list...")
        rsna_map = pd.read_csv(RSNA_MAP_CSV)
        rsna_labels = pd.read_csv(RSNA_LABELS_CSV)
        rsna_tasks = build_rsna_tasks(output_dir, rsna_labels, rsna_map, args.limit_rsna)
        print(f"  RSNA tasks: {len(rsna_tasks)}")
        all_tasks.extend(rsna_tasks)

    if not args.skip_sinoct:
        print("Building SinoCT task list...")
        sinoct_tasks = build_sinoct_tasks(output_dir, args.limit_sinoct)
        print(f"  SinoCT tasks: {len(sinoct_tasks)}")
        all_tasks.extend(sinoct_tasks)

    if args.manifest_only:
        # Reconstruct results from existing files
        for t in all_tasks:
            exists = os.path.exists(t["output_path"])
            all_results.append({**t, "success": exists, "skipped": exists})
    else:
        print(f"\nProcessing {len(all_tasks)} volumes with {args.workers} workers...")
        # NOTE: SynthStrip uses GPU internally via subprocess, so workers can be parallel
        # but each subprocess also uses GPU → keep workers=2-4 to avoid OOM
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_worker, t): t for t in all_tasks}
            ok = skip = fail = 0
            with tqdm(total=len(futures), desc="Processing") as pbar:
                for future in as_completed(futures):
                    result = future.result()
                    all_results.append(result)
                    if result.get("success"):
                        if result.get("skipped"):
                            skip += 1
                        else:
                            ok += 1
                    else:
                        fail += 1
                    pbar.update(1)
                    pbar.set_postfix(ok=ok, skip=skip, fail=fail)

        print(f"\nDone: {ok} processed, {skip} skipped (existing), {fail} failed")

        # Log failures
        failures = [r for r in all_results if not r.get("success")]
        if failures:
            fail_path = output_dir / "failed.csv"
            pd.DataFrame([{"study_id": r["study_id"], "error": r.get("error", "?")}
                          for r in failures]).to_csv(fail_path, index=False)
            print(f"Failures logged: {fail_path}")

    build_manifest(all_results, output_dir)


if __name__ == "__main__":
    main()
