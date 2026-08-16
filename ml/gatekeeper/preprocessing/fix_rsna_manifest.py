"""
Fix RSNA Manifest
=================

Исправляет manifest.csv с правильными метками.

Логика: Если хотя бы один DICOM в серии имеет label=1, то вся серия = 1
"""

import pandas as pd
from pathlib import Path
from tqdm import tqdm


def fix_rsna_manifest(
    train_csv: Path,
    map_csv: Path,
    npy_dir: Path,
    output_path: Path
):
    print("=" * 70)
    print("🔧 ИСПРАВЛЕНИЕ RSNA MANIFEST")
    print("=" * 70)
    
    # 1. Читаем train.csv
    print("\n1️⃣ Читаем train.csv...")
    train_df = pd.read_csv(train_csv)
    train_df['image_id'] = train_df['ID'].str.rsplit('_', n=1).str[0]
    
    # Берём максимум по всем 6 строкам для каждого image_id
    image_labels = train_df.groupby('image_id')['Label'].max().reset_index()
    image_labels.columns = ['image_id', 'label']
    
    print(f"   Уникальных image_id: {len(image_labels):,}")
    
    # 2. Читаем маппинг
    print("\n2️⃣ Читаем маппинг...")
    map_df = pd.read_csv(map_csv)
    map_df['image_id'] = map_df['filename'].str.replace('.dcm', '')
    
    # 3. Связываем StudyID с метками (берём максимум)
    print("\n3️⃣ Связываем StudyID с метками...")
    merged = map_df.merge(image_labels, on='image_id', how='left')
    study_labels = merged.groupby('StudyID')['label'].max().reset_index()
    study_labels['label'] = study_labels['label'].fillna(0).astype(int)
    
    study_to_label = dict(zip(study_labels['StudyID'], study_labels['label']))
    
    # 4. Создаём новый manifest
    print("\n4️⃣ Создаём новый manifest...")
    npy_files = list(npy_dir.glob("*.npy"))
    
    rows = []
    for npy_file in tqdm(npy_files, desc="   Обработка"):
        study_id = npy_file.stem
        label = study_to_label.get(study_id, 0)
        rows.append({
            'image': str(npy_file),
            'study_id': study_id,
            'label': label,
            'source': 'rsna'
        })
    
    manifest_df = pd.DataFrame(rows)
    manifest_df.to_csv(output_path, index=False)
    
    print(f"\n📊 НОВЫЙ MANIFEST:")
    print(f"   Всего: {len(manifest_df):,}")
    print(f"   Здоровые (0): {(manifest_df['label'] == 0).sum():,} ({(manifest_df['label'] == 0).sum() / len(manifest_df) * 100:.1f}%)")
    print(f"   Больные (1): {(manifest_df['label'] == 1).sum():,} ({(manifest_df['label'] == 1).sum() / len(manifest_df) * 100:.1f}%)")
    
    print(f"\n✅ Сохранено: {output_path}")
    
    return manifest_df


def main():
    train_csv = Path("/data/rsna/stage_2_train.csv")
    map_csv = Path("/workspace/clearbrain_ct/ml/dataset_review/rsna_study_map.csv")
    npy_dir = Path("/data/rsna_npy")
    output_path = Path("/data/rsna_npy/manifest.csv")
    
    fix_rsna_manifest(train_csv, map_csv, npy_dir, output_path)


if __name__ == "__main__":
    main()
