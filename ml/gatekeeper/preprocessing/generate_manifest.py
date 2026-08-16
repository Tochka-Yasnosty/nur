"""
Generate Manifest for Preprocessed Data
=========================================

Создаёт manifest.csv с метками для .npy файлов.

RSNA Labels:
- ID_{study_id}_{hemorrhage_type}, Label
- Типы: epidural, intraparenchymal, intraventricular, subarachnoid, subdural, any
- Берём метку "any" как общую метку кровоизлияния

SinoCT Labels:
- patient_id, label
- label: "0,1" = патология (1), "1,0" = норма (0)

Usage:
    python -m ml.preprocessing.generate_manifest
"""

import pandas as pd
from pathlib import Path
from tqdm import tqdm


def generate_rsna_manifest(
    npy_dir: Path,
    labels_csv: Path,
    output_path: Path,
    map_csv: Path = None
) -> pd.DataFrame:
    """Генерирует manifest для RSNA
    
    Цепочка связей:
    1. .npy файл назван по StudyID (например, ID_00047d6503.npy)
    2. В маппинге находим filename для этого StudyID (например, ID_087208a31.dcm)
    3. В train.csv находим метку для filename (например, ID_087208a31_any,0)
    """
    
    print(f"\n{'=' * 70}")
    print("📝 RSNA MANIFEST")
    print(f"{'=' * 70}")
    
    # Читаем метки
    labels_df = pd.read_csv(labels_csv)
    print(f"Меток загружено: {len(labels_df)}")
    
    # Фильтруем только "any" метки и создаём маппинг filename → label
    any_labels = labels_df[labels_df['ID'].str.endswith('_any')].copy()
    any_labels['filename'] = any_labels['ID'].str.replace('_any$', '', regex=True)
    any_labels = any_labels[['filename', 'Label']].rename(columns={'Label': 'label'})
    
    print(f"Уникальных файлов с метками: {len(any_labels)}")
    
    # Читаем маппинг StudyID → filename
    if map_csv and map_csv.exists():
        map_df = pd.read_csv(map_csv)
        print(f"Маппинг загружен: {len(map_df)} записей")
        
        # Создаём StudyID → filename маппинг (берём первый filename для каждого StudyID)
        study_to_file = map_df.groupby('StudyID')['filename'].first().to_dict()
        print(f"Уникальных StudyID в маппинге: {len(study_to_file)}")
    else:
        print("⚠️ Маппинг не найден, метки не будут сопоставлены!")
        study_to_file = {}
    
    # Собираем .npy файлы
    npy_files = list(npy_dir.glob("*.npy"))
    print(f".npy файлов: {len(npy_files)}")
    
    # Создаём manifest
    rows = []
    matched = 0
    hemorrhage_count = 0
    
    for npy_file in tqdm(npy_files, desc="Processing RSNA"):
        study_id = npy_file.stem  # ID_xxx (это StudyID)
        
        # Находим filename для этого StudyID
        filename = study_to_file.get(study_id)
        
        if filename:
            # Убираем расширение .dcm
            file_id = filename.replace('.dcm', '')
            
            # Ищем метку
            label_row = any_labels[any_labels['filename'] == file_id]
            
            if not label_row.empty:
                label = int(label_row.iloc[0]['label'])
                matched += 1
                if label == 1:
                    hemorrhage_count += 1
            else:
                label = 0
        else:
            label = 0
        
        rows.append({
            'image': str(npy_file),
            'study_id': study_id,
            'label': label,
            'source': 'rsna'
        })
    
    print(f"Совпадений с метками: {matched}/{len(npy_files)}")
    
    manifest_df = pd.DataFrame(rows)
    manifest_df.to_csv(output_path, index=False)
    print(f"Сохранено: {output_path}")
    
    # Статистика
    print(f"\n📊 Статистика RSNA:")
    print(f"   Всего: {len(manifest_df)}")
    print(f"   Кровоизлияния (1): {(manifest_df['label'] == 1).sum()}")
    print(f"   Норма (0): {(manifest_df['label'] == 0).sum()}")
    
    return manifest_df


def generate_sinoct_manifest(
    npy_dir: Path,
    labels_csv: Path,
    output_path: Path
) -> pd.DataFrame:
    """Генерирует manifest для SinoCT"""
    
    print(f"\n{'=' * 70}")
    print("📝 SinoCT MANIFEST")
    print(f"{'=' * 70}")
    
    # Читаем метки
    labels_df = pd.read_csv(labels_csv)
    print(f"Меток загружено: {len(labels_df)}")
    
    # Парсим метки: "0,1" = 1 (патология), "1,0" = 0 (норма)
    def parse_label(val):
        if isinstance(val, str):
            val = val.strip().strip('"')
            if val == "0,1":
                return 1
            elif val == "1,0":
                return 0
        return int(float(val)) if val else 0
    
    labels_df['label'] = labels_df['label'].apply(parse_label)
    labels_df = labels_df.rename(columns={'patient_id': 'series_id'})
    
    print(f"Уникальных серий с метками: {len(labels_df)}")
    
    # Собираем .npy файлы
    npy_files = list(npy_dir.glob("*.npy"))
    print(f".npy файлов: {len(npy_files)}")
    
    # Создаём manifest
    rows = []
    matched = 0
    
    for npy_file in tqdm(npy_files, desc="Processing SinoCT"):
        series_id = npy_file.stem  # series_xxx
        
        # Ищем метку
        label_row = labels_df[labels_df['series_id'] == series_id]
        
        if not label_row.empty:
            label = int(label_row.iloc[0]['label'])
            matched += 1
        else:
            label = 0
        
        rows.append({
            'image': str(npy_file),
            'series_id': series_id,
            'label': label,
            'source': 'sinoct'
        })
    
    print(f"Совпадений с метками: {matched}/{len(npy_files)}")
    
    manifest_df = pd.DataFrame(rows)
    manifest_df.to_csv(output_path, index=False)
    print(f"Сохранено: {output_path}")
    
    # Статистика
    print(f"\n📊 Статистика SinoCT:")
    print(f"   Всего: {len(manifest_df)}")
    print(f"   Патология (1): {(manifest_df['label'] == 1).sum()}")
    print(f"   Норма (0): {(manifest_df['label'] == 0).sum()}")
    
    return manifest_df


def merge_manifests(
    rsna_manifest: pd.DataFrame,
    sinoct_manifest: pd.DataFrame,
    output_path: Path
) -> pd.DataFrame:
    """Объединяет manifest'ы"""
    
    print(f"\n{'=' * 70}")
    print("📝 MERGED MANIFEST")
    print(f"{'=' * 70}")
    
    # Объединяем
    merged = pd.concat([rsna_manifest, sinoct_manifest], ignore_index=True)
    
    # Унифицируем колонки
    merged['id'] = merged['study_id'].fillna(merged['series_id'])
    merged = merged[['image', 'id', 'label', 'source']]
    
    merged.to_csv(output_path, index=False)
    print(f"Сохранено: {output_path}")
    
    # Статистика
    print(f"\n📊 Общая статистика:")
    print(f"   Всего: {len(merged)}")
    print(f"   RSNA: {(merged['source'] == 'rsna').sum()}")
    print(f"   SinoCT: {(merged['source'] == 'sinoct').sum()}")
    print(f"   Патология (1): {(merged['label'] == 1).sum()}")
    print(f"   Норма (0): {(merged['label'] == 0).sum()}")
    
    return merged


def main():
    # Пути
    rsna_npy_dir = Path("/data/rsna_npy")
    rsna_labels = Path("/data/rsna/stage_2_train.csv")
    rsna_manifest_path = Path("/data/rsna_npy/manifest.csv")
    rsna_map_csv = Path("/workspace/clearbrain_ct/ml/dataset_review/rsna_study_map.csv")
    
    sinoct_npy_dir = Path("/data/sinoct_npy")
    sinoct_labels = Path("/data/sinoct/labels.csv")
    sinoct_manifest_path = Path("/data/sinoct_npy/manifest.csv")
    
    merged_manifest_path = Path("/data/combined_manifest.csv")
    
    # Генерируем manifest'ы
    rsna_manifest = generate_rsna_manifest(rsna_npy_dir, rsna_labels, rsna_manifest_path, rsna_map_csv)
    sinoct_manifest = generate_sinoct_manifest(sinoct_npy_dir, sinoct_labels, sinoct_manifest_path)
    
    # Объединяем
    merged = merge_manifests(rsna_manifest, sinoct_manifest, merged_manifest_path)
    
    print(f"\n{'=' * 70}")
    print("✅ MANIFEST GENERATION COMPLETE!")
    print(f"{'=' * 70}")
    print(f"RSNA manifest:    {rsna_manifest_path}")
    print(f"SinoCT manifest:  {sinoct_manifest_path}")
    print(f"Merged manifest:  {merged_manifest_path}")


if __name__ == "__main__":
    main()