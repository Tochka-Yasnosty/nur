"""
Analyze RSNA Labels
===================

Анализирует исходный train.csv и определяет метки для каждой серии.

Логика:
- Если во всех 6 строках для серии стоят 0 → пациент здоров (метка 0)
- Если хотя бы в одной строке 1 → пациент болен (метка 1)
"""

import pandas as pd
from pathlib import Path
from tqdm import tqdm


def analyze_rsna_labels(
    train_csv: Path,
    map_csv: Path,
    npy_dir: Path
):
    print("=" * 70)
    print("📊 АНАЛИЗ МЕТОК RSNA")
    print("=" * 70)
    
    # 1. Читаем train.csv
    print("\n1️⃣ Читаем train.csv...")
    train_df = pd.read_csv(train_csv)
    print(f"   Всего строк: {len(train_df):,}")
    
    # Извлекаем image_id и subtype
    train_df['image_id'] = train_df['ID'].str.rsplit('_', n=1).str[0]
    train_df['subtype'] = train_df['ID'].str.rsplit('_', n=1).str[1]
    
    print(f"   Уникальных image_id: {train_df['image_id'].nunique():,}")
    
    # 2. Группируем по image_id и проверяем все 6 меток
    print("\n2️⃣ Анализируем метки для каждого image_id...")
    
    # Создаём сводную таблицу: image_id -> max_label
    # Если хотя бы один subtype имеет label=1, то max_label=1
    image_labels = train_df.groupby('image_id')['Label'].max().reset_index()
    image_labels.columns = ['image_id', 'label']
    
    print(f"   image_id с меткой 0 (здоров): {(image_labels['label'] == 0).sum():,}")
    print(f"   image_id с меткой 1 (болен): {(image_labels['label'] == 1).sum():,}")
    
    # 3. Читаем маппинг StudyID → filename
    print("\n3️⃣ Читаем маппинг StudyID → filename...")
    map_df = pd.read_csv(map_csv)
    print(f"   Всего записей в маппинге: {len(map_df):,}")
    print(f"   Уникальных StudyID: {map_df['StudyID'].nunique():,}")
    print(f"   Уникальных filename: {map_df['filename'].nunique():,}")
    
    # Убираем .dcm из filename для сопоставления
    map_df['image_id'] = map_df['filename'].str.replace('.dcm', '')
    
    # 4. Связываем StudyID с метками
    print("\n4️⃣ Связываем StudyID с метками...")
    
    # Merge маппинга с метками
    merged = map_df.merge(image_labels, on='image_id', how='left')
    
    print(f"   После merge: {len(merged):,} записей")
    print(f"   Записей без метки: {merged['label'].isna().sum():,}")
    
    # 5. Определяем метку для каждого StudyID
    print("\n5️⃣ Определяем метку для каждого StudyID...")
    
    # Для каждого StudyID берём максимальную метку среди всех его файлов
    study_labels = merged.groupby('StudyID')['label'].max().reset_index()
    study_labels['label'] = study_labels['label'].fillna(0).astype(int)
    
    print(f"   Уникальных StudyID: {len(study_labels):,}")
    print(f"   StudyID с меткой 0 (здоров): {(study_labels['label'] == 0).sum():,}")
    print(f"   StudyID с меткой 1 (болен): {(study_labels['label'] == 1).sum():,}")
    
    # 6. Проверяем .npy файлы
    print("\n6️⃣ Проверяем .npy файлы...")
    npy_files = list(npy_dir.glob("*.npy"))
    print(f"   Всего .npy файлов: {len(npy_files):,}")
    
    # Создаём словарь StudyID → label
    study_to_label = dict(zip(study_labels['StudyID'], study_labels['label']))
    
    # Считаем метки для .npy файлов
    npy_labels = []
    matched = 0
    for npy_file in tqdm(npy_files, desc="   Проверка"):
        study_id = npy_file.stem
        label = study_to_label.get(study_id, None)
        if label is not None:
            matched += 1
            npy_labels.append({'study_id': study_id, 'label': label})
    
    print(f"   Совпадений: {matched:,} / {len(npy_files):,}")
    
    # Статистика
    npy_df = pd.DataFrame(npy_labels)
    if len(npy_df) > 0:
        print(f"\n📊 ИТОГОВАЯ СТАТИСТИКА:")
        print(f"   Всего .npy с метками: {len(npy_df):,}")
        print(f"   Здоровые (0): {(npy_df['label'] == 0).sum():,} ({(npy_df['label'] == 0).sum() / len(npy_df) * 100:.1f}%)")
        print(f"   Больные (1): {(npy_df['label'] == 1).sum():,} ({(npy_df['label'] == 1).sum() / len(npy_df) * 100:.1f}%)")
    
    # 7. Сравниваем с текущим manifest
    print("\n7️⃣ Сравниваем с текущим manifest.csv...")
    manifest_path = npy_dir / "manifest.csv"
    if manifest_path.exists():
        current_manifest = pd.read_csv(manifest_path)
        print(f"   Текущий manifest: {len(current_manifest):,} записей")
        print(f"   Здоровые (0): {(current_manifest['label'] == 0).sum():,}")
        print(f"   Больные (1): {(current_manifest['label'] == 1).sum():,}")
        
        # Сравниваем
        if len(npy_df) > 0:
            compare = current_manifest.merge(npy_df, on='study_id', suffixes=('_current', '_new'))
            diff = (compare['label_current'] != compare['label_new']).sum()
            print(f"\n   ⚠️ Расхождений: {diff:,}")
            
            if diff > 0:
                print("\n   Примеры расхождений:")
                diff_rows = compare[compare['label_current'] != compare['label_new']].head(10)
                for _, row in diff_rows.iterrows():
                    print(f"      {row['study_id']}: текущий={row['label_current']}, новый={row['label_new']}")
    else:
        print("   manifest.csv не найден")
    
    return study_labels, npy_df


def main():
    train_csv = Path("/data/rsna/stage_2_train.csv")
    map_csv = Path("/workspace/clearbrain_ct/ml/dataset_review/rsna_study_map.csv")
    npy_dir = Path("/data/rsna_npy")
    
    study_labels, npy_df = analyze_rsna_labels(train_csv, map_csv, npy_dir)
    
    print("\n" + "=" * 70)
    print("✅ АНАЛИЗ ЗАВЕРШЁН")
    print("=" * 70)


if __name__ == "__main__":
    main()
