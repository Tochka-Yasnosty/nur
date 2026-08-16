"""
RSNA Map Generator
==================

Сканирует все DICOM файлы RSNA и создаёт карту:
- StudyID (для группировки)
- Z_pos (позиция среза по оси Z)
- filename

Эта карта нужна для сборки 3D объёмов из отдельных 2D срезов.

Usage:
    python -m ml.preprocessing.generate_rsna_map --limit 1000  # Тест
    python -m ml.preprocessing.generate_rsna_map               # Полное сканирование
"""

import os
import pandas as pd
import pydicom
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse

# Ограничиваем потоки
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"


def extract_dicom_metadata(dcm_path: str) -> dict:
    """Извлекает метаданные из одного DICOM файла"""
    try:
        dcm = pydicom.dcmread(dcm_path, stop_before_pixels=True)
        
        # Study Instance UID - для группировки
        study_uid = str(getattr(dcm, 'StudyInstanceUID', 'Unknown'))
        
        # Image Position Patient - Z координата
        ipp = getattr(dcm, 'ImagePositionPatient', None)
        z_pos = float(ipp[2]) if ipp else 0.0
        
        # Instance Number - для сортировки
        instance_num = int(getattr(dcm, 'InstanceNumber', 0))
        
        # Slice Location
        slice_loc = float(getattr(dcm, 'SliceLocation', 0.0))
        
        # Pixel Spacing
        ps = getattr(dcm, 'PixelSpacing', [1.0, 1.0])
        pixel_spacing_x = float(ps[0])
        pixel_spacing_y = float(ps[1])
        
        # Slice Thickness
        slice_thickness = float(getattr(dcm, 'SliceThickness', 1.0))
        
        # Rescale Slope/Intercept
        rescale_slope = float(getattr(dcm, 'RescaleSlope', 1))
        rescale_intercept = float(getattr(dcm, 'RescaleIntercept', 0))
        
        # Rows, Columns
        rows = int(getattr(dcm, 'Rows', 512))
        columns = int(getattr(dcm, 'Columns', 512))
        
        return {
            'filename': os.path.basename(dcm_path),
            'StudyID': study_uid,
            'Z_pos': z_pos,
            'InstanceNumber': instance_num,
            'SliceLocation': slice_loc,
            'PixelSpacingX': pixel_spacing_x,
            'PixelSpacingY': pixel_spacing_y,
            'SliceThickness': slice_thickness,
            'RescaleSlope': rescale_slope,
            'RescaleIntercept': rescale_intercept,
            'Rows': rows,
            'Columns': columns,
            'error': None
        }
        
    except Exception as e:
        return {
            'filename': os.path.basename(dcm_path),
            'StudyID': None,
            'Z_pos': 0.0,
            'InstanceNumber': 0,
            'SliceLocation': 0.0,
            'PixelSpacingX': 0.0,
            'PixelSpacingY': 0.0,
            'SliceThickness': 0.0,
            'RescaleSlope': 1,
            'RescaleIntercept': 0,
            'Rows': 0,
            'Columns': 0,
            'error': str(e)
        }


def main():
    parser = argparse.ArgumentParser(description="Generate RSNA DICOM Map")
    parser.add_argument("--limit", "-l", type=int, default=None, help="Limit number of files")
    parser.add_argument("--workers", "-w", type=int, default=24, help="Number of workers")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output CSV path")
    
    args = parser.parse_args()
    
    # Пути
    dicom_dir = Path("/data/rsna/stage_2_train")
    output_path = Path(args.output) if args.output else Path(__file__).parent.parent / "dataset_review" / "rsna_study_map.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"""
{'=' * 70}
🗺️ RSNA MAP GENERATOR
{'=' * 70}
DICOM Dir: {dicom_dir}
Output:    {output_path}
Workers:   {args.workers}
Limit:     {args.limit or 'All'}
{'=' * 70}
""")
    
    # Собираем все DICOM файлы
    print("📂 Сканирование файлов...")
    all_files = sorted(dicom_dir.glob("ID_*.dcm"))
    
    if args.limit:
        all_files = all_files[:args.limit]
    
    print(f"   Найдено файлов: {len(all_files)}")
    
    # Извлекаем метаданные
    print(f"\n🔄 Извлечение метаданных с {args.workers} воркерами...")
    
    results = []
    
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(extract_dicom_metadata, str(f)): f for f in all_files}
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Scanning"):
            result = future.result()
            results.append(result)
    
    # Создаём DataFrame
    df = pd.DataFrame(results)
    
    # Фильтруем ошибки
    errors = df[df['error'].notna()]
    valid = df[df['error'].isna()]
    
    print(f"\n📊 Результаты:")
    print(f"   Успешно: {len(valid)}")
    print(f"   Ошибок:  {len(errors)}")
    
    # Статистика по исследованиям
    if len(valid) > 0:
        study_counts = valid.groupby('StudyID').size()
        print(f"\n📈 Статистика по исследованиям:")
        print(f"   Уникальных StudyID: {len(study_counts)}")
        print(f"   Срезов на исследование:")
        print(f"      Min:  {study_counts.min()}")
        print(f"      Max:  {study_counts.max()}")
        print(f"      Mean: {study_counts.mean():.1f}")
        print(f"      Median: {study_counts.median():.1f}")
        
        # Гистограмма распределения
        print(f"\n   Распределение количества срезов:")
        for threshold in [10, 20, 30, 50, 100, 150, 200]:
            count = (study_counts >= threshold).sum()
            print(f"      >= {threshold:3d} срезов: {count} исследований")
    
    # Сохраняем
    df.to_csv(output_path, index=False)
    print(f"\n💾 Карта сохранена: {output_path}")
    
    # Сохраняем ошибки отдельно
    if len(errors) > 0:
        error_path = output_path.parent / "rsna_scan_errors.csv"
        errors.to_csv(error_path, index=False)
        print(f"❌ Ошибки сохранены: {error_path}")
    
    print("\n✅ Готово!")


if __name__ == "__main__":
    main()