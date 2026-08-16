"""
Dataset Analyzer
================

Анализирует DICOM файлы для сбора статистики:
- Количество срезов по Z
- Z-spacing (мм)
- Общее покрытие по Z (мм)
- Pixel spacing (X, Y)

Результат: Гистограмма распределения и рекомендации по порогам отсечения.

Usage:
    python -m ml.preprocessing.analyze_dataset --source sinoct --limit 100
    python -m ml.preprocessing.analyze_dataset --source rsna --limit 100
"""

import os
import sys
import pandas as pd
import numpy as np
import SimpleITK as sitk
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple, Any
import argparse
import matplotlib.pyplot as plt
from collections import defaultdict
import tempfile
import shutil

# Ограничиваем потоки SimpleITK для корректной работы мультипроцессинга
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"


def analyze_dicom_series(dicom_dir: str) -> Dict[str, Any]:
    """
    Анализирует одну DICOM серию
    
    Returns:
        Dict с метриками или None если ошибка
    """
    try:
        reader = sitk.ImageSeriesReader()
        dicom_names = reader.GetGDCMSeriesFileNames(dicom_dir)
        
        if not dicom_names:
            return None
        
        reader.SetFileNames(dicom_names)
        reader.MetaDataDictionaryArrayUpdateOn()
        
        image = reader.Execute()
        
        size = image.GetSize()
        spacing = image.GetSpacing()
        
        # Вычисляем покрытие по Z
        z_slices = size[2]
        z_spacing = spacing[2]
        z_coverage_mm = z_slices * z_spacing
        
        # Pixel spacing (X, Y)
        pixel_spacing_x = spacing[0]
        pixel_spacing_y = spacing[1]
        
        # Проверка на пустоту
        array = sitk.GetArrayFromImage(image)
        max_hu = np.max(array)
        min_hu = np.min(array)
        mean_hu = np.mean(array)
        
        return {
            'path': dicom_dir,
            'z_slices': z_slices,
            'z_spacing_mm': z_spacing,
            'z_coverage_mm': z_coverage_mm,
            'pixel_spacing_x': pixel_spacing_x,
            'pixel_spacing_y': pixel_spacing_y,
            'size_x': size[0],
            'size_y': size[1],
            'max_hu': max_hu,
            'min_hu': min_hu,
            'mean_hu': mean_hu,
            'is_valid': max_hu > 100 and z_coverage_mm >= 50
        }
        
    except Exception as e:
        return {
            'path': dicom_dir,
            'error': str(e),
            'is_valid': False
        }


def scan_sinoct(root_dir: Path, limit: int = None) -> List[str]:
    """Сканирует структуру SinoCT - все batch_*/series_*/reconstructed_image/"""
    series_dirs = []
    
    for batch_dir in sorted(root_dir.glob("batch_*")):
        if not batch_dir.is_dir():
            continue
        
        for series_dir in batch_dir.iterdir():
            if not series_dir.is_dir():
                continue
            
            recon_dir = series_dir / "reconstructed_image"
            if recon_dir.exists():
                series_dirs.append(str(recon_dir))
            
            if limit and len(series_dirs) >= limit:
                return series_dirs
    
    return series_dirs


def extract_rsna_study_uid(dcm_path: str) -> Tuple[str, str]:
    """Извлекает StudyInstanceUID из DICOM файла RSNA"""
    try:
        reader = sitk.ImageFileReader()
        reader.SetFileName(dcm_path)
        reader.ReadImageInformation()
        
        # StudyInstanceUID (0020|000d)
        study_uid = reader.GetMetaData('0020|000d') if reader.HasMetaDataKey('0020|000d') else None
        filename = os.path.basename(dcm_path)
        
        return (study_uid, filename)
    except Exception as e:
        return (None, os.path.basename(dcm_path))


def scan_rsna_full(dicom_dir: Path, limit: int = None) -> Dict[str, List[str]]:
    """
    Сканирует RSNA и группирует файлы по StudyInstanceUID
    
    Returns:
        Dict[study_uid, List[dcm_paths]]
    """
    print("📂 Сканирование RSNA файлов...")
    
    all_files = sorted(dicom_dir.glob("ID_*.dcm"))
    if limit:
        all_files = all_files[:limit]
    
    print(f"   Найдено файлов: {len(all_files)}")
    
    # Группируем по StudyInstanceUID
    study_groups = defaultdict(list)
    
    # Используем мультипроцессинг для извлечения UID
    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(extract_rsna_study_uid, str(f)): f for f in all_files}
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Группировка"):
            study_uid, filename = future.result()
            if study_uid:
                full_path = str(futures[future])
                study_groups[study_uid].append(full_path)
    
    print(f"   Найдено уникальных исследований: {len(study_groups)}")
    
    return dict(study_groups)


def analyze_rsna_study_group(args: Tuple[str, List[str]]) -> Dict[str, Any]:
    """Анализирует группу DICOM файлов RSNA как одно исследование"""
    study_uid, dcm_files = args
    
    if len(dcm_files) < 10:  # Минимум 10 срезов для валидного исследования
        return {
            'study_uid': study_uid,
            'z_slices': len(dcm_files),
            'error': 'Too few slices',
            'is_valid': False
        }
    
    try:
        # Создаём временную директорию для серии
        with tempfile.TemporaryDirectory() as temp_dir:
            for src_file in dcm_files:
                dst_file = os.path.join(temp_dir, os.path.basename(src_file))
                shutil.copy2(src_file, dst_file)
            
            # Пробуем прочитать как серию
            reader = sitk.ImageSeriesReader()
            dicom_names = reader.GetGDCMSeriesFileNames(temp_dir)
            
            if not dicom_names:
                # Fallback: сортируем по InstanceNumber или по имени файла
                dicom_names = sorted([os.path.join(temp_dir, f) for f in os.listdir(temp_dir)])
            
            reader.SetFileNames(dicom_names)
            image = reader.Execute()
            
            size = image.GetSize()
            spacing = image.GetSpacing()
            
            z_slices = size[2]
            z_spacing = spacing[2]
            z_coverage_mm = z_slices * z_spacing
            
            array = sitk.GetArrayFromImage(image)
            max_hu = np.max(array)
            min_hu = np.min(array)
            mean_hu = np.mean(array)
            
            return {
                'study_uid': study_uid,
                'z_slices': z_slices,
                'z_spacing_mm': z_spacing,
                'z_coverage_mm': z_coverage_mm,
                'pixel_spacing_x': spacing[0],
                'pixel_spacing_y': spacing[1],
                'size_x': size[0],
                'size_y': size[1],
                'max_hu': max_hu,
                'min_hu': min_hu,
                'mean_hu': mean_hu,
                'is_valid': max_hu > 100 and z_coverage_mm >= 80
            }
            
    except Exception as e:
        return {
            'study_uid': study_uid,
            'error': str(e),
            'is_valid': False
        }


def plot_histogram(df: pd.DataFrame, output_dir: Path, source_name: str):
    """Строит гистограммы распределения"""
    
    valid_df = df[df['is_valid'] == True].copy()
    
    if len(valid_df) == 0:
        print("⚠️ Нет валидных данных для построения гистограмм")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Z Coverage (мм)
    ax1 = axes[0, 0]
    ax1.hist(valid_df['z_coverage_mm'], bins=50, edgecolor='black', alpha=0.7)
    ax1.axvline(x=80, color='r', linestyle='--', label='MIN_Z=80mm')
    ax1.axvline(x=100, color='orange', linestyle='--', label='Recommended=100mm')
    ax1.set_xlabel('Z Coverage (mm)')
    ax1.set_ylabel('Count')
    ax1.set_title('Distribution of Z Coverage')
    ax1.legend()
    
    # 2. Z Slices count
    ax2 = axes[0, 1]
    ax2.hist(valid_df['z_slices'], bins=50, edgecolor='black', alpha=0.7)
    ax2.set_xlabel('Number of Z Slices')
    ax2.set_ylabel('Count')
    ax2.set_title('Distribution of Z Slices')
    
    # 3. Pixel Spacing
    ax3 = axes[1, 0]
    ax3.hist(valid_df['pixel_spacing_x'], bins=50, edgecolor='black', alpha=0.7)
    ax3.axvline(x=2.0, color='r', linestyle='--', label='MAX_SPACING=2mm')
    ax3.set_xlabel('Pixel Spacing X (mm)')
    ax3.set_ylabel('Count')
    ax3.set_title('Distribution of Pixel Spacing')
    ax3.legend()
    
    # 4. Max HU
    ax4 = axes[1, 1]
    ax4.hist(valid_df['max_hu'], bins=50, edgecolor='black', alpha=0.7)
    ax4.axvline(x=100, color='r', linestyle='--', label='MIN_HU=100 (bones)')
    ax4.set_xlabel('Max HU Value')
    ax4.set_ylabel('Count')
    ax4.set_title('Distribution of Max HU (Quality Check)')
    ax4.legend()
    
    plt.tight_layout()
    
    output_path = output_dir / f"{source_name}_analysis_histograms.png"
    plt.savefig(output_path, dpi=150)
    print(f"\n📊 Гистограммы сохранены: {output_path}")
    
    plt.close()


def print_statistics(df: pd.DataFrame):
    """Выводит статистику по данным"""
    
    total = len(df)
    valid = len(df[df['is_valid'] == True])
    invalid = total - valid
    
    print(f"\n{'=' * 70}")
    print("📊 СТАТИСТИКА ДАТАСЕТА")
    print(f"{'=' * 70}")
    print(f"Всего исследований:     {total}")
    print(f"Валидных:               {valid} ({valid/total*100:.1f}%)")
    print(f"Невалидных:             {invalid} ({invalid/total*100:.1f}%)")
    
    if valid > 0:
        valid_df = df[df['is_valid'] == True]
        
        print(f"\n📏 Z Coverage (мм):")
        print(f"   Min:    {valid_df['z_coverage_mm'].min():.1f}")
        print(f"   Max:    {valid_df['z_coverage_mm'].max():.1f}")
        print(f"   Mean:   {valid_df['z_coverage_mm'].mean():.1f}")
        print(f"   Median: {valid_df['z_coverage_mm'].median():.1f}")
        
        p10 = valid_df['z_coverage_mm'].quantile(0.1)
        p25 = valid_df['z_coverage_mm'].quantile(0.25)
        p50 = valid_df['z_coverage_mm'].quantile(0.5)
        p75 = valid_df['z_coverage_mm'].quantile(0.75)
        p90 = valid_df['z_coverage_mm'].quantile(0.9)
        
        print(f"\n   Процентили:")
        print(f"   10%: {p10:.1f}mm")
        print(f"   25%: {p25:.1f}mm")
        print(f"   50%: {p50:.1f}mm")
        print(f"   75%: {p75:.1f}mm")
        print(f"   90%: {p90:.1f}mm")
        
        print(f"\n📐 Z Slices:")
        print(f"   Min:    {valid_df['z_slices'].min()}")
        print(f"   Max:    {valid_df['z_slices'].max()}")
        print(f"   Mean:   {valid_df['z_slices'].mean():.1f}")
        
        print(f"\n🎯 Pixel Spacing (мм):")
        print(f"   X: {valid_df['pixel_spacing_x'].min():.3f} - {valid_df['pixel_spacing_x'].max():.3f}")
        print(f"   Y: {valid_df['pixel_spacing_y'].min():.3f} - {valid_df['pixel_spacing_y'].max():.3f}")
        
        print(f"\n🔬 HU Values:")
        print(f"   Max HU:  {valid_df['max_hu'].min():.0f} - {valid_df['max_hu'].max():.0f}")
        print(f"   Min HU:  {valid_df['min_hu'].min():.0f} - {valid_df['min_hu'].max():.0f}")
        
        print(f"\n{'=' * 70}")
        print("💡 РЕКОМЕНДАЦИИ")
        print(f"{'=' * 70}")
        
        recommended_min_z = max(80, p10)
        print(f"MIN_Z_COVERAGE_MM = {recommended_min_z:.0f}  # 10-й процентиль")
        
        recommended_target_z = int(p50 / 1.5)
        recommended_target_z = max(64, min(128, recommended_target_z))
        print(f"TARGET_SIZE[2] = {recommended_target_z}  # ~{recommended_target_z * 1.5}mm при spacing 1.5mm")
        
        garbage_count = len(valid_df[valid_df['z_coverage_mm'] < 80])
        if garbage_count > 0:
            print(f"\n⚠️  Обнаружено {garbage_count} исследований с Z < 80mm (возможно мусор)")
    
    print(f"{'=' * 70}")


def main():
    parser = argparse.ArgumentParser(description="Dataset Analyzer")
    parser.add_argument("--source", "-s", choices=["sinoct", "rsna"], required=True, help="Dataset to analyze")
    parser.add_argument("--limit", "-l", type=int, default=None, help="Limit number of files/studies")
    parser.add_argument("--workers", "-w", type=int, default=8, help="Number of workers")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output directory")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output) if args.output else Path(__file__).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"""
{'=' * 70}
📊 DATASET ANALYZER
{'=' * 70}
Source:   {args.source}
Limit:    {args.limit or 'All'}
Workers:  {args.workers}
Output:   {output_dir}
{'=' * 70}
""")
    
    results = []
    
    if args.source == "sinoct":
        from .config import SinoCTConfig
        config = SinoCTConfig()
        
        print("📂 Сканирование SinoCT...")
        series_dirs = scan_sinoct(config.dicom_root, args.limit)
        print(f"   Найдено серий: {len(series_dirs)}")
        
        print(f"\n🔄 Анализ с {args.workers} воркерами...")
        
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(analyze_dicom_series, d): d for d in series_dirs}
            
            for future in tqdm(as_completed(futures), total=len(futures), desc="Analyzing"):
                result = future.result()
                if result:
                    results.append(result)
    
    elif args.source == "rsna":
        from .config import RSNAConfig
        config = RSNAConfig()
        
        # Группируем файлы по StudyInstanceUID
        study_groups = scan_rsna_full(config.dicom_root, args.limit)
        
        if args.limit:
            # Ограничиваем количество исследований
            study_groups = dict(list(study_groups.items())[:args.limit])
        
        print(f"\n🔄 Анализ {len(study_groups)} исследований с {args.workers} воркерами...")
        
        tasks = list(study_groups.items())
        
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(analyze_rsna_study_group, t): t for t in tasks}
            
            for future in tqdm(as_completed(futures), total=len(futures), desc="Analyzing"):
                result = future.result()
                if result:
                    results.append(result)
    
    df = pd.DataFrame(results)
    
    csv_path = output_dir / f"{args.source}_analysis.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n💾 Результаты сохранены: {csv_path}")
    
    print_statistics(df)
    
    if len(df) > 0:
        plot_histogram(df, output_dir, args.source)
    
    print("\n✅ Анализ завершён!")


if __name__ == "__main__":
    main()