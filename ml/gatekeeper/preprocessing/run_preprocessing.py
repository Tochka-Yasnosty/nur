"""
Unified Preprocessing Runner
============================

Единый скрипт для запуска препроцессинга RSNA и SinoCT.

Usage:
    # Полный препроцессинг обоих датасетов
    python -m ml.preprocessing.run_preprocessing --all

    # Только RSNA
    python -m ml.preprocessing.run_preprocessing --rsna

    # Только SinoCT
    python -m ml.preprocessing.run_preprocessing --sinoct

    # Тестовый запуск (100 исследований каждого)
    python -m ml.preprocessing.run_preprocessing --all --limit 100

    # Dry run (показать статистику)
    python -m ml.preprocessing.run_preprocessing --all --dry-run
"""

import os
import sys
import argparse
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import pandas as pd

# КРИТИЧНО: Ограничиваем потоки SimpleITK
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from .config import RSNAConfig, SinoCTConfig, get_output_size_mb, print_config
from .dicom_to_npy import DicomToNpyPipeline


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# СТАТИСТИКА
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def print_dataset_stats():
    """Выводит статистику по датасетам"""
    
    print(f"""
{'=' * 70}
📊 СТАТИСТИКА ДАТАСЕТОВ
{'=' * 70}

📁 RSNA:
   - 752,803 DICOM файлов
   - 21,744 исследования (StudyID)
   - Z coverage: 58-338mm (медиана 164mm)
   - Полноценные CT мозга ✅

📁 SinoCT:
   - 347,204 DICOM файлов
   - 9,779 серий
   - Z coverage: 160-280mm (после коррекции SliceThickness)
   - Полноценные CT мозга ✅

{'=' * 70}
📈 ИТОГО: 31,523 исследования
{'=' * 70}

💾 Ожидаемый размер:
   - 1 файл = 32 MB
   - Всего: {31523 * 32 / 1024:.1f} GB

⏱️  Ожидаемое время (28 воркеров):
   - ~2 сек/файл
   - ~{31523 * 2 / 28 / 60:.0f} минут
{'=' * 70}
""")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SinoCT PROCESSING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def scan_sinoct_series(config: SinoCTConfig, limit: int = None) -> list:
    """Сканирует структуру SinoCT"""
    series_list = []
    
    batch_dirs = sorted(config.dicom_root.glob("batch_*"))
    
    for batch_dir in batch_dirs:
        if not batch_dir.is_dir():
            continue
        
        for series_dir in batch_dir.iterdir():
            if not series_dir.is_dir():
                continue
            
            recon_dir = series_dir / config.sinoct_pattern
            if not recon_dir.exists():
                continue
            
            dcm_files = list(recon_dir.glob("*.dcm"))
            if not dcm_files:
                continue
            
            series_list.append((series_dir.name, str(recon_dir)))
            
            if limit and len(series_list) >= limit:
                return series_list
    
    return series_list


def process_sinoct(config: SinoCTConfig, limit: int = None, dry_run: bool = False):
    """Обработка SinoCT"""
    
    print(f"\n{'=' * 70}")
    print("🚀 SinoCT PREPROCESSING")
    print(f"{'=' * 70}")
    
    # Сканируем
    series_list = scan_sinoct_series(config, limit)
    print(f"Найдено серий: {len(series_list)}")
    
    # Фильтруем существующие
    config.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    skipped = 0
    
    for series_id, dicom_dir in series_list:
        output_path = config.output_dir / f"{series_id}.npy"
        if output_path.exists():
            skipped += 1
            continue
        tasks.append((series_id, dicom_dir, str(output_path)))
    
    print(f"К обработке: {len(tasks)}")
    print(f"Пропущено (существуют): {skipped}")
    
    if dry_run:
        print(f"\n🔍 DRY RUN:")
        print(f"   Ожидаемый размер: {len(tasks) * 32:.0f} MB")
        print(f"   Время: ~{len(tasks) * 2 / config.num_workers / 60:.0f} мин")
        return 0, 0
    
    if not tasks:
        print("✅ Все файлы уже обработаны!")
        return 0, 0
    
    # Обрабатываем
    return _run_processing(tasks, config.num_workers, "SinoCT")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# RSNA PROCESSING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def process_rsna(config: RSNAConfig, limit: int = None, dry_run: bool = False):
    """Обработка RSNA"""
    
    print(f"\n{'=' * 70}")
    print("🚀 RSNA PREPROCESSING")
    print(f"{'=' * 70}")
    
    # Читаем карту
    if not config.rsna_map_csv.exists():
        print(f"❌ Карта RSNA не найдена: {config.rsna_map_csv}")
        print("   Сначала сгенерируйте карту:")
        print("   python -m ml.preprocessing.generate_rsna_map")
        return 0, 0
    
    df = pd.read_csv(config.rsna_map_csv)
    print(f"Записей в карте: {len(df)}")
    
    # Группируем по StudyID
    grouped = df.groupby('StudyID')['filename'].apply(list).to_dict()
    print(f"Уникальных исследований: {len(grouped)}")
    
    # Фильтруем по количеству срезов (минимум 20)
    good_studies = {k: v for k, v in grouped.items() if len(v) >= 20}
    print(f"С >= 20 срезами: {len(good_studies)}")
    
    if limit:
        good_studies = dict(list(good_studies.items())[:limit])
    
    # Формируем задачи
    config.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    skipped = 0
    
    import tempfile
    import shutil
    
    for study_id, files in good_studies.items():
        output_path = config.output_dir / f"{study_id}.npy"
        if output_path.exists():
            skipped += 1
            continue
        
        # Для RSNA нужен список файлов
        tasks.append((study_id, files, str(output_path), str(config.dicom_root)))
    
    print(f"К обработке: {len(tasks)}")
    print(f"Пропущено (существуют): {skipped}")
    
    if dry_run:
        print(f"\n🔍 DRY RUN:")
        print(f"   Ожидаемый размер: {len(tasks) * 32:.0f} MB")
        print(f"   Время: ~{len(tasks) * 2 / config.num_workers / 60:.0f} мин")
        return 0, 0
    
    if not tasks:
        print("✅ Все файлы уже обработаны!")
        return 0, 0
    
    # Обрабатываем
    return _run_rsna_processing(tasks, config.num_workers)


def _process_rsna_task(args):
    """Обработка одного исследования RSNA (вынесено на уровень модуля для pickle)"""
    study_id, files, output_path, dicom_root = args
    pipeline = DicomToNpyPipeline(verbose=False)
    
    import tempfile
    import shutil
    
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            for fname in files:
                src = Path(dicom_root) / fname
                if src.exists():
                    dst = Path(temp_dir) / fname
                    shutil.copy2(src, dst)
            
            result = pipeline.process(temp_dir, output_path)
            result['study_id'] = study_id
            return result
    except Exception as e:
        return {'success': False, 'study_id': study_id, 'error': str(e)}


def _process_sinoct_task(args):
    """Обработка одной серии SinoCT (вынесено на уровень модуля для pickle)"""
    series_id, dicom_dir, output_path = args
    pipeline = DicomToNpyPipeline(verbose=False)
    result = pipeline.process(dicom_dir, output_path)
    result['series_id'] = series_id
    return result


def _run_rsna_processing(tasks: list, workers: int):
    """Запуск обработки RSNA с временной директорией"""
    
    successful = 0
    failed = []
    start_time = time.time()
    
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_process_rsna_task, t): t for t in tasks}
        
        with tqdm(total=len(tasks), desc="RSNA", unit="study") as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result['success']:
                    successful += 1
                else:
                    failed.append(result)
                pbar.update(1)
                pbar.set_postfix({'OK': successful, 'FAIL': len(failed)})
    
    elapsed = time.time() - start_time
    print(f"\n✅ Успешно: {successful}, ❌ Ошибок: {len(failed)}, ⏱️ {elapsed/60:.1f} мин")
    
    return successful, len(failed)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# COMMON PROCESSING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _run_processing(tasks: list, workers: int, name: str):
    """Общий запуск обработки"""
    
    successful = 0
    failed = []
    start_time = time.time()
    
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_process_sinoct_task, t): t for t in tasks}
        
        with tqdm(total=len(tasks), desc=name, unit="study") as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result['success']:
                    successful += 1
                else:
                    failed.append(result)
                pbar.update(1)
                pbar.set_postfix({'OK': successful, 'FAIL': len(failed)})
    
    elapsed = time.time() - start_time
    print(f"\n✅ Успешно: {successful}, ❌ Ошибок: {len(failed)}, ⏱️ {elapsed/60:.1f} мин")
    
    return successful, len(failed)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MAIN
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    parser = argparse.ArgumentParser(
        description="Unified CT Preprocessing Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--all', action='store_true', help='Обработать оба датасета')
    parser.add_argument('--rsna', action='store_true', help='Обработать RSNA')
    parser.add_argument('--sinoct', action='store_true', help='Обработать SinoCT')
    parser.add_argument('--limit', '-l', type=int, default=None, help='Лимит исследований')
    parser.add_argument('--dry-run', action='store_true', help='Только статистика')
    parser.add_argument('--workers', '-w', type=int, default=28, help='Количество воркеров')
    parser.add_argument('--stats', action='store_true', help='Показать статистику')
    
    args = parser.parse_args()
    
    # Статистика
    if args.stats:
        print_dataset_stats()
        return
    
    # Конфигурация
    print_config()
    
    rsna_config = RSNAConfig()
    rsna_config.num_workers = args.workers
    
    sinoct_config = SinoCTConfig()
    sinoct_config.num_workers = args.workers
    
    # Статистика датасетов
    print_dataset_stats()
    
    if args.dry_run:
        print("🔍 DRY RUN MODE\n")
    
    total_success = 0
    total_failed = 0
    
    # Обработка
    if args.all or args.rsna:
        s, f = process_rsna(rsna_config, args.limit, args.dry_run)
        total_success += s
        total_failed += f
    
    if args.all or args.sinoct:
        s, f = process_sinoct(sinoct_config, args.limit, args.dry_run)
        total_success += s
        total_failed += f
    
    if not (args.all or args.rsna or args.sinoct):
        print("\n⚠️  Укажите --all, --rsna или --sinoct")
        print("    Пример: python -m ml.preprocessing.run_preprocessing --all --dry-run")
    
    # Итоги
    if not args.dry_run and (args.all or args.rsna or args.sinoct):
        print(f"""
{'=' * 70}
📊 ИТОГИ
{'=' * 70}
✅ Успешно: {total_success}
❌ Ошибок: {total_failed}
{'=' * 70}
""")


if __name__ == "__main__":
    main()