"""
RSNA DICOM to NPY Preprocessing
================================

Конвертация RSNA DICOM датасета в .npy формат [4, 128, 256, 256] uint8

Особенности RSNA:
- ~750,000 DICOM файлов в одной директории
- Требуется CSV маппинг для группировки по StudyID
- Мультипроцессинг для ускорения обработки

Usage:
    python preprocess_rsna.py [--workers N] [--limit N] [--dry-run]
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Dict, Any, Tuple
import argparse
import time
from datetime import datetime

# Добавляем родительскую директорию в path
sys.path.insert(0, str(Path(__file__).parent.parent))

from preprocessing.config import RSNAConfig, print_config, get_output_size_mb
from preprocessing.dicom_to_npy import DicomToNpyPipeline, process_single_study


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# КОНФИГУРАЦИЯ
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def get_config() -> RSNAConfig:
    """Возвращает конфигурацию RSNA"""
    return RSNAConfig()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ПОДГОТОВКА ЗАДАЧ
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def prepare_tasks(
    config: RSNAConfig,
    limit: int = None,
    skip_existing: bool = True
) -> List[Tuple[str, str, str]]:
    """
    Подготавливает список задач для обработки
    
    Args:
        config: Конфигурация RSNA
        limit: Ограничение количества исследований (для тестов)
        skip_existing: Пропускать уже обработанные файлы
        
    Returns:
        List of (study_id, dicom_dir, output_path) tuples
    """
    print(f"\n📖 Читаем CSV маппинг: {config.rsna_map_csv}")
    
    if not config.rsna_map_csv.exists():
        raise FileNotFoundError(f"CSV маппинг не найден: {config.rsna_map_csv}")
    
    df = pd.read_csv(config.rsna_map_csv)
    
    print(f"   Всего записей в CSV: {len(df)}")
    print(f"   Колонки: {list(df.columns)}")
    
    # Группируем по StudyID
    if 'StudyID' not in df.columns:
        raise ValueError("CSV должен содержать колонку 'StudyID'")
    
    # Проверяем наличие колонки с путями к файлам
    filename_col = None
    for col in ['filename', 'FilePath', 'file_path', 'path']:
        if col in df.columns:
            filename_col = col
            break
    
    if filename_col is None:
        raise ValueError("CSV должен содержать колонку с именами файлов (filename/FilePath)")
    
    print(f"   Используем колонку файлов: '{filename_col}'")
    
    # Группируем файлы по StudyID
    grouped = df.groupby('StudyID')[filename_col].apply(list).to_dict()
    
    print(f"   Уникальных исследований: {len(grouped)}")
    
    # Создаём выходную директорию
    config.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Формируем задачи
    tasks = []
    skipped = 0
    
    for study_id, files in grouped.items():
        output_path = config.output_dir / f"{study_id}.npy"

        if skip_existing and output_path.exists():
            skipped += 1
            continue

        # Полные пути к DICOM файлам этого исследования
        full_paths = [str(config.dicom_root / f) for f in files]

        tasks.append((str(study_id), full_paths, str(output_path)))

        if limit and len(tasks) >= limit:
            break
    
    print(f"\n📦 Задач подготовлено: {len(tasks)}")
    print(f"   Пропущено (существуют): {skipped}")
    
    return tasks


def process_rsna_study(
    study_id: str,
    file_paths: list,
    output_path: str,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Обработка одного исследования RSNA.
    file_paths — список полных путей к DICOM файлам этого исследования.
    """
    import tempfile

    pipeline = DicomToNpyPipeline(verbose=verbose, use_crop_pipeline=True)

    try:
        existing = [f for f in file_paths if os.path.exists(f)]
        if not existing:
            return {
                'success': False,
                'study_id': study_id,
                'error': f'No DICOM files found on disk for study {study_id}'
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            for src_file in existing:
                dst_file = os.path.join(temp_dir, os.path.basename(src_file))
                os.symlink(src_file, dst_file)

            result = pipeline.process(temp_dir, output_path)
            result['study_id'] = study_id
            return result

    except Exception as e:
        return {
            'success': False,
            'study_id': study_id,
            'error': str(e)
        }


def process_task_wrapper(args: Tuple) -> Dict[str, Any]:
    """Wrapper для multiprocessing"""
    study_id, file_paths, output_path = args
    return process_rsna_study(study_id, file_paths, output_path, verbose=False)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ГЕНЕРАЦИЯ MANIFEST
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def generate_manifest(
    config: RSNAConfig,
    labels_csv: str = None
) -> pd.DataFrame:
    """
    Генерирует manifest.csv для обработанных файлов
    
    Args:
        config: Конфигурация RSNA
        labels_csv: Путь к CSV с метками (опционально)
        
    Returns:
        DataFrame с manifest
    """
    print(f"\n📝 Генерация manifest...")
    
    # Собираем все .npy файлы
    npy_files = list(config.output_dir.glob("*.npy"))
    print(f"   Найдено файлов: {len(npy_files)}")
    
    # Загружаем метки если есть
    labels_df = None
    if labels_csv and Path(labels_csv).exists():
        labels_df = pd.read_csv(labels_csv)
        print(f"   Загружены метки из: {labels_csv}")
    
    # Создаём manifest
    rows = []
    for npy_file in npy_files:
        study_id = npy_file.stem
        
        row = {
            'image': str(npy_file),
            'study_id': study_id,
            'source': 'rsna'
        }
        
        # Добавляем метку если есть
        if labels_df is not None:
            label_row = labels_df[labels_df['StudyID'] == study_id]
            if not label_row.empty:
                row['label'] = label_row.iloc[0].get('Label', label_row.iloc[0].get('label', 0))
            else:
                row['label'] = 0
        
        rows.append(row)
    
    manifest_df = pd.DataFrame(rows)
    
    # Сохраняем
    manifest_df.to_csv(config.manifest_path, index=False)
    print(f"   Сохранено в: {config.manifest_path}")
    
    return manifest_df


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MAIN
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    parser = argparse.ArgumentParser(
        description="RSNA DICOM to NPY Preprocessing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Полная обработка
    python preprocess_rsna.py
    
    # Тестовый запуск (100 исследований)
    python preprocess_rsna.py --limit 100
    
    # Сухой запуск (показать статистику)
    python preprocess_rsna.py --dry-run
    
    # 16 воркеров
    python preprocess_rsna.py --workers 16
"""
    )
    
    parser.add_argument(
        '--workers', '-w',
        type=int,
        default=20,
        help='Количество параллельных процессов (default: 20)'
    )
    
    parser.add_argument(
        '--limit', '-l',
        type=int,
        default=None,
        help='Ограничение количества исследований (для тестов)'
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Только показать статистику, не обрабатывать'
    )
    
    parser.add_argument(
        '--no-skip',
        action='store_true',
        help='Не пропускать существующие файлы'
    )
    
    parser.add_argument(
        '--labels',
        type=str,
        default=None,
        help='Путь к CSV с метками для manifest'
    )
    
    args = parser.parse_args()
    
    # Конфигурация
    config = get_config()
    
    # Выводим конфигурацию
    print(f"""
{'=' * 70}
🚀 RSNA DICOM to NPY Preprocessing
{'=' * 70}
""")
    print_config()
    
    print(f"""
📁 RSNA Configuration:
   DICOM Root:    {config.dicom_root}
   Output Dir:    {config.output_dir}
   CSV Mapping:   {config.rsna_map_csv}
   Workers:       {args.workers}
   Limit:         {args.limit or 'None'}
{'=' * 70}
""")
    
    # Проверяем существование путей
    if not config.dicom_root.exists():
        print(f"❌ DICOM директория не найдена: {config.dicom_root}")
        sys.exit(1)
    
    # Подготавливаем задачи
    try:
        tasks = prepare_tasks(
            config,
            limit=args.limit,
            skip_existing=not args.no_skip
        )
    except Exception as e:
        print(f"❌ Ошибка подготовки задач: {e}")
        sys.exit(1)
    
    if args.dry_run:
        print("\n🔍 DRY RUN - статистика:")
        print(f"   Исследований для обработки: {len(tasks)}")
        print(f"   Ожидаемый размер: {len(tasks) * get_output_size_mb():.1f} MB")
        print(f"   Время (оценка): {len(tasks) * 2 / 60:.1f} мин (при 2s/файл)")
        return
    
    if not tasks:
        print("\n✅ Все файлы уже обработаны!")
        
        # Генерируем manifest
        generate_manifest(config, args.labels)
        return
    
    # Обработка
    start_time = time.time()
    
    print(f"\n🚀 Начинаем обработку {len(tasks)} исследований...")
    print(f"   Ожидаемое время: ~{len(tasks) * 2 / args.workers / 60:.1f} мин\n")
    
    successful = 0
    failed = []
    
    # ProcessPoolExecutor для параллельной обработки
    # max_tasks_per_child=50: перезапускаем воркер каждые 50 задач,
    # чтобы освобождать накопленную память SimpleITK/scipy (защита от утечек)
    # Задачи подаются чанками по chunk_size, а не все сразу (защита от OOM на Future-объектах при 15K задачах)
    CHUNK_SIZE = args.workers * 4

    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=50) as executor:
        with tqdm(total=len(tasks), desc="Processing", unit="study") as pbar:
            for chunk_start in range(0, len(tasks), CHUNK_SIZE):
                chunk = tasks[chunk_start : chunk_start + CHUNK_SIZE]
                futures = {executor.submit(process_task_wrapper, task): task for task in chunk}

                for future in as_completed(futures):
                    result = future.result()

                    if result['success']:
                        successful += 1
                    else:
                        failed.append({
                            'study_id': result.get('study_id', 'unknown'),
                            'error': result.get('error', 'Unknown error')
                        })

                    pbar.update(1)
                    pbar.set_postfix({'OK': successful, 'FAIL': len(failed)})
    
    elapsed_time = time.time() - start_time
    
    # Итоги
    print(f"""
{'=' * 70}
📊 ИТОГИ ОБРАБОТКИ RSNA
{'=' * 70}
✅ Успешно:     {successful}
❌ Ошибок:      {len(failed)}
⏱️  Время:       {elapsed_time / 60:.1f} мин
⚡ Скорость:    {len(tasks) / elapsed_time:.2f} файлов/сек
📁 Выход:       {config.output_dir}
{'=' * 70}
""")
    
    # Сохраняем лог ошибок
    if failed:
        error_log = config.output_dir / "errors.csv"
        pd.DataFrame(failed).to_csv(error_log, index=False)
        print(f"\n⚠️  Лог ошибок: {error_log}")
        
        print("\nПримеры ошибок:")
        for err in failed[:5]:
            print(f"   {err['study_id']}: {err['error'][:80]}...")
    
    # Генерируем manifest
    manifest_df = generate_manifest(config, args.labels)
    
    print(f"""
{'=' * 70}
✅ PREPROCESSING ЗАВЕРШЁН!
{'=' * 70}
Manifest: {config.manifest_path}
Файлов:   {len(manifest_df)}

🚀 Следующие шаги:
   1. Проверьте manifest.csv
   2. Обновите dataset_gatekeeper_v5.py для использования .npy файлов
   3. Запустите обучение!
""")


if __name__ == "__main__":
    main()