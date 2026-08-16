"""
SinoCT DICOM to NPY Preprocessing
==================================

Конвертация SinoCT DICOM датасета в .npy формат [4, 128, 256, 256] uint8

Особенности SinoCT:
- Структурирован по batch_1, batch_2, ... batch_9
- DICOM файлы в подпапке reconstructed_image/
- Требуется обход директорий

Usage:
    python preprocess_sinoct.py [--workers N] [--limit N] [--dry-run]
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

from preprocessing.config import SinoCTConfig, print_config, get_output_size_mb
from preprocessing.dicom_to_npy import DicomToNpyPipeline


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# КОНФИГУРАЦИЯ
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def get_config() -> SinoCTConfig:
    """Возвращает конфигурацию SinoCT"""
    return SinoCTConfig()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# СКАНИРОВАНИЕ ДИРЕКТОРИЙ
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def scan_sinoct_series(
    config: SinoCTConfig,
    limit: int = None
) -> List[Tuple[str, str]]:
    """
    Сканирует структуру SinoCT и находит все серии DICOM
    
    Структура SinoCT:
    /sinoct/
    ├── batch_1/
    │   ├── series_id_1/
    │   │   └── reconstructed_image/
    │   │       ├── 1.dcm
    │   │       ├── 2.dcm
    │   │       └── ...
    │   └── series_id_2/
    │       └── reconstructed_image/
    │           └── ...
    ├── batch_2/
    │   └── ...
    └── ...
    
    Args:
        config: Конфигурация SinoCT
        limit: Ограничение количества серий
        
    Returns:
        List of (series_id, dicom_dir) tuples
    """
    print(f"\n📂 Сканирование SinoCT: {config.dicom_root}")
    
    series_list = []
    
    # Ищем все batch директории
    batch_dirs = sorted(config.dicom_root.glob("batch_*"))
    print(f"   Найдено batch директорий: {len(batch_dirs)}")
    
    for batch_dir in batch_dirs:
        if not batch_dir.is_dir():
            continue
        
        # Ищем серии в batch
        for series_dir in batch_dir.iterdir():
            if not series_dir.is_dir():
                continue
            
            # Ищем reconstructed_image
            recon_dir = series_dir / config.sinoct_pattern
            if not recon_dir.exists():
                # Пробуем без подпапки
                recon_dir = series_dir
            
            # Проверяем наличие DICOM файлов
            dcm_files = list(recon_dir.glob("*.dcm"))
            if not dcm_files:
                continue
            
            series_id = series_dir.name
            series_list.append((series_id, str(recon_dir)))
            
            if limit and len(series_list) >= limit:
                break
        
        if limit and len(series_list) >= limit:
            break
    
    print(f"   Найдено серий: {len(series_list)}")
    
    return series_list


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ПОДГОТОВКА ЗАДАЧ
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def prepare_tasks(
    config: SinoCTConfig,
    limit: int = None,
    skip_existing: bool = True
) -> List[Tuple[str, str, str]]:
    """
    Подготавливает список задач для обработки
    
    Args:
        config: Конфигурация SinoCT
        limit: Ограничение количества исследований
        skip_existing: Пропускать уже обработанные файлы
        
    Returns:
        List of (series_id, dicom_dir, output_path) tuples
    """
    # Сканируем структуру
    series_list = scan_sinoct_series(config, limit)
    
    # Создаём выходную директорию
    config.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Формируем задачи
    tasks = []
    skipped = 0
    
    for series_id, dicom_dir in series_list:
        output_path = config.output_dir / f"{series_id}.npy"
        
        # Пропускаем существующие
        if skip_existing and output_path.exists():
            skipped += 1
            continue
        
        tasks.append((series_id, dicom_dir, str(output_path)))
    
    print(f"\n📦 Задач подготовлено: {len(tasks)}")
    print(f"   Пропущено (существуют): {skipped}")
    
    return tasks


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ОБРАБОТКА ОДНОЙ СЕРИИ
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def process_sinoct_study(
    series_id: str,
    dicom_dir: str,
    output_path: str,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Обработка одной серии SinoCT
    
    Args:
        series_id: ID серии
        dicom_dir: Путь к директории с DICOM файлами
        output_path: Путь для сохранения .npy
        verbose: Подробный вывод
        
    Returns:
        Dict с результатами
    """
    pipeline = DicomToNpyPipeline(verbose=verbose, use_crop_pipeline=True)

    try:
        result = pipeline.process(dicom_dir, output_path)
        result['series_id'] = series_id
        return result
        
    except Exception as e:
        return {
            'success': False,
            'series_id': series_id,
            'error': str(e)
        }


def process_task_wrapper(args: Tuple[str, str, str]) -> Dict[str, Any]:
    """Wrapper для multiprocessing"""
    series_id, dicom_dir, output_path = args
    return process_sinoct_study(series_id, dicom_dir, output_path, verbose=False)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ГЕНЕРАЦИЯ MANIFEST
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def generate_manifest(
    config: SinoCTConfig,
    labels_csv: str = None
) -> pd.DataFrame:
    """
    Генерирует manifest.csv для обработанных файлов
    
    Args:
        config: Конфигурация SinoCT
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
        
        # Определяем колонки
        id_col = None
        label_col = None
        for col in labels_df.columns:
            if 'id' in col.lower():
                id_col = col
            if 'label' in col.lower() or 'any' in col.lower():
                label_col = col
        
        print(f"   ID колонка: {id_col}, Label колонка: {label_col}")
    
    # Создаём manifest
    rows = []
    for npy_file in npy_files:
        series_id = npy_file.stem
        
        row = {
            'image': str(npy_file),
            'series_id': series_id,
            'source': 'sinoct'
        }
        
        # Добавляем метку если есть
        if labels_df is not None and id_col and label_col:
            label_row = labels_df[labels_df[id_col].astype(str) == series_id]
            if not label_row.empty:
                label_val = label_row.iloc[0][label_col]
                # Очистка меток SinoCT: "0,1" = патология, "1,0" = норма
                if isinstance(label_val, str):
                    if label_val.strip() == "0,1":
                        row['label'] = 1
                    elif label_val.strip() == "1,0":
                        row['label'] = 0
                    else:
                        row['label'] = int(float(label_val))
                else:
                    row['label'] = int(label_val)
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
        description="SinoCT DICOM to NPY Preprocessing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Полная обработка
    python preprocess_sinoct.py
    
    # Тестовый запуск (50 серий)
    python preprocess_sinoct.py --limit 50
    
    # Сухой запуск (показать статистику)
    python preprocess_sinoct.py --dry-run
    
    # 16 воркеров
    python preprocess_sinoct.py --workers 16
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
        help='Ограничение количества серий (для тестов)'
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
🚀 SinoCT DICOM to NPY Preprocessing
{'=' * 70}
""")
    print_config()
    
    print(f"""
📁 SinoCT Configuration:
   DICOM Root:    {config.dicom_root}
   Output Dir:    {config.output_dir}
   Pattern:       {config.sinoct_pattern}
   Workers:       {args.workers}
   Limit:         {args.limit or 'None'}
{'=' * 70}
""")
    
    # Проверяем существование путей
    if not config.dicom_root.exists():
        print(f"❌ DICOM директория не найдена: {config.dicom_root}")
        sys.exit(1)
    
    # Подготавливаем задачи
    tasks = prepare_tasks(
        config,
        limit=args.limit,
        skip_existing=not args.no_skip
    )
    
    if args.dry_run:
        print("\n🔍 DRY RUN - статистика:")
        print(f"   Серий для обработки: {len(tasks)}")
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
    
    print(f"\n🚀 Начинаем обработку {len(tasks)} серий...")
    print(f"   Ожидаемое время: ~{len(tasks) * 2 / args.workers / 60:.1f} мин\n")
    
    successful = 0
    failed = []
    
    # ProcessPoolExecutor для параллельной обработки
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        # Submit all tasks
        future_to_task = {
            executor.submit(process_task_wrapper, task): task
            for task in tasks
        }
        
        # Process results with progress bar
        with tqdm(total=len(tasks), desc="Processing", unit="series") as pbar:
            for future in as_completed(future_to_task):
                result = future.result()
                
                if result['success']:
                    successful += 1
                else:
                    failed.append({
                        'series_id': result.get('series_id', 'unknown'),
                        'error': result.get('error', 'Unknown error')
                    })
                
                pbar.update(1)
                pbar.set_postfix({
                    'OK': successful,
                    'FAIL': len(failed)
                })
    
    elapsed_time = time.time() - start_time
    
    # Итоги
    print(f"""
{'=' * 70}
📊 ИТОГИ ОБРАБОТКИ SinoCT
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
            print(f"   {err['series_id']}: {err['error'][:80]}...")
    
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
   2. Объедините с RSNA manifest если нужно
   3. Обновите dataset_gatekeeper_v5.py для использования .npy файлов
   4. Запустите обучение!
""")


if __name__ == "__main__":
    main()