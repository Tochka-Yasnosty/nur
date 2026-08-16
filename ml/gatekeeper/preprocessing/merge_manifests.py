"""
Merge Manifests
===============

Объединяет manifest'ы RSNA и SinoCT в единый mega_manifest.csv

Usage:
    python merge_manifests.py --rsna /path/to/rsna/manifest.csv --sinoct /path/to/sinoct/manifest.csv --output mega_manifest.csv
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
import argparse


def merge_manifests(
    rsna_manifest: str = None,
    sinoct_manifest: str = None,
    output_path: str = None
) -> pd.DataFrame:
    """
    Объединяет manifest'ы RSNA и SinoCT
    
    Args:
        rsna_manifest: Путь к RSNA manifest.csv
        sinoct_manifest: Путь к SinoCT manifest.csv
        output_path: Путь для сохранения объединённого manifest
        
    Returns:
        DataFrame с объединённым manifest
    """
    dfs = []
    
    # Загружаем RSNA
    if rsna_manifest and Path(rsna_manifest).exists():
        df_rsna = pd.read_csv(rsna_manifest)
        print(f"📖 RSNA: {len(df_rsna)} записей")
        
        # Унифицируем колонки
        if 'study_id' in df_rsna.columns and 'image' in df_rsna.columns:
            df_rsna['id'] = df_rsna['study_id']
        df_rsna['source'] = 'rsna'
        dfs.append(df_rsna)
    
    # Загружаем SinoCT
    if sinoct_manifest and Path(sinoct_manifest).exists():
        df_sinoct = pd.read_csv(sinoct_manifest)
        print(f"📖 SinoCT: {len(df_sinoct)} записей")
        
        # Унифицируем колонки
        if 'series_id' in df_sinoct.columns and 'image' in df_sinoct.columns:
            df_sinoct['id'] = df_sinoct['series_id']
        df_sinoct['source'] = 'sinoct'
        dfs.append(df_sinoct)
    
    if not dfs:
        raise ValueError("Не найдено ни одного manifest файла")
    
    # Объединяем
    merged_df = pd.concat(dfs, ignore_index=True)
    
    # Проверяем наличие файлов
    print(f"\n🔎 Проверка {len(merged_df)} файлов...")
    existing = merged_df['image'].apply(lambda x: Path(x).exists())
    missing_count = (~existing).sum()
    
    if missing_count > 0:
        print(f"   ⚠️ Отсутствует файлов: {missing_count}")
        merged_df = merged_df[existing]
        print(f"   ✅ Оставлено: {len(merged_df)}")
    else:
        print(f"   ✅ Все файлы на месте")
    
    # Убеждаемся что label числовой
    if 'label' in merged_df.columns:
        merged_df['label'] = merged_df['label'].astype(int)
    
    # Статистика
    print(f"\n📊 Статистика:")
    print(f"   Всего: {len(merged_df)}")
    
    if 'source' in merged_df.columns:
        print(f"   По источникам:")
        for source, count in merged_df['source'].value_counts().items():
            print(f"      {source}: {count}")
    
    if 'label' in merged_df.columns:
        pos = (merged_df['label'] == 1).sum()
        neg = (merged_df['label'] == 0).sum()
        print(f"   По меткам:")
        print(f"      Патология (1): {pos} ({pos/len(merged_df)*100:.1f}%)")
        print(f"      Норма (0): {neg} ({neg/len(merged_df)*100:.1f}%)")
    
    # Сохраняем
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        merged_df.to_csv(output_path, index=False)
        print(f"\n💾 Сохранено в: {output_path}")
    
    return merged_df


def main():
    parser = argparse.ArgumentParser(
        description="Объединение manifest'ов RSNA и SinoCT"
    )
    
    parser.add_argument(
        '--rsna', '-r',
        type=str,
        default=None,
        help='Путь к RSNA manifest.csv'
    )
    
    parser.add_argument(
        '--sinoct', '-s',
        type=str,
        default=None,
        help='Путь к SinoCT manifest.csv'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='mega_manifest_npy.csv',
        help='Путь для сохранения объединённого manifest'
    )
    
    args = parser.parse_args()
    
    print(f"""
{'=' * 60}
📋 MERGE MANIFESTS
{'=' * 60}
RSNA manifest:   {args.rsna or 'Не указан'}
SinoCT manifest: {args.sinoct or 'Не указан'}
Output:          {args.output}
{'=' * 60}
""")
    
    merge_manifests(args.rsna, args.sinoct, args.output)
    
    print(f"\n✅ Готово!")


if __name__ == "__main__":
    main()