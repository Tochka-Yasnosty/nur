"""
Configuration for CT Preprocessing Pipeline
============================================

Параметры для конвертации DICOM → .npy
"""

from dataclasses import dataclass, field
from typing import Tuple, Dict, List
from pathlib import Path

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# КОНСТАНТЫ ПАЙПЛАЙНА
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Изотропный spacing (мм) - критично для геометрической точности
TARGET_SPACING: Tuple[float, float, float] = (1.5, 1.5, 1.5)

# Финальный размер тензора (X, Y, Z) = (Width, Height, Depth)
TARGET_SIZE: Tuple[int, int, int] = (256, 256, 128)

# Порог для Smart Crop (HU) - убираем воздух и стол томографа
CROP_THRESHOLD: int = -200

# Padding вокруг Bounding Box (воксели)
CROP_PADDING: int = 5

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CROP PIPELINE (режим без ресемплинга)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# XY crop вокруг центра мозга (пиксели, до resize)
# 280px × 0.488mm = 136mm — убирает гентри, мозг помещается целиком
CROP_XY_SIZE: int = 280

# Целевой XY после crop (пиксели)
# 280 → 256: 8% downscale, потеря разрешения минимальна
RESIZE_XY: int = 256

# Минимальное Z-покрытие для crop pipeline (мм)
# Нативная глубина RSNA/SinoCT: 32-40mm — снижаем с 80mm
MIN_Z_COVERAGE_MM: float = 20.0

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# КЛИНИЧЕСКИЕ ОКНА (Multi-Windowing)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Формат: (Level, Width) в HU
# Level - центр окна, Width - ширина окна
WINDOWS: Dict[str, Tuple[int, int]] = {
    # Channel 0: Brain Window - общий анатомический контекст
    # Оптимален для паренхимы мозга, желудочков, CSF
    'brain': (50, 140),
    
    # Channel 1: Acute Blood Window - "Red Alert" для свежей крови
    # Высокая чувствительность для острых гематом (50-100 HU)
    'blood': (70, 60),
    
    # Channel 2: Stroke Window - ишемия и хронические SDH
    # Максимальный контраст для тканей 10-50 HU
    'stroke': (30, 40),
    
    # Channel 3: Bone Window - кости, металл, инородные тела
    # Широкое окно для плотных структур
    'bone': (1600, 2800),
}

# Порядок каналов в выходном тензоре
CHANNEL_ORDER: List[str] = ['brain', 'blood', 'stroke', 'bone']


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# КОНФИГУРАЦИЯ ДАТАСЕТОВ
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class DatasetConfig:
    """Конфигурация для конкретного датасета"""
    name: str
    dicom_root: Path
    output_dir: Path
    manifest_path: Path
    num_workers: int = 16
    
    # RSNA-specific: путь к CSV с маппингом файлов
    rsna_map_csv: Path = None
    
    # SinoCT-specific: паттерн поиска DICOM
    sinoct_pattern: str = "reconstructed_image"


@dataclass
class RSNAConfig(DatasetConfig):
    """Конфигурация RSNA датасета"""
    name: str = "RSNA"
    dicom_root: Path = Path("/data/rsna/stage_2_train")
    output_dir: Path = Path("/data/rsna_npy")
    manifest_path: Path = Path("/data/rsna_npy/manifest.csv")
    rsna_map_csv: Path = Path("/workspace/clearbrain_ct/ml/gatekeeper/dataset_review/rsna_study_map.csv")
    num_workers: int = 28  # Ryzen 9950X: 32T - 4 для системы


@dataclass  
class SinoCTConfig(DatasetConfig):
    """Конфигурация SinoCT датасета"""
    name: str = "SinoCT"
    dicom_root: Path = Path("/data/sinoct")
    output_dir: Path = Path("/data/sinoct_npy")
    manifest_path: Path = Path("/data/sinoct_npy/manifest.csv")
    num_workers: int = 28  # Ryzen 9950X: 32T - 4 для системы
    sinoct_pattern: str = "reconstructed_image"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# УТИЛИТЫ
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def get_output_shape() -> Tuple[int, int, int, int]:
    """
    Возвращает форму выходного тензора
    
    Returns:
        (C, Z, Y, X) = (4, 128, 256, 256)
    """
    return (len(CHANNEL_ORDER), TARGET_SIZE[2], TARGET_SIZE[1], TARGET_SIZE[0])


def get_output_size_mb() -> float:
    """
    Возвращает размер одного .npy файла в MB
    
    uint8: 1 байт на элемент
    """
    shape = get_output_shape()
    num_elements = 1
    for dim in shape:
        num_elements *= dim
    return num_elements / (1024 * 1024)  # MB


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ПЕЧАТЬ КОНФИГУРАЦИИ
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def print_config():
    """Выводит текущую конфигурацию"""
    print(f"""
{'=' * 60}
📋 PREPROCESSING CONFIGURATION
{'=' * 60}
Target Spacing:    {TARGET_SPACING} mm
Target Size:       {TARGET_SIZE} (X, Y, Z)
Output Shape:      {get_output_shape()} (C, Z, Y, X)
File Size:         {get_output_size_mb():.1f} MB per study

🔪 Smart Crop:
   Threshold:      HU > {CROP_THRESHOLD}
   Padding:        {CROP_PADDING} voxels

🪟 Clinical Windows:
   Ch0 Brain:      L={WINDOWS['brain'][0]}, W={WINDOWS['brain'][1]}
   Ch1 Blood:      L={WINDOWS['blood'][0]}, W={WINDOWS['blood'][1]}
   Ch2 Stroke:     L={WINDOWS['stroke'][0]}, W={WINDOWS['stroke'][1]}
   Ch3 Bone:       L={WINDOWS['bone'][0]}, W={WINDOWS['bone'][1]}
{'=' * 60}
""")


if __name__ == "__main__":
    print_config()
    
    # Пример конфигураций
    rsna_cfg = RSNAConfig()
    sinoct_cfg = SinoCTConfig()
    
    print(f"\n📁 RSNA Config:")
    print(f"   DICOM: {rsna_cfg.dicom_root}")
    print(f"   Output: {rsna_cfg.output_dir}")
    
    print(f"\n📁 SinoCT Config:")
    print(f"   DICOM: {sinoct_cfg.dicom_root}")
    print(f"   Output: {sinoct_cfg.output_dir}")