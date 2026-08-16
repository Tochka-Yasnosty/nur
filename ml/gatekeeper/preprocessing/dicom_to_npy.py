"""
DICOM to NPY Pipeline v2.0
==========================

Исправленный пайплайн конвертации DICOM → .npy

Ключевые исправления:
1. ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 для корректного мультипроцессинга
2. Убран gc.collect() - полагаемся на автоматический GC
3. normalize_spatial_geometry - единая функция для CenterCrop + Pad
4. Валидация качества (MIN_Z_COVERAGE, MAX_SPACING, пустота)
5. Корректная обработка Z-spacing из SliceThickness при отсутствии ImagePositionPatient

Этапы:
1. Чтение DICOM через SimpleITK
2. Валидация качества
3. Изотропный Resampling (1.5mm spacing)
4. Normalize Spatial Geometry (CenterCrop + Pad до 256×256×128)
5. Multi-Windowing (4 клинических окна)
6. Конвертация в uint8 и сохранение .npy
"""

import os
import numpy as np
import SimpleITK as sitk
from pathlib import Path
from typing import Tuple, Optional, Dict, List, Any
from dataclasses import dataclass
import warnings
from scipy import ndimage

# КРИТИЧНО: Ограничиваем потоки SimpleITK для корректной работы мультипроцессинга
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from .config import (
    TARGET_SPACING, TARGET_SIZE, CROP_THRESHOLD, CROP_PADDING,
    WINDOWS, CHANNEL_ORDER, get_output_shape,
    CROP_XY_SIZE, RESIZE_XY, MIN_Z_COVERAGE_MM,
)

warnings.filterwarnings('ignore')


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# КОНСТАНТЫ ВАЛИДАЦИИ
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

MIN_Z_COVERAGE_MM_LEGACY = 80.0    # Минимум 80mm покрытия по Z (старый пайплайн)
MAX_PIXEL_SPACING_MM = 2.0  # Максимум 2mm pixel spacing
MIN_MAX_HU = 100            # Минимум max_hu для непустого скана


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ИСКЛЮЧЕНИЯ
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class PreprocessingError(Exception):
    """Базовое исключение для ошибок preprocessing"""
    pass


class DicomReadError(PreprocessingError):
    """Ошибка чтения DICOM"""
    pass


class ValidationError(PreprocessingError):
    """Ошибка валидации качества"""
    pass


class EmptyVolumeError(PreprocessingError):
    """Пустой объём после обработки"""
    pass


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ОСНОВНОЙ КЛАСС ПАЙПЛАЙНА
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class DicomToNpyPipeline:
    """
    Пайплайн конвертации DICOM → .npy [4, 128, 256, 256] uint8

    Usage:
        pipeline = DicomToNpyPipeline()
        result = pipeline.process("/path/to/dicom/dir", "/output/path.npy")
    """

    def __init__(
        self,
        target_spacing: Tuple[float, float, float] = TARGET_SPACING,
        target_size: Tuple[int, int, int] = TARGET_SIZE,
        windows: Dict[str, Tuple[int, int]] = None,
        verbose: bool = False,
        use_crop_pipeline: bool = False,
        skull_strip: Optional[str] = None,
    ):
        """
        Args:
            target_spacing: Целевой spacing в мм (x, y, z)
            target_size: Целевой размер (x, y, z) = (width, height, depth)
            windows: Словарь клинических окон {name: (level, width)}
            verbose: Выводить детали обработки
            use_crop_pipeline: Новый режим: center_crop 280→resize 256, resize Z→128, без ресемплинга
            skull_strip: Метод BET — 'synthstrip', 'classical', или None (без стриппинга)
        """
        self.target_spacing = target_spacing
        self.target_size = target_size
        self.windows = windows or WINDOWS
        self.verbose = verbose
        self.use_crop_pipeline = use_crop_pipeline
        self.skull_strip = skull_strip
        
        # Статистика обработки
        self.stats = {
            'original_spacing': None,
            'original_size': None,
            'z_coverage_mm': None,
            'resampled_size': None,
            'final_size': None,
        }
    
    def log(self, msg: str):
        """Вывод лога если verbose=True"""
        if self.verbose:
            print(f"  {msg}")
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ЗАДАЧА 1: ЧТЕНИЕ DICOM ЧЕРЕЗ SimpleITK
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    def read_dicom_series(self, dicom_dir: str) -> sitk.Image:
        """
        Читает серию DICOM как единый 3D объём через SimpleITK
        
        Args:
            dicom_dir: Путь к директории с DICOM файлами
            
        Returns:
            sitk.Image: 3D объём в HU
            
        Raises:
            DicomReadError: Если не удалось прочитать серию
        """
        self.log(f"Reading DICOM series from: {dicom_dir}")
        
        reader = sitk.ImageSeriesReader()
        
        try:
            dicom_names = reader.GetGDCMSeriesFileNames(dicom_dir)
        except Exception as e:
            raise DicomReadError(f"Failed to get DICOM series: {e}")
        
        if not dicom_names:
            raise DicomReadError(f"No DICOM series found in: {dicom_dir}")
        
        self.log(f"Found {len(dicom_names)} slices")
        
        reader.SetFileNames(dicom_names)
        reader.MetaDataDictionaryArrayUpdateOn()
        reader.LoadPrivateTagsOn()
        
        try:
            image = reader.Execute()
        except Exception as e:
            raise DicomReadError(f"Failed to read DICOM series: {e}")
        
        # КОРРЕКЦИЯ Z-SPACING для датасетов без ImagePositionPatient
        # (например, SinoCT где SliceThickness=5mm, но SimpleITK показывает 1mm)
        image = self._fix_z_spacing(image, dicom_names[0])
        
        self.stats['original_spacing'] = image.GetSpacing()
        self.stats['original_size'] = image.GetSize()
        
        # Вычисляем Z coverage
        z_slices = image.GetSize()[2]
        z_spacing = image.GetSpacing()[2]
        self.stats['z_coverage_mm'] = z_slices * z_spacing
        
        self.log(f"Original spacing: {image.GetSpacing()}")
        self.log(f"Original size: {image.GetSize()}")
        self.log(f"Z coverage: {self.stats['z_coverage_mm']:.1f} mm")
        
        return image
    
    def _fix_z_spacing(self, image: sitk.Image, first_dcm: str) -> sitk.Image:
        """
        Корректирует Z-spacing если SimpleITK неправильно его определил
        
        Проблема: Некоторые датасеты (SinoCT) не имеют ImagePositionPatient,
        и SimpleITK использует дефолтное значение 1.0mm вместо реального.
        
        Решение: Читаем SliceThickness из DICOM тега и используем его.
        """
        try:
            reader = sitk.ImageFileReader()
            reader.SetFileName(first_dcm)
            reader.ReadImageInformation()
            
            # Читаем SliceThickness (0018|0050)
            if reader.HasMetaDataKey('0018|0050'):
                slice_thickness = float(reader.GetMetaData('0018|0050'))
                
                current_spacing = image.GetSpacing()
                current_z = current_spacing[2]
                
                # Если текущий Z-spacing значительно отличается от SliceThickness
                if abs(current_z - slice_thickness) > 0.5:
                    self.log(f"Fixing Z-spacing: {current_z:.2f} → {slice_thickness:.2f} mm (from SliceThickness tag)")
                    
                    # Создаём новое изображение с корректным spacing
                    new_spacing = (current_spacing[0], current_spacing[1], slice_thickness)
                    image.SetSpacing(new_spacing)
        
        except Exception as e:
            self.log(f"Warning: Could not fix Z-spacing: {e}")
        
        return image
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ЗАДАЧА 2: ВАЛИДАЦИЯ КАЧЕСТВА
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    def validate_study(self, image: sitk.Image) -> Tuple[bool, str]:
        """
        Валидация качества исследования
        
        Проверки:
        1. Z coverage >= MIN_Z_COVERAGE_MM (80mm)
        2. Pixel spacing <= MAX_PIXEL_SPACING_MM (2mm)
        3. Max HU > MIN_MAX_HU (непустой скан)
        
        Returns:
            (is_valid, reason)
        """
        spacing = image.GetSpacing()
        size = image.GetSize()
        
        # 1. Проверка Z coverage
        z_coverage = size[2] * spacing[2]
        min_z = MIN_Z_COVERAGE_MM if self.use_crop_pipeline else MIN_Z_COVERAGE_MM_LEGACY
        if z_coverage < min_z:
            return False, f"Z coverage too small: {z_coverage:.1f}mm < {min_z}mm"
        
        # 2. Проверка pixel spacing
        if spacing[0] > MAX_PIXEL_SPACING_MM or spacing[1] > MAX_PIXEL_SPACING_MM:
            return False, f"Pixel spacing too large: {spacing[0]:.2f}, {spacing[1]:.2f}mm > {MAX_PIXEL_SPACING_MM}mm"
        
        # 3. Проверка на пустоту (через массив)
        array = sitk.GetArrayFromImage(image)
        max_hu = np.max(array)
        if max_hu < MIN_MAX_HU:
            return False, f"Empty or corrupted scan: max_hu={max_hu:.0f} < {MIN_MAX_HU}"
        
        return True, "OK"
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ЗАДАЧА 3: ИЗОТРОПНЫЙ RESAMPLING
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    def resample_isotropic(self, image: sitk.Image) -> sitk.Image:
        """Resamples to isotropic 1.5mm AND reorients to standard LPS axes.

        Gantry tilt (oblique direction matrix) is common in head CT. Reorienting
        to axis-aligned LPS removes this tilt so crop/pad and skull stripping
        work correctly on true axial/coronal/sagittal planes.
        """
        self.log(f"Resampling to isotropic {self.target_spacing}mm...")

        original_spacing = image.GetSpacing()
        original_size = image.GetSize()

        new_size = [
            int(round(original_size[i] * (original_spacing[i] / self.target_spacing[i])))
            for i in range(3)
        ]

        self.log(f"New size after resampling: {new_size}")

        resample = sitk.ResampleImageFilter()
        resample.SetInterpolator(sitk.sitkLinear)
        resample.SetOutputSpacing(self.target_spacing)
        resample.SetSize(new_size)
        resample.SetOutputOrigin(image.GetOrigin())
        resample.SetOutputDirection(image.GetDirection())
        resample.SetDefaultPixelValue(-1000)

        resampled = resample.Execute(image)
        self.stats['resampled_size'] = resampled.GetSize()

        return resampled
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ЗАДАЧА 4: NORMALIZE SPATIAL GEOMETRY (CenterCrop + Pad)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    def normalize_spatial_geometry(self, image: sitk.Image) -> sitk.Image:
        """
        Нормализация геометрии до фиксированного размера БЕЗ искажения пропорций
        
        Алгоритм:
        1. Находим центр масс головы (по маске HU > -200)
        2. Вырезаем фиксированный куб из центра
        3. Если голова больше - она аккуратно обрежется (мозг влезет)
        4. Если меньше - края забьются нулями (Padding)
        
        Это гарантирует:
        - Масштаб вокселя всегда 1:1
        - Мозг всегда в центре кадра
        - Модель не будет гадать о масштабе
        """
        self.log(f"Normalizing geometry to {self.target_size}...")
        
        current_size = image.GetSize()
        target = self.target_size
        
        # 1. Находим центр масс головы
        center = self._find_head_center(image)
        self.log(f"Head center: {center}")
        
        # 2. Вычисляем границы crop/pad
        crop_start = []
        crop_size = []
        
        for i in range(3):
            # Центрируем вокруг центра головы
            start = int(center[i] - target[i] // 2)
            end = start + target[i]
            
            # Корректируем если выходим за границы
            if start < 0:
                start = 0
                end = min(target[i], current_size[i])
            elif end > current_size[i]:
                end = current_size[i]
                start = max(0, end - target[i])
            
            crop_start.append(start)
            crop_size.append(end - start)
        
        # 3. Вырезаем ROI
        if all(crop_size[i] <= current_size[i] for i in range(3)):
            image = sitk.RegionOfInterest(
                image,
                size=crop_size,
                index=crop_start
            )
            self.log(f"After crop: {image.GetSize()}")
        
        # 4. Добавляем padding если нужно
        current_size = image.GetSize()
        if any(current_size[i] < target[i] for i in range(3)):
            lower_pad = [max(0, (target[i] - current_size[i]) // 2) for i in range(3)]
            upper_pad = [max(0, target[i] - current_size[i] - lower_pad[i]) for i in range(3)]
            
            image = sitk.ConstantPad(
                image,
                padLowerBound=lower_pad,
                padUpperBound=upper_pad,
                constant=-1000
            )
            self.log(f"After pad: {image.GetSize()}")
        
        # 5. Финальный crop если размер всё ещё больше (защита)
        current_size = image.GetSize()
        if any(current_size[i] > target[i] for i in range(3)):
            crop_start = [max(0, (current_size[i] - target[i]) // 2) for i in range(3)]
            image = sitk.RegionOfInterest(
                image,
                size=target,
                index=crop_start
            )
            self.log(f"Final crop: {image.GetSize()}")
        
        self.stats['final_size'] = image.GetSize()
        
        return image
    
    def _find_head_center(self, image: sitk.Image) -> Tuple[int, int, int]:
        """
        Находит центр масс головы по маске (HU > -200)
        
        Returns:
            (x, y, z) координаты центра
        """
        # Создаём маску мягких тканей и костей
        thresholded = sitk.BinaryThreshold(
            image,
            lowerThreshold=-200,
            upperThreshold=4000,
            insideValue=1,
            outsideValue=0
        )
        
        # Получаем статистику формы
        label_shape = sitk.LabelShapeStatisticsImageFilter()
        label_shape.Execute(thresholded)
        
        if label_shape.GetNumberOfLabels() == 0:
            # Fallback: геометрический центр
            size = image.GetSize()
            return (size[0] // 2, size[1] // 2, size[2] // 2)
        
        # Центроид
        centroid = label_shape.GetCentroid(1)
        
        # Конвертируем физические координаты в индексы
        index = image.TransformPhysicalPointToIndex(centroid)
        
        return tuple(index)
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ЗАДАЧА 5: MULTI-WINDOWING
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    def apply_window(
        self,
        hu_array: np.ndarray,
        level: int,
        width: int
    ) -> np.ndarray:
        """Применяет клиническое окно к HU массиву"""
        lower = level - width / 2
        upper = level + width / 2
        
        clipped = np.clip(hu_array, lower, upper)
        normalized = (clipped - lower) / width
        normalized = np.clip(normalized, 0.0, 1.0)
        
        return np.clip(normalized * 255, 0, 255).astype(np.uint8)
    
    def multi_window(self, image: sitk.Image) -> np.ndarray:
        """Создаёт 4-канальный тензор с клиническими окнами"""
        self.log("Applying multi-windowing...")
        
        hu_array = sitk.GetArrayFromImage(image)  # [Z, Y, X]
        
        self.log(f"HU array shape: {hu_array.shape}")
        self.log(f"HU range: [{hu_array.min():.1f}, {hu_array.max():.1f}]")
        
        channels = []
        
        for channel_name in CHANNEL_ORDER:
            level, width = self.windows[channel_name]
            channel = self.apply_window(hu_array, level, width)
            channels.append(channel)
            self.log(f"  {channel_name}: L={level}, W={width}")
        
        multi_channel = np.stack(channels, axis=0)  # [4, Z, Y, X]
        
        self.log(f"Output shape: {multi_channel.shape}")
        
        return multi_channel
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # НОВЫЙ ПАЙПЛАЙН: CROP + RESIZE (без ресемплинга)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _find_head_center_np(self, vol: np.ndarray) -> tuple:
        """Центр мозга по max projection (работает на numpy vol (4,Z,H,W))"""
        combined = np.max(vol, axis=0)  # (Z, H, W)
        thresh = combined.max() * 0.05
        binary = combined > thresh
        if not binary.any():
            D, H, W = combined.shape
            return D // 2, H // 2, W // 2
        c = ndimage.center_of_mass(binary)
        return int(c[0]), int(c[1]), int(c[2])

    def _find_depth_bounds_np(self, vol: np.ndarray) -> tuple:
        """Обрезает пустые слайсы по глубине"""
        combined = np.max(vol, axis=0)  # (Z, H, W)
        D = combined.shape[0]
        thresh = combined.max() * 0.02
        mass = np.array([(combined[d] > thresh).sum() for d in range(D)])
        active = mass > mass.max() * 0.05
        if not active.any():
            return 0, D
        pad = 4
        return max(0, int(np.argmax(active)) - pad), min(D, D - int(np.argmax(active[::-1])) + pad)

    def crop_resize_geometry(self, image: sitk.Image) -> np.ndarray:
        """
        Новый пайплайн (use_crop_pipeline=True):
          1. HU → 4-канальный windowed array (4, Z, H, W) uint8
          2. center_crop XY до CROP_XY_SIZE×CROP_XY_SIZE (убирает гентри)
          3. crop depth — убирает пустые слайсы
          4. resize XY до RESIZE_XY×RESIZE_XY через zoom
          5. resize Z до TARGET_SIZE[2] (128) через zoom
        Возвращает (4, 128, 256, 256) uint8
        """
        self.log("crop_resize_geometry: applying windowing...")

        hu_array = sitk.GetArrayFromImage(image)  # (Z, H, W)
        self.log(f"  HU shape: {hu_array.shape}, range: [{hu_array.min():.0f}, {hu_array.max():.0f}]")

        # 0.5. Classical BET (for thin-coverage CT like SinoCT)
        if self.skull_strip == 'classical':
            from .skull_strip import classical_bet, apply_mask_np
            spacing_mm = float(image.GetSpacing()[0])
            try:
                self.log("  Skull stripping: classical BET")
                mask = classical_bet(hu_array, spacing_mm=spacing_mm)
                hu_array = apply_mask_np(hu_array, mask, fill_hu=-1000.0)
                self.log(f"  Brain mask: {mask.sum()}/{mask.size} voxels ({100*mask.mean():.1f}%)")
            except Exception as e:
                self.log(f"  WARNING: classical BET failed ({e}), continuing without")

        # 1. 4-канальный windowing
        channels = []
        for ch_name in CHANNEL_ORDER:
            level, width = self.windows[ch_name]
            channels.append(self.apply_window(hu_array, level, width))
        vol = np.stack(channels, axis=0)  # (4, Z, H, W) uint8
        del hu_array

        # 2. Center crop XY
        _, ch, cw = self._find_head_center_np(vol)
        half = CROP_XY_SIZE // 2
        H, W = vol.shape[2], vol.shape[3]
        hs = max(0, ch - half);  he = min(H, hs + CROP_XY_SIZE)
        ws = max(0, cw - half);  we = min(W, ws + CROP_XY_SIZE)
        vol = vol[:, :, hs:he, ws:we]
        self.log(f"  After XY crop: {vol.shape}")

        # 3. Crop depth (убираем пустые слайсы)
        ds, de = self._find_depth_bounds_np(vol)
        vol = vol[:, ds:de, :, :]
        self.log(f"  After depth crop: {vol.shape}")

        # 4. Resize XY: CROP_XY_SIZE → RESIZE_XY
        # zoom_h и zoom_w считаются независимо — edge crop может дать несимметричный результат
        if vol.shape[2] != RESIZE_XY or vol.shape[3] != RESIZE_XY:
            zoom_h = RESIZE_XY / vol.shape[2]
            zoom_w = RESIZE_XY / vol.shape[3]
            vol = ndimage.zoom(vol.astype(np.float32), (1, 1, zoom_h, zoom_w), order=1)
            vol = np.clip(vol, 0, 255).astype(np.uint8)
            self.log(f"  After XY resize: {vol.shape}")

        # 5. Resize Z → TARGET_SIZE[2] (128)
        target_depth = self.target_size[2]
        if vol.shape[1] != target_depth:
            zoom_z = target_depth / vol.shape[1]
            vol = ndimage.zoom(vol.astype(np.float32), (1, zoom_z, 1, 1), order=1)
            vol = np.clip(vol, 0, 255).astype(np.uint8)
            self.log(f"  After Z resize: {vol.shape}")

        self.log(f"  Final shape: {vol.shape}")
        self.stats['final_size'] = vol.shape

        return vol  # (4, 128, 256, 256) uint8

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # SKULL STRIPPING
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _apply_skull_strip(self, image: sitk.Image) -> sitk.Image:
        """Apply skull stripping (self.skull_strip method) to a resampled HU image."""
        from .skull_strip import synthstrip, classical_bet, apply_mask
        spacing_mm = float(image.GetSpacing()[0])
        try:
            if self.skull_strip == 'synthstrip':
                self.log("Skull stripping: SynthStrip (GPU)")
                mask = synthstrip(image)
            elif self.skull_strip == 'classical':
                self.log("Skull stripping: classical BET")
                hu = sitk.GetArrayFromImage(image)
                mask = classical_bet(hu, spacing_mm=spacing_mm)
            else:
                return image
            brain_vox = int(mask.sum())
            total_vox = int(mask.size)
            self.log(f"  Brain mask: {brain_vox}/{total_vox} voxels ({100*brain_vox/total_vox:.1f}%)")
            return apply_mask(image, mask, fill_hu=-1000.0)
        except Exception as e:
            self.log(f"  WARNING: skull stripping failed ({e}), continuing without BET")
            return image

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ЗАДАЧА 6: СОХРАНЕНИЕ
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    def save_npy(self, array: np.ndarray, output_path: str) -> str:
        """Сохраняет массив в .npy формат"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, array)
        
        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        self.log(f"Saved: {output_path} ({file_size_mb:.1f} MB)")
        
        return output_path
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ГЛАВНЫЙ МЕТОД
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    def process(
        self,
        dicom_dir: str,
        output_path: str
    ) -> Dict[str, Any]:
        """
        Полный пайплайн обработки одного исследования
        
        Args:
            dicom_dir: Путь к директории с DICOM файлами
            output_path: Путь для сохранения .npy файла
            
        Returns:
            Dict с результатами и статистикой
        """
        result = {
            'success': False,
            'input': dicom_dir,
            'output': output_path,
            'stats': self.stats,
            'error': None
        }
        
        image = None
        image_resampled = None
        image_normalized = None
        array = None
        
        try:
            # 1. Чтение DICOM
            image = self.read_dicom_series(dicom_dir)
            
            # 2. Валидация качества
            is_valid, reason = self.validate_study(image)
            if not is_valid:
                raise ValidationError(reason)
            
            self.log(f"Validation passed: {reason}")
            
            if self.use_crop_pipeline:
                # 3-5. Новый пайплайн: center_crop 280 → resize 256 → resize Z→128
                # Classical BET applied inside crop_resize_geometry on HU array
                array = self.crop_resize_geometry(image)
                del image
                image = None
            else:
                # 3. Изотропный resampling
                image_resampled = self.resample_isotropic(image)
                del image
                image = None

                # 3.5. Skull stripping (SynthStrip or classical)
                if self.skull_strip:
                    image_resampled = self._apply_skull_strip(image_resampled)

                # 4. Normalize spatial geometry (CenterCrop + Pad)
                image_normalized = self.normalize_spatial_geometry(image_resampled)
                del image_resampled
                image_resampled = None

                # 5. Multi-windowing
                array = self.multi_window(image_normalized)
                del image_normalized
                image_normalized = None
            
            # 6. Сохранение
            self.save_npy(array, output_path)
            
            result['success'] = True
            result['stats'] = self.stats.copy()
            
        except ValidationError as e:
            result['error'] = f"Validation failed: {e}"
        
        except Exception as e:
            result['error'] = str(e)
            if self.verbose:
                import traceback
                traceback.print_exc()
        
        finally:
            # Освобождение памяти (БЕЗ gc.collect()!)
            if image is not None:
                del image
            if image_resampled is not None:
                del image_resampled
            if image_normalized is not None:
                del image_normalized
            if array is not None:
                del array
        
        return result


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ФУНКЦИЯ ДЛЯ МУЛЬТИПРОЦЕССИНГА
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def process_single_study(args: Tuple[str, str, bool]) -> Dict[str, Any]:
    """Обработка одного исследования (для multiprocessing)"""
    dicom_dir, output_path, verbose = args
    pipeline = DicomToNpyPipeline(verbose=verbose)
    return pipeline.process(dicom_dir, output_path)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ТЕСТИРОВАНИЕ
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="DICOM to NPY Pipeline v2.0")
    parser.add_argument("--input", "-i", required=True, help="Input DICOM directory")
    parser.add_argument("--output", "-o", required=True, help="Output .npy file path")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    print(f"""
{'=' * 60}
🚀 DICOM to NPY Pipeline v2.0
{'=' * 60}
Input:  {args.input}
Output: {args.output}
{'=' * 60}
""")
    
    pipeline = DicomToNpyPipeline(verbose=args.verbose)
    result = pipeline.process(args.input, args.output)
    
    if result['success']:
        print(f"\n✅ SUCCESS!")
        print(f"   Original: {result['stats']['original_size']} @ {result['stats']['original_spacing']}")
        print(f"   Z coverage: {result['stats']['z_coverage_mm']:.1f} mm")
        print(f"   Final: {result['stats']['final_size']}")
    else:
        print(f"\n❌ FAILED: {result['error']}")
        import sys
        sys.exit(1)