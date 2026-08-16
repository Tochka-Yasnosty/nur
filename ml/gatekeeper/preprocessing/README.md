# CT Preprocessing Pipeline

Конвертация DICOM → .npy тензоры для обучения 3D CNN.

## 📋 Описание

Пайплайн преобразует сырые DICOM файлы в оптимизированные `.npy` тензоры формата `[4, 128, 256, 256] uint8`.

### Этапы обработки:

1. **Чтение DICOM через SimpleITK** — автоматическая сортировка по физическим координатам
2. **Изотропный Resampling (1.5mm)** — корректная геометрия для всех датасетов
3. **Smart Crop** — удаление стола томографа и воздуха
4. **Resize (256×256×128)** — фиксированный размер для батчинга
5. **Multi-Windowing** — 4 клинических окна в uint8
6. **Сохранение .npy** — быстрый mmap-доступ

## 🚀 Быстрый старт

### 1. Установка зависимостей

```bash
uv sync
```

### 2. Обработка RSNA

```bash
# Тестовый запуск (100 исследований)
python -m ml.gatekeeper.preprocessing.preprocess_rsna --limit 100 --dry-run

# Полная обработка
python -m ml.gatekeeper.preprocessing.preprocess_rsna --workers 20
```

### 3. Обработка SinoCT

```bash
# Тестовый запуск
python -m ml.gatekeeper.preprocessing.preprocess_sinoct --limit 50 --dry-run

# Полная обработка
python -m ml.gatekeeper.preprocessing.preprocess_sinoct --workers 20
```

### 4. Объединение manifest'ов

```bash
python -m ml.gatekeeper.preprocessing.merge_manifests \
    --rsna /data/rsna_npy/manifest.csv \
    --sinoct /data/sinoct_npy/manifest.csv \
    --output ml/dataset_review/mega_manifest_npy.csv
```

## 📁 Структура модуля

```
ml/preprocessing/
├── __init__.py           # Экспорт DicomToNpyPipeline
├── config.py             # Конфигурация (пути, параметры)
├── dicom_to_npy.py       # Основной пайплайн
├── preprocess_rsna.py    # Entry point для RSNA
├── preprocess_sinoct.py  # Entry point для SinoCT
├── merge_manifests.py    # Объединение manifest'ов
├── dataset_npy.py        # Dataset класс для .npy
└── README.md             # Документация
```

## ⚙️ Конфигурация

### Параметры пайплайна (`config.py`):

| Параметр | Значение | Описание |
|----------|----------|----------|
| `TARGET_SPACING` | (1.5, 1.5, 1.5) mm | Изотропный воксель |
| `TARGET_SIZE` | (256, 256, 128) | Финальный размер (X, Y, Z) |
| `CROP_THRESHOLD` | -200 HU | Порог для smart crop |
| `CROP_PADDING` | 5 voxels | Отступ вокруг BBox |

### Клинические окна:

| Канал | Название | Level | Width | Назначение |
|-------|----------|-------|-------|------------|
| Ch0 | Brain | 50 | 140 | Анатомический контекст |
| Ch1 | Blood | 70 | 60 | Острые кровоизлияния |
| Ch2 | Stroke | 30 | 40 | Ишемия, хронические SDH |
| Ch3 | Bone | 1600 | 2800 | Кости, инородные тела |

## 📊 Результаты

| Метрика | До (NIfTI) | После (.npy) |
|---------|------------|--------------|
| Размер файла | ~60-80 MB | ~33 MB |
| Загрузка батча | ~1.8s | ~50ms |
| CPU load | 100% | ~10% |
| Геометрия | Искажена | Корректна |

## 🔧 Использование Dataset

```python
from ml.gatekeeper.preprocessing.dataset_npy import get_dataloaders

train_loader, val_loader = get_dataloaders(
    csv_path="mega_manifest_npy.csv",
    batch_size=8,
    num_workers=8
)

for batch in train_loader:
    images = batch['image']  # [B, 4, 128, 256, 256] float32
    labels = batch['label']  # [B] float32
    # ...
```

## 📝 Формат выходных данных

### .npy файл:
- **Форма**: `[4, 128, 256, 256]`
- **Тип**: `uint8`
- **Размер**: 33.5 MB

### manifest.csv:
```csv
image,label,source,id
/path/to/study.npy,1,rsna,ID_123
/path/to/series.npy,0,sinoct,series_456
```

## ⚠️ Требования

- Python 3.12+
- SimpleITK >= 2.4.0
- NumPy, Pandas, PyTorch
- 128GB RAM рекомендуется для мультипроцессинга
- ~2TB дискового пространства для полного датасета

## 🐛 Устранение неполадок

### Ошибка: "No DICOM series found"
- Проверьте путь к DICOM файлам
- Убедитесь, что файлы не повреждены

### Медленная обработка RSNA
- RSNA хранит 750k файлов в одной директории
- Используйте `--workers 20` для параллелизации
- Временные симлинки создаются для каждого исследования

### Ошибка: "SimpleITK not found"
```bash
uv add SimpleITK