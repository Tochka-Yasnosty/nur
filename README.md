# Нур · ClearBrain CT Research

**Татарское название: Нур — «луч».**  
Проект компании [«Точка Ясности»](https://github.com/Tochka-Yasnosty).

Название отсылает к лучевой диагностике и исследовательскому КТ-направлению. Значение слова сверено по [татарско-русскому словарю](https://www.rodon.org/other/trs.htm).

Публичный исследовательский пайплайн анализа нативных КТ головного мозга: контроль качества, классификация кровоизлияний и API-прототип.

## Статус и место в проектах компании

Исследовательский прототип. Внутренняя рабочая ветка проекта ведётся отдельно; этот репозиторий предназначен для воспроизводимых экспериментов и демонстрации API на синтетических данных. Ограничения моделей и результаты экспериментов приведены ниже.

## Репозиторий

- Имя репозитория: `nur` (Нур).
- Предыдущее имя в организации: `clearbrain-ct-research`.
- Текущий адрес: https://github.com/Tochka-Yasnosty/nur
- Прежнее имя: `qamaletdinov/clearbrain-ct`. История Git сохранена при переносе.
- Кодовое название используется для внутреннего обозначения проекта; имя пакета и команды запуска определяются технической документацией ниже.

## Техническая документация

Исследовательский ML-проект для анализа нативных КТ головного мозга. В репозитории
показаны подготовка 3D-данных, quality gate, мультилейбл-классификация типов
внутричерепных кровоизлияний, объяснимость, оценка объёма и FastAPI-контракт.

> Это исследовательский прототип, а не медицинское изделие. Он не предназначен для клинических
> решений без независимой валидации, регуляторной оценки и контроля врача.

## Архитектура

```text
DICOM study
    ↓
schema / source validation
    ↓
preprocessing and quality checks
    ↓
gatekeeper: normal vs suspicious study
    ├── low confidence / invalid input → controlled failure or radiologist review
    └── suspicious → hemorrhage subtype classifier
                          ↓
                 Grad-CAM / volume estimate
                          ↓
              structured API response + audit data
```

FastAPI поддерживает sync/async jobs, идемпотентный `jobId`, валидацию модулей, mock-режим
для воспроизводимого демо и безопасный fallback при отсутствии весов.

## Проверенные эксперименты

На локальной holdout-выборке из 3 259 исследований TTA-модель классификации кровоизлияний
показала:

| Тип | ROC-AUC | PR-AUC | Sensitivity | Specificity |
|---|---:|---:|---:|---:|
| Epidural | 0.9117 | 0.2038 | 0.8519 | 0.8427 |
| Intraparenchymal | 0.9649 | 0.9226 | 0.9178 | 0.9015 |
| Intraventricular | 0.9806 | 0.9384 | 0.9183 | 0.9421 |
| Subarachnoid | 0.9434 | 0.8462 | 0.8801 | 0.8811 |
| Subdural | 0.9344 | 0.8081 | 0.8703 | 0.8750 |

Эти метрики не являются внешней клинической валидацией. Для редкого epidural-класса
(`n_pos=54`) PR-AUC значительно ниже ROC-AUC, поэтому одной ROC-AUC для заявления качества
недостаточно.

Отдельный benchmark полного pipeline на 1 000 исследований завершился без runtime-ошибок: p50 2.63 с,
p95 3.48 с, 1 314 исследований/ч. При этом gatekeeper показал лишь ROC-AUC 0.551 и sensitivity 0.278,
поэтому он честно помечен как экспериментальный и не готовый к автономному отсеву.

## Быстрый запуск API

```bash
uv sync --frozen
ML_INFERENCE_BACKEND=mock uv run uvicorn app.main:app --app-dir fastapi --reload
```

Проверка:

```bash
uv run pytest -q
uv run ruff check fastapi tests
```

Docker:

```bash
docker compose up --build
```

Swagger UI: <http://localhost:8000/docs>.

## ML-окружение

```bash
uv sync --frozen --extra ml
```

Обучение проводилось на NVIDIA GeForce RTX 5090, AMD Ryzen 9 9950X и 128 GiB RAM. TensorBoard
использовался для loss/AUC-кривых; event-файлы, веса и датасеты исключены из публичной
версии.

## Структура

```text
fastapi/                         API, schemas, job orchestration and docs
ml/gatekeeper/preprocessing/     DICOM/NIfTI preprocessing and dataset audit
ml/gatekeeper/training/v11/      supervised gatekeeper experiment
ml/gatekeeper/training/v11_ssl/  self-supervised encoder and one-class gatekeeper
ml/hemorrhage/                   subtype classification, Grad-CAM and volume estimate
ml/pipeline/                     staged end-to-end inference pipeline
tests/                           synthetic API and failure-path tests
```

## Данные и приватность

Датасеты, DICOM/NIfTI-файлы, манифесты, UID, тексты радиологических заключений,
предсказания по отдельным исследованиям и веса не публикуются. Для демо используются
только синтетические placeholder-файлы и deterministic mock inference.

## Ограничения

- нет внешней multi-center валидации;
- не проверены domain shift между сканерами и протоколами;
- необходимы calibration, subgroup analysis и независимый audit;
- quality gate пока не проходит порог для автономного решения;
- mock API проверяет контракт и failure handling, а не качество модели.
