**PRD v1: FastAPI обвязка для `clear-point-ml-ct`**

**Контекст**
- Текущий backend поток: upload archive -> S3 -> `study-ingest` queue -> `ai-pipeline` -> `ML`.
- Сейчас backend шлет job через `POST /ml/jobs` и ждет финальный ответ синхронно в worker.
- В `clear-point-ml-ct` нет API-сервера, есть train/dataset код и веса.
- Релевантные файлы:
`/Users/pulemet4iknv/Prog/clear-point-backend/src/modules/ai-pipeline/ai-pipeline.processor.ts`  
`/Users/pulemet4iknv/Prog/clear-point-backend/src/modules/ml-connector/ml-connector.types.ts`  
`/Users/pulemet4iknv/Prog/clear-point-ml-ct/train_gatekeeper_v5.py`  
`/Users/pulemet4iknv/Prog/clear-point-ml-ct/dataset_gatekeeper_v5.py`

**Цель**
- Поднять реальный inference-сервис на FastAPI для модели gatekeeper.
- Сделать контракт удобным для backend, не обязательно 1-в-1 со старым mock.
- Поддержать feature-флаги и query-параметры для гибкой выдачи результатов.

**Не делаем в v1**
- Генерацию `DICOM_SEG` и `DICOM_SR`.
- `POST /ml/conclusions` в реальном ML (оставляем в mock backend).

---

**Рекомендуемый вход данных**
- Основной режим: `dicomPrefix` (S3 prefix) как источник.
- Причина: backend уже раскладывает DICOM по `studies/<id>/series/...`.
- Fallback режим: `zipUrl` только по флагу совместимости.

---

**API контракт (v1)**

1. `POST /ml/jobs`
- Query:
  - `async` (`false` по умолчанию)
  - `input` (`auto|s3|zip`, default `auto`)
  - `features` (`text,findings,metrics` по умолчанию)
  - `threshold` (optional)
  - `top_k` (optional)
- Body:
```json
{
  "jobId": "ml-uuid",
  "studyId": "study-uuid",
  "dicomPrefix": "s3://bucket/studies/study-uuid",
  "zipUrl": "https://...optional...",
  "seriesInstanceUids": ["1.2.3..."],
  "modules": ["NEURO_STROKE_ALERT"],
  "simulateFailure": false,
  "options": {
    "profile": "fast",
    "language": "ru"
  }
}
```

- Sync response (`async=false`):
```json
{
  "jobId": "ml-uuid",
  "studyId": "study-uuid",
  "status": "SUCCESS",
  "textAnalysis": "....",
  "findings": [
    { "label": "Pathology", "confidence": 0.83, "location": "N/A" }
  ],
  "segmentation": null,
  "report": null,
  "metrics": {
    "probability": 0.83,
    "threshold": 0.5,
    "predictedClass": "PATHOLOGY"
  },
  "modules": ["NEURO_STROKE_ALERT"],
  "createdAt": "ISO",
  "completedAt": "ISO"
}
```

- Async response (`async=true`): `202`
```json
{ "jobId": "ml-uuid", "studyId": "study-uuid", "status": "PENDING", "createdAt": "ISO" }
```

2. `GET /ml/jobs/{jobId}`
```json
{
  "jobId": "ml-uuid",
  "studyId": "study-uuid",
  "status": "PENDING|RUNNING|SUCCESS|FAILED",
  "result": { "...same-as-sync-success..." },
  "error": "optional",
  "createdAt": "ISO",
  "completedAt": "ISO"
}
```

3. `GET /health`
```json
{ "status": "ok", "service": "ml-gatekeeper", "modelLoaded": true }
```

4. `GET /ml/capabilities` (рекомендуется)
```json
{
  "supports": {
    "sync": true,
    "async": true,
    "inputS3": true,
    "inputZip": true,
    "segmentation": false,
    "report": false,
    "conclusions": false
  }
}
```

---

**Feature flags (env)**
- `ML_ENABLE_SYNC=true`
- `ML_ENABLE_ASYNC=true`
- `ML_ENABLE_INPUT_S3=true`
- `ML_ENABLE_INPUT_ZIP=true`
- `ML_ENABLE_TEXT=true`
- `ML_ENABLE_FINDINGS=true`
- `ML_ENABLE_METRICS=true`
- `ML_ENABLE_SEGMENTATION=false`
- `ML_ENABLE_REPORT=false`
- `ML_REQUIRE_SUPPORTED_MODULE=true`
- `ML_DEFAULT_THRESHOLD=0.5`
- `ML_DEFAULT_TOP_K=3`
- `ML_MODEL_PATH=/.../best_model.pth`

---

**Обработка в сервисе**
1. Валидация payload и module support.  
2. Разрешение источника данных (`dicomPrefix` приоритетно).  
3. Загрузка серии в tmp директорию.  
4. Препроцесс как в `dataset_gatekeeper_v5.py`.  
5. Инференс модели из `train_gatekeeper_v5.py` (`sigmoid`).  
6. Формирование `textAnalysis/findings/metrics`.  
7. Возврат sync или запись результата для async polling.

---

**Изменения backend (минимум)**
- Сделать `zipUrl` опциональным в `MlJobPayload`.
- Добавить `seriesInstanceUids` и `options`.
- Оставить текущий sync путь в `ai-pipeline` без polling на первом этапе.
- `POST /ml/conclusions` продолжает обслуживать mock.

---

**Критерии готовности v1**
- Backend успешно дергает новый ML сервис для реального исследования.
- Ответ приходит в типе `SUCCESS/FAILED` и корректно пишется в `StudyAIRequest`.
- Нулевые SEG/SR не ломают пайплайн.
- Конфигурация через feature flags и query params работает.
