# PySpark 기반 실시간 공공 환경 빅데이터 수집 및 호흡기 위험 예측 시스템

> **AI Coding Agent Implementation Specification**
> 본 문서는 AI 코딩 에이전트가 프로젝트의 아키텍처, 데이터 파이프라인, 디렉터리 구조 및 요구사항을 이해하고 전체 코드를 단계별로 구현할 수 있도록 작성된 기술 명세서입니다.

---

## 1. 프로젝트 개요 (Project Overview)

* **데이터 소스:** 공공 Open API — 에어코리아 대기오염정보(실시간 시도별 + 최근 1~3개월 측정소별 이력) 및 기상청(초단기실황 `getUltraSrtNcst` + 초단기예보 `getUltraSrtFcst` + 종관기상관측 ASOS 시간자료 `getWthrDataList`)
* **기술 구현:** Apache Spark(PySpark) 분산 처리·동적 풍향 공간 조인 및 Spark ML 파이프라인을 활용하여 **지역별 미래 시점(기본 +3시간) 호흡기 건강 위험 지수·변화량·등급**을 예측하는 엔드투엔드(End-to-End) 빅데이터 파이프라인 구축.
* **아키텍처 범위:** 주기적 실시간 Open API 수집을 기반으로 동작하는 **마이크로 배치(Micro-batch) 파이프라인**으로 구현하며, 향후 수집 스트림 연동 시 Spark Structured Streaming으로 확장 가능하도록 입출력 모듈을 분리한다.

---

## 2. 기술 스택 및 실행 환경 (Tech Stack & Runtime)

* **Language:** Python 3.9+
* **Runtime Requirements:**
  * **JDK 11 또는 17 (`JAVA_HOME` 필수):** `pyspark >= 3.4.0` 실행을 위해 반드시 Java 런타임이 설정되어야 함.
  * **Windows 환경 주의사항:** Windows에서 Spark Parquet 파일 저장 시 `HADOOP_HOME` 및 `winutils.exe` / `hadoop.dll` 설정이 필요함 (미설정 시 로컬 개발은 WSL2 또는 Docker 환경 권장).
* **Big Data Processing:** Apache Spark (`pyspark >= 3.4.0`), Spark SQL
* **Machine Learning:** PySpark MLlib (`StringIndexer`, `OneHotEncoder`, `VectorAssembler`, `StandardScaler`, `LinearRegression`, `RandomForestRegressor`, `GBTRegressor`, `RandomForestClassifier`, `LogisticRegression`, `CrossValidator`, `ParamGridBuilder`) — **시간 순서를 보존하는 `Train`/`Validation`/`Test`(70/15/15%) 분할 및 `PersistenceBaseline` 기준선 검증**
* **Data Ingestion:** `requests`, `xmltodict` (XML 응답 파싱 대비), `python-dotenv`
* **Storage Format:** Apache Parquet (컬럼 기반 저장 및 Snappy 압축)
* **Visualization & Analysis:** `pandas`, `matplotlib`, `seaborn` (한글 폰트 설정: OS별 `Malgun Gothic` / `NanumGothic` / `AppleGothic` 자동 지정 및 `axes.unicode_minus = False` 적용)
* **Testing:** `pytest`

---

## 3. 권장 디렉터리 구조 (Directory Structure)

에이전트는 아래의 모듈화된 디렉터리 구조에 맞춰 코드를 생성해야 합니다.

```text
respiratory-risk-prediction/
├── .env.example                    # 공공데이터포털 Decoding API 인증키 환경변수 템플릿
├── .gitignore                      # .env, data/raw, data/processed, data/models, outputs 등 제외
├── requirements.txt                # Python 의존성 패키지 목록 (pyspark, pytest 등 포함)
├── project_implementation_readme.md # 프로젝트 구현 명세서 (본 문서)
├── config/
│   └── settings.py                 # API 엔드포인트, Spark 설정, 시도/격자 매핑 및 경로 상수 관리
├── data/
│   ├── raw/                        # API로부터 수집된 원본 JSON/XML 데이터 (gitignored)
│   ├── processed/                  # Spark 정제 후 저장되는 Parquet 파일 (gitignored)
│   └── models/                     # 학습 완료된 PySpark ML PipelineModel 저장소 (gitignored)
├── outputs/
│   ├── charts/                     # 위험 등급 분포, Feature Importance, 추이 시각화 PNG
│   └── predictions/                # 저장된 모델 기반 신규 데이터 추론 결과 (Parquet/CSV)
├── src/
│   ├── __init__.py
│   ├── ingestion/
│   │   ├── __init__.py             # API Key 마스킹(redact_sensitive_text), Retry 백오프, JSONL 파티셔닝, Mock 생성기
│   │   ├── airkorea_client.py      # 에어코리아 실시간/3MONTH 측정소 이력 수집기 (PM10, PM2.5, O3, NO2, CO, SO2)
│   │   └── kma_weather_client.py   # 기상청 초단기실황·초단기예보(3h) 및 ASOS 90일 이력 수집기
│   ├── processing/
│   │   ├── __init__.py
│   │   ├── spark_session.py        # SparkSession 팩토리 (로컬 JDK/Hadoop 자동 탐색, 8.3 단축경로, 4g 힙, Parquet/AQE 최적화)
│   │   └── etl_pipeline.py         # 스키마 정의, 분산 보간, 시도 집계, 시공간 조인(학습/실시간 1h 지연 허용), Lead 타겟 생성
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── feature_engineering.py  # Window 시계열 피처, 동적 풍향-풍상 이류 공간조인, 예보 변화량 피처, OHE/Scaler 정렬
│   │   └── train_predict.py        # 시간순 분할, Chronological 검증 튜닝, PersistenceBaseline 비교, 저장 및 추론
│   └── visualization/
│       ├── __init__.py
│       └── report_charts.py        # 한글 폰트 차트 4종(2단 변화량 추이 포함), `--split test|all` 필터, Stage 프로파일링
├── scripts/
│   ├── run_ingestion.py            # 데이터 수집 실행 진입점 (--mode api | history | mock)
│   ├── run_etl.py                  # Spark ETL 파이프라인 실행 진입점 (--inference-only 지원)
│   └── run_ml.py                   # ML 학습·평가(--task regression|classification --target-mode delta|score), 추론, 시각화
└── tests/
    └── test_pipeline.py            # 단위 테스트 및 Mock 데이터 기반 엔드투엔드 파이프라인 검증 (11개 테스트)
```

---

## 4. 파이프라인 상세 구현 명세 (Implementation Specifications)

### Step 1: 데이터 수집 모듈 (`src/ingestion/`)
1. **데이터 소스:** 공공데이터포털(`data.go.kr`) Open API
   * **에어코리아 API:** 시도별 실시간(`getCtprvnRltmMesureDnsty`) 및 측정소별 최근 1~3개월 이력(`getMsrstnAcctoRltmMesureDnsty`, `dataTerm=MONTH|3MONTH`): `PM10`, `PM25`, `O3`, `NO2`, `CO`, `SO2`.
   * **기상청 API:**
     * 실시간: 초단기실황(`getUltraSrtNcst`) + **초단기예보(`getUltraSrtFcst`, +3h 예보)**: `T1H`, `REH`, `RN1`, `VEC`, `WSD`, `PTY`.
     * 장기 학습 이력(`--mode history`): **종관기상관측 ASOS 시간자료(`getWthrDataList`)**로 최대 90일 이상 기상 관측치 확보.
2. **요구사항 및 구현 반영:**
   * `os.getenv("DATA_GO_KR_API_KEY")`로 **Decoding 인증키**를 로드하며, 재시도 로그·예외 메시지에 포함된 `serviceKey` 값은 `redact_sensitive_text()`로 `***REDACTED***` 마스킹 처리.
   * API 호출 실패(HTTP 429, 500, 502, 503, 504, Timeout)에 대비해 Exponential Backoff 재시도(`request_with_backoff`) 적용.
   * JSON 및 XML 응답을 모두 지원하며 `data/raw/{source}/{YYYY-MM-DD}/` 경로에 저장(`--mode api` 시 시간별 JSONL 분할 저장으로 덮어쓰기 방지).
   * 에어코리아 `dataTime`의 `"YYYY-MM-DD 24:00"` 표기를 익일 `00:00:00`으로 정규화하고, 결측 문자열(`-`, `통신장애`, `점검` 등)은 `null`로 변환.
   * `--mode history` 측정소 선택 시 `config/settings.py`의 **대표 측정소 목록(`info["stations"]`)을 우선 선택**하고 부족분만 이름순 보충해 재현성을 확보.
   * API 키 없이도 종관 기압골·이류 시차를 모사하는 `--mode mock --days N` 지원.

### Step 2: 분산 데이터 처리 및 ETL (`src/processing/`)
1. **SparkSession 구성 (`spark_session.py`):**
   * Parquet Snappy 압축(`spark.sql.parquet.compression.codec=snappy`), AQE(`spark.sql.adaptive.enabled=true`), 시간대(`Asia/Seoul`), 기본 드라이버 힙 `4g`(`SPARK_DRIVER_MEMORY` 환경변수로 재정의 가능) 설정.
   * Windows 공백 경로 대응을 위해 8.3 단축 경로 변환 및 프로젝트 내 `.tools/jdk*`, `.tools/hadoop` 자동 탐색 지원.
2. **데이터 정제 및 통합 (`etl_pipeline.py`):**
   * 명시적 `StructType` 스키마(`AIRKOREA_SCHEMA`, `KMA_SCHEMA`) 적용.
   * `.toPandas()` 변환 없이 Spark `Window`(`lag`/`lead` 전후 보간 → 지역 평균 → 분산 `df.agg()` 전역 평균)로 결측 보간.
   * 학습 ETL(`join_spatiotemporal`)은 `(region_code, timestamp_hour)` 기준 Inner Join을 수행하며, 실시간 추론(`--inference-only`, `join_spatiotemporal_live`)은 기상청 발표 1시간 지연(`max_lag_seconds=3600`)을 허용해 최신 AirKorea 시점에 최신 KMA 실황/예보를 결합.
   * **호흡기 위험 지수(`risk_score`, `risk_level`) 및 Target Leakage 방지 Lead 타겟 생성:**
     * 대기오염 점수(0~75점, `PM10`, `PM25`, `O3` CAI 근사) + 기상 가중 점수(0~25점, 불쾌지수 극단값, 저습도 `< 40%`, 24시간 일교차).
     * Spark `Window` 및 시간 연속성 검증(`is_contiguous`)을 거쳐 **3시간 후(`+horizon`) 타겟 `target_risk_score`, `target_risk_level`, `target_risk_delta`(= `target_risk_score - risk_score`)** 생성.
   * 파티셔닝(`partitionBy("year", "month", "region_code")`)으로 Parquet 저장 및 `.cache()` 전후 Action 벤치마크 로깅.

### Step 3: 피처 엔지니어링 및 머신러닝 (`src/ml/`)
1. **피처 엔지니어링 (`feature_engineering.py`):**
   * 일주기 순환 변수(`hour_sin`, `hour_cos`), Spark Window 지연/이동평균/변화율(`lag_1h/3h`, `ma_3h/24h`, `diff_1h/3h`), 대기-기상 상호작용 피처.
   * **동적 풍향 벡터 공간 이류 피처 (PySpark 분산 셀프 조인):** 시각 `t`에서 지역별 풍향(`vec`)·풍속(`wsd`)과 타 지역 격자 좌표(`nx, ny`)를 이용해 `wind_u`, `wind_v`, 거리 역수 가중(`neighbor_pm25_idw`, `neighbor_risk_idw`), 풍상 가중 농도(`wind_upwind_pm25/risk`), 풍상 대비 차이·이류 플럭스(`wind_upwind_*_diff`, `wind_advection_*_flux`) 산출.
   * 기상청 3시간 예보 기반 비선형·중복 배제 피처(`fcst_t1h_delta`, `fcst_reh_delta`, `fcst_wsd_delta`, `fcst_di_delta`, `fcst_stagnation_delta`, `fcst_rain_flag`, `fcst_washout_interaction`) 산출 — 과거 ASOS 데이터 등 예보 부재 시 반올림 오차 없이 `delta = 0.0` 보장.
   * `StringIndexer` → `OneHotEncoder` → `VectorAssembler` → `StandardScaler` 구성 및 `OneHotEncoderModel.categorySizes` 기반 정확한 피처명 1:1 정렬(`extract_feature_names`).
2. **모델 학습, 검증 및 추론 (`train_predict.py`):**
   * **엄격한 시계열 분할(`temporal_train_val_test_split`):** Train(70%) / Validation(15%) / Test(15%) 순차 분할.
   * **기준선 및 모델 비교:** 모든 실험에서 `PersistenceBaseline`(현재 위험 지수/등급 유지)을 함께 평가하며, 회귀(`--task regression --target-mode delta|score`: `LinearRegression`, `RandomForestRegressor`, `GBTRegressor`)와 분류(`--task classification`: `RandomForestClassifier`, `LogisticRegression`) 지원.
   * **메모리 효율화 및 검증 기반 선정:** Chronological Validation 결과만으로 최적 하이퍼파라미터·최종 모델을 선정한 뒤, Stage 4(`train+val` 재학습)에서 전처리 파이프라인을 1회만 적합·변환하고 `test_start_timestamp`와 함께 `data/models/best_respiratory_model`에 저장.

### Step 4: 성능 최적화 및 시각화 (`src/visualization/`)
* **Spark Lazy Evaluation 프로파일링:** `StageProfiler` 및 `benchmark_cache_effect`로 Stage별 소요 시간·메모리 추적.
* **리포트 차트 4종 (`report_charts.py`):**
  * `region_risk_distribution.png`: 지역별 예측 위험 등급 분포
  * `feature_importance.png`: 중복 제거 및 OHE 정렬이 반영된 상위 피처 중요도
  * `actual_vs_predicted_trend.png`: **2단(상단: 위험 지수 추이 / 하단: 실제 vs 예측 3시간 변화량 및 적중률 배지) 시계열 진단 차트**
  * `model_comparison.png`: `PersistenceBaseline` 대비 모델 성능(`RMSE`, `MAE`, `R2`, `delta_r2`) 비교
  * 단독 실행 시 `best_respiratory_model_metadata.json`의 `test_start_timestamp`를 읽어 기본 `--split test`로 테스트 구간만 일관되게 시각화.

---

## 5. 실행 방법 (Usage Commands)

에이전트는 아래 환경 확인 및 CLI 인터페이스로 모든 스크립트가 동작하도록 구현해야 합니다.

```bash
# 0. Java 런타임 확인 (JDK 11 또는 17 권장)
java -version

# 1. 환경 설정
pip install -r requirements.txt
cp .env.example .env  # DATA_GO_KR_API_KEY에 공공데이터포털 Decoding 키 입력

# 2. 데이터 수집 (실제 90일 이력, 실시간 API 1시간 스냅샷, 또는 Mock)
python scripts/run_ingestion.py --mode history --days 90 --regions 인천,서울,경기,충남,충북,전북,부산
python scripts/run_ingestion.py --mode api --regions 인천,서울,경기,충남,충북,전북,부산 --output-dir outputs/live_demo/raw
python scripts/run_ingestion.py --mode mock --days 30

# 3. Spark 분산 ETL 및 Parquet 변환 (학습용 Lead 타겟 / 실시간 추론 전용)
python scripts/run_etl.py --input data/raw --output data/processed/merged_env_data.parquet --horizon 3
python scripts/run_etl.py --input outputs/live_demo/raw --output outputs/live_demo/processed/live_env_data.parquet --horizon 3 --inference-only

# 4. PySpark ML 모델 학습, 시계열 튜닝, 평가 및 차트 생성
python scripts/run_ml.py --mode train --data data/processed/merged_env_data.parquet --task regression --target-mode delta --tune --plot

# 5. 저장된 모델 기반 배치/실시간 추론 및 단독 차트 생성
python scripts/run_ml.py --mode predict --model data/models/best_respiratory_model --data data/processed/merged_env_data.parquet --output outputs/predictions/predictions.parquet
python scripts/run_ml.py --mode predict --model data/models/best_respiratory_model --data outputs/live_demo/processed/live_env_data.parquet --output outputs/live_demo/predictions/live_predictions.parquet
python src/visualization/report_charts.py --split test

# 6. 전체 테스트 실행
pytest tests/ -v
```

---

## 6. 구현 완료 체크리스트 (Completed Checklist)

- [x] `.gitignore`, `requirements.txt` (`pytest` 포함), `.env.example` (Decoding 키 안내) 생성
- [x] `config/settings.py`에 API URL, 16개 시도/격자/ASOS 매핑 정보, Spark 설정(`4g`), 위험 지수 상수 정의
- [x] `src/ingestion/` 내 에어코리아(실시간/`3MONTH`)·기상청(초단기실황·초단기예보·ASOS) API 클라이언트, API 키 마스킹, 대표 측정소 우선 선택 및 `--mode mock` 구현
- [x] `src/processing/` 내 SparkSession, 명시적 스키마, 분산 결측 보간, 시도 집계 후 시공간 조인(`--inference-only` 포함), CAI+DI Lead 타겟 생성 및 `.cache()` Parquet ETL 구현
- [x] `src/ml/` 내 Window 시계열·동적 풍향 이류 피처 엔지니어링, 시간순 검증/`ParamGridBuilder` 튜닝, `PersistenceBaseline` 비교·추론 파이프라인 구현
- [x] `src/visualization/` 내 Stage 프로파일링(`.cache()` 전후 비교), 2단 변화량 추이 차트, `--split test` 필터링 등 한글 폰트 리포트 차트 4종(`outputs/charts/`) 생성 모듈 구현
- [x] `scripts/` 실행 스크립트 및 `tests/test_pipeline.py` 11개 단위·통합 검증 테스트 작성 및 통과

---

## 7. 실데이터 최종 검증 요약 (7개 지역 × 90일 공공 Open API)

* **수집 및 ETL (`data/processed/merged_env_data.parquet`):** `인천, 서울, 경기, 충남, 충북, 전북, 부산` 90일 실제 공공데이터(AirKorea `45,250`건 + KMA ASOS `15,120`건) → **14,955건** 정제 병합 (결측치 `0`건; `train=10,461 / val=2,247 / test=2,247`, `.cache()` 반복 조회 `1.794s → 0.147s`).
* **최종 검증 선정 모델 (`RandomForestRegressor`, `numTrees=80, maxDepth=8, featureSubsetStrategy=0.5`):**
  * **Held-out Test (`n=2,247`):** `PersistenceBaseline` 대비 RMSE **`5.2460 → 4.4870` (-14.5%)**, MAE **`3.5540 → 3.0754`**, R² **`0.5410 → 0.6642`**, 3시간 변화량 설명력 `delta_r2` **`-0.0001 → +0.2683`**, 파생 등급 정확도 **`80.20% → 82.78%`**.
  * **선행 예측 방향 적중률:** 전체 `66.1%`, `|Δ| ≥ 2` `73.9%`, `|Δ| ≥ 5` `81.8%`, `|Δ| ≥ 8` `85.5%` (변화량 상관계수 `0.5429`, 특히 서해안 풍상 유입을 받는 `GYEONGGI`에서 `delta_corr=0.744`, RMSE `-23.2%` 달성).
* **실시간 추론(`--mode api` → `--inference-only` → `--mode predict`):** 기상청 초단기실황·초단기예보(`+3h`) 연동 7개 지역 실시간 +3시간 호흡기 위험 예측 결과(`9`건) 생성 검증 완료.
