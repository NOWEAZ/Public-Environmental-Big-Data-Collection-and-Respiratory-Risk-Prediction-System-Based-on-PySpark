# PySpark 기반 실시간 공공 환경 빅데이터 수집 및 호흡기 위험 예측 시스템 최종 결과 보고서

| 항목 | 내용 |
| :--- | :--- |
| **수행 기간** | 2026-12-06 ~ 2026-12-07 (KST) |
| **핵심 기술 스택** | Python 3.11, Apache Spark 3.5.10 (PySpark SQL & MLlib), Apache Parquet (Snappy / `timestamp_ntz`), Pandas / Matplotlib / Seaborn, Pytest |
| **데이터 원천** | 공공데이터포털 Open API — 한국환경공단 에어코리아 대기오염정보 + 기상청 단기예보(`15084084`) · 종관기상관측 ASOS(`15057210`) |
| **핵심 산출물** | [project_implementation_readme.md](project_implementation_readme.md), [project_decision_and_prompt_log.md](project_decision_and_prompt_log.md), 학습 완료 `PipelineModel`, 예측 Parquet 및 분석 차트 4종 |

---

## Executive Summary

본 프로젝트는 **에어코리아 대기오염 실시간·이력 데이터**와 **기상청 실황·초단기예보·ASOS 기상 데이터**를 수집하여 Apache Spark(PySpark) 분산 ETL로 통합하고, 시계열 Window 피처 및 **풍향 벡터 기반 동적 공간 이류 피처**를 결합해 **3시간 뒤(`t + 3h`) 지역별 호흡기 건강 위험 지수와 변화량·등급을 예측**하는 엔드투엔드 빅데이터 파이프라인을 구축·검증한 결과물입니다.

| 핵심 평가 지표 | 최종 실측 검증 결과 (7개 지역 × 90일, `RandomForestRegressor`) |
| :--- | :--- |
| **실데이터 정제 규모** | 7개 지역(`인천, 서울, 경기, 충남, 충북, 전북, 부산`) 90일 **14,955건** (`2026-09-07 19:00 ~ 2026-12-05 20:00 KST`, 결측치 **0건**) |
| **Held-out Test RMSE** (`n=2,247`) | **`4.4870`** (지속 예측 기준선 `5.2460` 대비 **-14.5% 오차 감소**) |
| **Held-out Test MAE / R²** | MAE **`3.0754`** (기준선 `3.5540` 대비 `-13.5%`) / R² **`0.6642`** (기준선 `0.5410` 대비 **`+0.1232` 상승**) |
| **3시간 변화량 설명력 (`delta_r2`)** | **`+0.2683`** (지속 예측 기준선 `-0.0001` 대비 변화량 예측력 입증, `corr(실제 Δ, 예측 Δ) = 0.5429`) |
| **방향 선행 적중률** | 전체 `66.1%` / 중규모(`\|Δ\| ≥ 2`) `73.9%` / 큰 변화(`\|Δ\| ≥ 5`) **`81.8%`** / 급변(`\|Δ\| ≥ 8`) **`85.5%`** |
| **파생 위험 등급 정확도** | **`82.78%`** (기준선 `80.20%` 대비 `+2.58%p`) |
| **PySpark 캐시 가속** | ETL 최종 Action 반복 조회 시간 `2.105s → 0.172s` (**약 12.2배 단축**) |
| **자동화 테스트** | `pytest tests/ -v` 단위·통합·보안·KST 정합성 테스트 **11/11 전체 통과** (`237.09s`) |

---

## 1. 프로젝트 배경 및 목표

### 1.1 배경 및 문제 의식
기존 대기환경 정보 서비스는 대부분 현재 시점의 미세먼지(`PM10`, `PM2.5`)·오존(`O3`) 등급을 사후적으로 안내하는 데 그쳐, 호흡기 민감군(어린이·고령자·호흡기 질환자)이 외출·환기 계획을 **선제적으로** 조정하기 어렵습니다. 또한 호흡기 부담은 오염 물질 단독 농도뿐만 아니라 한랭 건조나 고온다습 등 기상 불쾌 조건이 겹칠 때 급격히 높아집니다.

### 1.2 프로젝트 4대 핵심 목표
1. **100% 실제 공공 빅데이터 파이프라인 구축:** 에어코리아와 기상청 Open API를 안정적으로 연동해 장기 학습(`--mode history`, 90일)과 실시간 추론(`--mode api`, 1시간 단위)을 모두 수행한다.
2. **분산 ETL 및 엄격한 누수 방지(Leakage-Free):** `.toPandas()` 메모리 집중 변환 없이 PySpark Window/Catalyst 연산으로 분산 결측 보간·집계를 수행하고, `F.lead(..., horizon=3)`와 시간 연속성 검사·엄격한 시간순 분할(70/15/15%)을 적용한다.
3. **단순 기준선(`PersistenceBaseline`)을 상회하는 선행 예측 달성:** 동적 풍향-풍상 공간 이류 모델링과 변화량(`delta`) 회귀를 통해 "3시간 뒤에도 지금과 같을 것"이라는 지속 예측 기준선을 모든 핵심 지표에서 명확히 능가한다.
4. **운영 수준의 신뢰성 확보:** API 키 로그 마스킹, KST 타임스탬프 일관성(`timestamp_ntz`), Stage 프로파일링, 한글 시각화 차트, 실시간 추론 데모 및 자동화 회귀 테스트를 완비한다.

---

## 2. 시스템 아키텍처 및 파이프라인 구조

시스템은 **장기 이력 학습 트랙(`--mode history`)**과 **실시간 초단기예보 추론 트랙(`--mode api` + `--inference-only`)**의 2-트랙 마이크로 배치 구조로 설계되었습니다.

```mermaid
flowchart TD
    AK_H["AirKorea 3MONTH History API\n(getMsrstnAcctoRltmMesureDnsty)"] --> RAW_H["Raw Historical JSONL\n(data/raw/, 90일 7개 지역)"]
    KMA_ASOS["KMA ASOS Hourly API\n(15057210 getWthrDataList)"] --> RAW_H
    RAW_H --> ETL_TRAIN["PySpark 분산 ETL\n(Window 보간, CAI+DI, F.lead +3h)"]
    ETL_TRAIN --> PARQUET["Partitioned Parquet\n(year/month/region_code, timestamp_ntz)"]
    PARQUET --> FE["Spark Feature Engineering\n(Window 시계열 + 동적 풍향 이류 셀프 조인)"]
    FE --> SPLIT["Chronological Split 70/15/15%\n(Train / Val / Test)"]
    SPLIT --> ML["MLlib 튜닝 및 Baseline 비교\n(Linear / RF / GBT vs Persistence)"]
    ML --> MODEL["Saved PipelineModel & Metadata\n(data/models/best_respiratory_model)"]
    ML --> CHARTS["한글 리포트 차트 4종\n(outputs/charts/*.png)"]

    AK_L["AirKorea Live API\n(getCtprvnRltmMesureDnsty)"] --> RAW_L["Live Hourly JSONL\n(outputs/live_demo/raw/)"]
    KMA_L["KMA 초단기실황 + 초단기예보 3h\n(15084084 Ncst & Fcst)"] --> RAW_L
    RAW_L --> ETL_LIVE["PySpark Live ETL --inference-only\n(1h KMA 발표지연 허용 조인)"]
    ETL_LIVE --> PREDICT["Batch / Live Predict\n(--mode predict)"]
    MODEL --> PREDICT
    PREDICT --> OUT["+3h 호흡기 위험 예측 결과\n(outputs/predictions & live_demo)"]
```

### 모듈 및 실행 환경 구성
* **로컬 Windows PySpark 포터블 툴체인 ([src/processing/spark_session.py](src/processing/spark_session.py)):** `.tools/jdk-17.0.21.1+2` 및 `.tools/hadoop/bin/{winutils.exe,hadoop.dll}` 자동 탐색, 공백 포함 Windows 경로의 8.3 단축 경로(`GetShortPathNameW`) 자동 변환, Parquet Snappy 압축·AQE(`spark.sql.adaptive.enabled=true`)·`Asia/Seoul` 타임존·드라이버 힙 `4g` 설정.
* **디렉터리별 역할:**
  * `config/settings.py`: API URL, 16개 시도 매핑(`region_code`, 격자 `nx/ny`, `asos_stn_id`, 대표 측정소 목록), Spark 설정, 위험 등급 임계값 정의.
  * `src/ingestion/`: API 키 마스킹(`redact_sensitive_text`), Exponential Backoff 재시도, JSON/XML 파서, AirKorea·KMA 클라이언트, Mock 시뮬레이터.
  * `src/processing/`: 명시적 스키마 기반 정제, 분산 3단계 보간, 학습/실시간 조인, CAI+DI 지수 및 Lead 타겟 산출.
  * `src/ml/`: Window 시계열·동적 풍향 이류 피처, OHE/Scaler 정렬, 시간순 검증 튜닝, 평가 및 추론.
  * `src/visualization/`: `StageProfiler`, `.cache()` 벤치마크, `Malgun Gothic` 기반 리포트 차트 4종(`--split test|all` 지원).

---

## 3. 데이터 수집 및 분산 ETL 구현

### 3.1 2-트랙 공공 Open API 연동
* **에어코리아 (`AirKoreaClient`):**
  * 실시간 시도별 조회(`getCtprvnRltmMesureDnsty`) 및 측정소별 이력 조회(`getMsrstnAcctoRltmMesureDnsty`, `dataTerm=MONTH|3MONTH`) 연동.
  * `"YYYY-MM-DD 24:00"` 표기를 익일 `00:00:00`으로 정규화하고 결측 문자열(`-`, `통신장애`, `점검` 등)을 `null`로 일관 변환.
  * **재현성 확보:** 이력 수집 시 `REGION_CONFIG`의 대표 도시대기 측정소를 1순위로 선택하고 부족분만 이름순(`sorted`)으로 보충해 실행 시점마다 측정소 구성이 바뀌는 문제를 차단.
* **기상청 (`KMAWeatherClient`):**
  * 실시간: `getUltraSrtNcst`(초단기실황 6종) + `getUltraSrtFcst`(+3시간 초단기예보 5종, `'강수없음'`·`'1mm 미만'`·범위 문자열 파싱 포함).
  * 장기 이력: 종관기상관측 ASOS 시간자료(`15057210`, `getWthrDataList`)로 90일치 시간별 기온·습도·강수·풍향·풍속 확보.
* **보안:** HTTP 재시도 경고 및 예외 메시지의 `serviceKey` 쿼리 파라미터를 `***REDACTED***`로 자동 마스킹.

### 3.2 분산 ETL, 위험 지수 수식 및 KST 정합성
1. **분산 결측 보간 (`impute_missing_distributed`):** 전후 시간 평균(`lag`/`lead`) → 지역 평균(`Window.partitionBy("region_code")`) → 분산 전역 평균(`df.agg()`, 단일 파티션 병목 `Window.partitionBy()` 제거).
2. **호흡기 위험 지수(`risk_score`, 0~100) 산출 (`compute_risk_and_lead_target`):**
   * **대기오염 점수 (0~75점):** 환경부 통합대기환경지수(CAI) 구간을 근사한 `PM10`, `PM25`, `O3` 구간별 선형 점수를 가중 결합(`0.75 * max + 0.25 * mean`).
   * **기상 가중 점수 (0~25점):** 불쾌지수($DI = 0.81T + 0.01H(0.99T - 14.3) + 46.3$) 극단 페널티(`DI < 55` 한랭 또는 `DI > 75` 무더위, 최대 12점) + 저습도(`REH < 40%`, 최대 7점) + 24시간 일교차(`> 8°C`, 최대 6점).
   * **위험 등급 (`risk_level`):** `0: 낮음 (< 25)`, `1: 보통 (25~50)`, `2: 높음 (50~75)`, `3: 매우높음 (≥ 75)`.
3. **Target Leakage 방지 및 KST 직렬화:**
   * `F.lead(..., 3)` 적용 시 `(unix_timestamp(lead_ts) - unix_timestamp(t)) == 3 * 3600` 조건(`is_contiguous`)으로 결측 시간대 건너뛰기 차단.
   * Parquet 저장 시 `timestamp_ntz`로 직렬화해 PyArrow/Pandas 환경에서도 `-9시간` UTC 시차 없이 정확한 KST 시각 유지.

### 3.3 수집 및 정제 데이터 기초 통계 (7개 지역 × 90일)
* **수집 규모:** AirKorea `45,250건`(91일 파일) + KMA ASOS `15,120건`(90일 파일) → **최종 병합 14,955건** (`31개 컬럼`, 결측치 `0건`).
* **기간 (KST):** `2026-09-07 19:00:00` ~ `2026-12-05 20:00:00` (일주기 검증: 평균 오존 `O3` 피크 **`16:00 KST`**, 기온 `T1H` 피크 **`15:00 KST`**).
* **전체 등급 분포 (`target_risk_level`):** `0(낮음)` **9,976건(66.7%)** / `1(보통)` **4,943건(33.1%)** / `2(높음)` **36건(0.24%)** / `3(매우높음)` `0건`.

| 지역 코드 | 행 수 | PM10 평균 | PM2.5 평균 | O3 평균 | 기온 평균(°C) | 습도 평균(%) | 풍속 평균(m/s) | 위험점수 평균 (최소~최대) | 고위험(`≥2`) 건수 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `SEOUL` | 2,138 | 29.84 | 15.98 | 0.027 | 14.29 | 59.81 | 2.25 | 24.04 (6.77 ~ 65.44) | 17 |
| `GYEONGGI` | 2,138 | 27.64 | 13.75 | 0.025 | 14.02 | 63.65 | 1.85 | 23.08 (5.49 ~ 62.89) | 11 |
| `INCHEON` | 2,138 | 28.49 | 14.97 | 0.033 | 14.93 | 63.41 | 2.53 | 23.53 (7.57 ~ 57.32) | 6 |
| `CHUNGNAM` | 2,138 | 31.86 | 11.45 | 0.036 | 13.05 | 76.49 | 1.10 | 25.89 (9.53 ~ 49.75) | 0 |
| `CHUNGBUK` | 2,132 | 29.35 | 14.85 | 0.028 | 15.04 | 60.81 | 1.34 | 23.38 (7.95 ~ 55.40) | 2 |
| `JEONBUK` | 2,133 | 25.22 | 12.22 | 0.032 | 15.41 | 69.46 | 1.80 | 22.39 (6.18 ~ 46.16) | 0 |
| `BUSAN` | 2,138 | 20.81 | 10.66 | 0.034 | 17.48 | 63.12 | 2.55 | 20.48 (8.06 ~ 41.05) | 0 |

---

## 4. 피처 엔지니어링 및 머신러닝 모델링

### 4.1 피처 엔지니어링 (65개 비중복 수치 피처 + 9개 OHE 슬롯 = 74차원)
1. **일주기 순환 및 시계열 Window 피처:** 단기 데이터에서 우연 상관을 유발하던 `day_of_week`, `is_weekend`, `hour`, `season`을 제거하고 `hour_sin`, `hour_cos`와 지역별 지연(`lag_1h/3h`), 이동평균(`ma_3h/24h`), 변화율(`diff_1h/3h`) 및 온습도·풍속 분산 지수(`wind_dispersion_index`)를 산출했습니다.
2. **동적 풍향 벡터 기반 공간 이류 피처 (11종):** 시각 `t`에서 지역 `i`의 격자 좌표 `(nx, ny)`와 타 지역 `j != i`를 PySpark 분산 셀프 조인으로 결합하고, 풍향(`vec`, 바람이 불어오는 방위각)의 단위 벡터와 지역 간 변위 벡터의 코사인 정렬도($\cos \theta$) 및 거리 역수 가중치($1/(d+2)$)를 이용해 다음 지표를 계산했습니다.
   * `wind_u`, `wind_v`: 동향·북향 바람 성분
   * `neighbor_pm25_idw`, `neighbor_risk_idw`: 전 방향 거리 역수 가중 인접 지역 농도·위험도
   * `wind_upwind_pm25`, `wind_upwind_risk`, `wind_upwind_pm25_trend_1h`: 현재 풍향에 정렬된 풍상 지역 가중 농도·위험도 및 1시간 변화량
   * `wind_upwind_pm25_diff`, `wind_upwind_risk_diff`, `wind_advection_pm25_flux`, `wind_advection_risk_flux`: 풍상 대비 지역 차이 및 풍속 곱(`wsd × diff`) 이류 플럭스
3. **비중복 3시간 기상예보 변화량 피처 (7종):** 과거 ASOS 학습 시 원시 예보 컬럼이 현재 기상과 중복되어 중요도를 왜곡하는 문제를 막기 위해 `fcst_t1h_delta`, `fcst_reh_delta`, `fcst_wsd_delta`, `fcst_di_delta`, `fcst_stagnation_delta`, `fcst_rain_flag`, `fcst_washout_interaction`만 입력으로 채택하고, 예보 부재 시 모든 델타가 정확히 `0.0`이 되도록 처리했습니다.

### 4.2 시계열 분할, 학습 전략 및 평가 체계
* **엄격한 시간순 분할 (`temporal_train_val_test_split`, KST 기준):**
  * **Train (70%):** `2026-09-07 19:00 ~ 2026-11-09 02:00` (`1,496시간`, **10,461건**)
  * **Validation (15%):** `2026-11-09 03:00 ~ 2026-11-22 11:00` (`321시간`, **2,247건**)
  * **Held-out Test (15%):** `2026-11-22 12:00 ~ 2026-12-05 20:00` (`321시간`, **2,247건**, 고위험 35건 포함)
* **Delta 회귀 전략 (`--task regression --target-mode delta`):** 현재 시점 위험도 `risk_score(t)`에서 3시간 변화량 `target_risk_delta = risk_score(t+3h) - risk_score(t)`를 예측한 뒤 `clip(risk_score(t) + pred_delta, 0, 100)`으로 미래 점수와 파생 등급을 산출했습니다.
* **모델 선정 규칙:** Validation 세트에서만 `LinearRegression`(Ridge), `RandomForestRegressor`(`featureSubsetStrategy="0.5"`, `numTrees=[40, 80]`, `maxDepth=[6, 8]`), `GBTRegressor`(`stepSize=0.05`, `subsamplingRate=0.8`, `maxIter=[30, 50]`, `maxDepth=[3, 4]`)를 튜닝·비교해 최저 RMSE 모델(`RandomForestRegressor`, `numTrees=80, maxDepth=8`)을 선정하고 `train+val` 재적합 후 Test에서 1회 평가했습니다.

---

## 5. 실험 결과 및 정량·시각적 분석

### 5.1 모델별 Validation 및 Held-out Test 성능 비교

| 모델 | Val RMSE ↓ | Val R² ↑ | Test RMSE ↓ | Test MAE ↓ | Test R² ↑ | Test `delta_r2` ↑ | 파생 정확도 ↑ | 고위험 Recall / Precision |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `PersistenceBaseline` (현재값 유지) | 3.6803 | 0.7157 | 5.2460 | 3.5540 | 0.5410 | -0.0001 | 80.20% | `0.3714 / 0.3714` |
| `LinearRegression` (`regParam=10.0`) | 3.5150 | 0.7406 | 4.7586 | 3.2664 | 0.6224 | +0.1771 | 81.22% | `0.2286 / 0.4706` |
| **`RandomForestRegressor` (최종 선정)** | **3.5137** | **0.7408** | **4.4870 (-14.5%)** | **3.0754** | **0.6642** | **+0.2683** | **82.78%** | `0.2286 / 0.5000` |
| `GBTRegressor` (`maxIter=50, depth=4`) | 4.0349 | 0.6583 | 4.5508 | 3.1731 | 0.6546 | +0.2474 | 82.29% | `0.3429 / 0.4800` |

![회귀 모델 vs 지속 예측 기준선 테스트 성능 비교](outputs/charts/model_comparison.png)

* **핵심 해석:** 선정된 `RandomForestRegressor`는 **기준선 대비 RMSE를 14.5%, MAE를 13.5% 줄이고, R²를 +0.1232, 변화량 설명력 `delta_r2`를 +0.2683까지 끌어올려** 모든 핵심 지표에서 단순 지속 예측을 명확히 능가했습니다. (전체 Test 상관: `corr(실제값, 현재값) = 0.7695` → **`corr(실제값, 예측값) = 0.8168`**.)

### 5.2 지역별 Test 성능 및 선행 변화량 예측 분석

| 지역 (Test `n=321`) | 기준선 RMSE → 모델 RMSE (감소율) | Test MAE | Test R² | 변화량 상관 (`delta_corr`) | `\|Δ\| ≥ 5` 방향 적중률 (표본수) |
| :--- | :---: | ---: | ---: | ---: | :---: |
| **`GYEONGGI`** | `5.835 → 4.480` (**`-23.2%`**) | 3.209 | 0.730 | **`0.744`** | `83.1%` (89건) |
| **`CHUNGBUK`** | `4.831 → 4.004` (**`-17.1%`**) | 2.873 | 0.721 | **`0.602`** | `84.1%` (69건) |
| **`SEOUL`** | `6.441 → 5.522` (**`-14.3%`**) | 3.629 | 0.639 | **`0.565`** | `72.1%` (86건) |
| **`BUSAN`** | `4.308 → 3.782` (**`-12.2%`**) | 2.703 | 0.621 | `0.493` | `84.2%` (57건) |
| **`JEONBUK`** | `4.168 → 3.676` (`-11.8%`) | 2.525 | 0.624 | `0.480` | **`88.9%`** (45건) |
| **`CHUNGNAM`** | `4.960 → 4.441` (`-10.5%`) | 3.175 | 0.480 | `0.493` | `83.1%` (71건) |
| **`INCHEON`** | `5.766 → 5.177` (`-10.2%`) | 3.414 | 0.541 | `0.457` | `81.9%` (72건) |
| **전체 7개 지역** (`n=2,247`) | `5.246 → 4.487` (**`-14.5%`**) | **3.075** | **0.664** | **`0.543`** | **`81.8%`** (489건) |

![서울 테스트 구간 실제값 vs 예측값 추이 및 3시간 변화량 2단 차트](outputs/charts/actual_vs_predicted_trend.png)

![지역별 미래 호흡기 위험 등급 예측 분포](outputs/charts/region_risk_distribution.png)

* **시각적 분석:**
  * 2단 추이 차트 하단 패널을 보면 `2026-12-01` 오전 급락 직전, `12-02` 반등, `12-03~12-04` 하강 전환, `12-05` 강풍 해소 구간에서 붉은 예측 변화량 선이 실제 변화량 막대와 **같은 부호로 미리 움직이며 방향을 선행 포착**(`SEOUL |Δ| ≥ 5 방향 적중률 72.1%`)함을 확인할 수 있습니다.
  * 등급 분포 차트에서도 수도권·충청 내륙(`SEOUL`, `GYEONGGI`, `INCHEON`, `CHUNGBUK`)에서 실제 `2: 높음`(주황색) 예측 비율이 포착되고 해안권(`BUSAN`)은 `0: 낮음` 비중(`71.3%`)이 높게 나타나 지역 기후·대기질 특성을 충실히 반영했습니다.

### 5.3 Feature Importance 분석 (상위 15개 피처)

| 순위 | 피처명 | 중요도 | 물리적·도메인 의미 |
| :---: | :--- | ---: | :--- |
| 1 | `hour_cos` | 0.138298 | 일주기 기온·역전층·교통 배출 패턴(순환 코사인) |
| 2 | `risk_score_ma_3h` | 0.090085 | 최근 3시간 이동평균 위험 수준(단기 추세 안정화) |
| 3 | `hour_sin` | 0.088573 | 일주기 순환 사인(오전/오후 전환 위상) |
| 4 | `risk_score_lag_3h` | 0.086931 | 3시간 전 위험 지수(직전 추세 기울기 형성) |
| 5 | `risk_score_lag_1h` | 0.048972 | 1시간 전 위험 지수 |
| 6 | `t1h` | 0.031845 | 현재 기온(고/저온 기상 페널티 및 대기 정체 상관) |
| 7 | `discomfort_index` | 0.030334 | 현재 불쾌지수 |
| 8 | `o3` | 0.029010 | 오존 농도(광화학 반응 및 오후 일주기 선행 신호) |
| **9** | **`wind_advection_risk_flux`** | **0.028570** | **동적 풍향 정렬 풍상-지역 위험도 차 × 풍속(핵심 공간 이류 피처)** |
| 10 | `upwind_risk_diff_local` | 0.020632 | 수도권·충남 풍상 그룹 대비 지역 위험도 차이 |
| 11 | `no2` | 0.019667 | 이산화질소(질소산화물·2차 초미세먼지 생성 전구물질) |
| 12 | `risk_score` | 0.019653 | 현재 위험 지수(평균 회귀 기준점) |
| **13** | **`wind_upwind_risk_diff`** | **0.019261** | **동적 풍향 정렬 풍상 지역과 현재 지역의 위험도 편차** |
| 14 | `reh` | 0.017726 | 상대습도(흡습 성장 및 건조 페널티) |
| 15 | `upwind_pm25_t` | 0.015775 | 풍상 지역 현재 PM2.5 농도 |

![상위 15개 Feature Importance](outputs/charts/feature_importance.png)

### 5.4 프로젝트 단계별 성능 향상 추이

| 실험 마일스톤 | 데이터셋 | 선정 모델 | 기준선 RMSE → 모델 RMSE (개선율) | 변화량 `delta_r2` |
| :--- | :--- | :--- | :---: | ---: |
| 1단계 실측 베이스 | 실데이터 30일 4지역(`n=420`) | `LinearRegression` | `4.6359 → 4.1251` (`-11.0%`) | `+0.2015` |
| 2단계 장기 확장 | 실데이터 90일 4지역(`n=1,284`) | `RandomForestRegressor` | `5.8915 → 5.2875` (`-10.3%`) | `+0.1944` |
| **3단계 최종 시스템** | **실데이터 90일 7지역 + 풍향 이류 (`n=2,247`)** | **`RandomForestRegressor`** | **`5.2460 → 4.4870` (`-14.5%`)** | **`+0.2683`** |

---

## 6. 실시간 추론 검증, 성능 프로파일링 및 테스트

### 6.1 실시간 API + 초단기예보(`+3h`) 추론 데모 검증 (`2026-12-06 20:00 KST`)
`--mode api` 수집(`AirKorea 349건` + `KMA 7건`) → `--inference-only` ETL(`9건`) → 저장 모델 추론을 통해 기상청 초단기예보(`getUltraSrtFcst`) 3시간 예보값이 정상 반영됨을 검증했습니다(`outputs/live_demo/predictions/live_predictions.parquet`).

| 지역 | 기준 시각 (KST) | PM10 | PM2.5 | 기온 (`실황 → +3h 예보`) | 풍속 (`실황 → +3h 예보`) | 현재 위험도 | **+3h 예측 위험도 (변화량 / 등급)** |
| :--- | :---: | ---: | ---: | :---: | :---: | ---: | :--- |
| `SEOUL` | 2026-12-06 20:00 | 6.8 | 3.6 | `11.9°C → 11.0°C` | `5.6 → 4.0 m/s` | 15.87 | **15.86** (`-0.01`, `0: 낮음`) |
| `INCHEON` | 2026-12-06 20:00 | 7.2 | 3.5 | `13.2°C → 13.0°C` | `3.2 → 3.0 m/s` | 15.57 | **15.12** (`-0.45`, `0: 낮음`) |
| `GYEONGGI` | 2026-12-06 20:00 | 5.4 | 2.4 | `13.2°C → 12.0°C` | `1.8 → 4.0 m/s` | 16.00 | **15.15** (`-0.85`, `0: 낮음`) |
| `CHUNGNAM` | 2026-12-06 20:00 | 7.2 | 3.5 | `13.5°C → 13.0°C` | `2.5 → 3.0 m/s` | 16.92 | **16.70** (`-0.22`, `0: 낮음`) |
| `CHUNGBUK` | 2026-12-06 20:00 | 6.8 | 4.2 | `14.5°C → 14.0°C` | `0.3 → 3.0 m/s` | 16.78 | **15.81** (`-0.97`, `0: 낮음`) |
| `JEONBUK` | 2026-12-06 20:00 | 10.8 | 6.0 | `15.8°C → 15.0°C` | `3.5 → 2.0 m/s` | 15.00 | **14.23** (`-0.77`, `0: 낮음`) |
| `BUSAN` | 2026-12-06 20:00 | 10.6 | 6.2 | `13.7°C → 15.0°C` | `1.9 → 3.0 m/s` | 18.10 | **17.27** (`-0.83`, `0: 낮음`) |

### 6.2 PySpark 성능 프로파일링 및 캐시 효과
* **ETL `.cache()` 벤치마크 (`14,955건`):** Uncached `count()` **`2.105s`** → Cache Warmup `2.029s` → Cached Repeat `count()` **`0.172s`** (약 **12.2배** 단축), Parquet 파티션 쓰기 `1.094s`.
* **ML Stage별 프로파일링 (`best_respiratory_model_metadata.json`):**

| Stage | 소요 시간 (sec) | Python 힙 변화 (MB) | 피크 추적 메모리 (MB) |
| :--- | ---: | ---: | ---: |
| `1_load_and_feature_engineering` | 8.46 | +0.31 | 0.32 |
| `2_temporal_split` | 2.14 | +0.77 | 1.53 |
| `3_chronological_validation_tuning` | 82.79 | +0.30 | 0.53 |
| `4_final_fit_test_LinearRegression` | 2.45 | +0.05 | 0.18 |
| `4_final_fit_test_RandomForestRegressor` | 7.65 | +0.12 | 0.25 |
| `4_final_fit_test_GBTRegressor` | 18.38 | +0.17 | 0.30 |
| `6_generate_charts` | 4.05 | +7.97 | 8.16 |

### 6.3 자동화 검증 테스트 (`tests/test_pipeline.py`)
전체 **11/11 테스트 통과 (`237.09s`)** — AirKorea `"24:00"` 파싱·결측 토큰, JSON/XML/초단기예보/ASOS 파서, Exponential Backoff 및 API 키 마스킹, 대표 측정소 우선순위 고정, 분산 ETL(`lead(3)` 누수 없음 + KST `timestamp_ntz` 왕복 일치), 분류/회귀 학습·추론·4종 차트 생성, 실시간 1h 지연 조인 ETL, OHE 피처명 정렬 및 예보 부재 시 반올림 노이즈 제거(`0.0`), 동적 풍향 공간 이류 검증을 포함합니다.

---

## 7. 주요 트러블슈팅 및 엔지니어링 개선 성과

상세 기술 의사결정 내역(ADR-01~16)은 [project_decision_and_prompt_log.md](project_decision_and_prompt_log.md)에 수록되어 있으며, 핵심 트러블슈팅 6건은 다음과 같습니다.

| 문제 상황 | 원인 진단 | 해결 및 검증 결과 |
| :--- | :--- | :--- |
| **초기 모델이 기준선보다 낮은 성능 및 시간 누수** | `TrainValidationSplit` 내부 랜덤 셔플, Test-peeking, `is_weekend` 우연 상관, `PersistenceBaseline` 부재 | 시간순 70/15/15% 검증 분할, Delta 회귀 전환, 스퓨리어스 피처 제거 후 기준선 대비 RMSE `-14.5%` 입증 |
| **Feature Importance 1칸 밀림 + 노이즈 피처 노출** | `OneHotEncoder(keep, dropLast=False)`가 벡터 슬롯을 1칸 추가해 `extract_feature_names`와 불일치 + 반올림 `±0.005`의 350배 증폭 | `OneHotEncoderModel.categorySizes` 동적 검사 + 원시 `cur_di` 기반 델타 계산으로 정확히 `0.0` 정렬 |
| **7개 지역 ML Stage 4 학습 시 `OutOfMemoryError`** | 2GB 드라이버 힙에서 후보 3모델마다 `train_val_df` 전체 파이프라인 중복 적합 및 미해제 캐시 누적 | `spark.driver.memory=4g`, Stage 4 전처리 1회 통합 및 즉시 `unpersist()`로 2분 내 안정 완료 |
| **중복 예보 컬럼 제거 시 RF 검증 성능 미세 역전** | `fcst_*_3h` 중복 6개 제거 후 RF 기본 서브샘플(`onethird`)에서 분할 후보 감소로 선형 모델에 `0.0036` 차이 역전 | `featureSubsetStrategy="0.5"` 및 GBT `stepSize=0.05`/`subsamplingRate=0.8` 정규화로 최고 성능(`4.4870`) 복원 |
| **API 재시도 로그 키 노출 및 측정소 변동** | `requests` 예외 URL의 `serviceKey` 평문 노출, 실시간 응답 순서 의존으로 재실행마다 서울 측정소 변경 | `redact_sensitive_text()` 마스킹 + `REGION_CONFIG` 대표 도시대기 측정소 우선 선택 고정 |
| **Parquet/Pandas/차트 9시간 UTC/KST 표시 시차** | Spark 내부 `Asia/Seoul` 연산 결과를 Parquet에 UTC로 기록해 PyArrow/Pandas 조회 시 `-9시간` 편향 표시 | `timestamp_ntz` Parquet 저장 + `F.date_format` KST 직렬화로 `20:00 KST`·오존 피크 `16:00 KST` 완전 일치 |

---

## 8. 한계점 및 향후 발전 방향

### 8.1 현재 시스템의 한계점
1. **과거 ASOS 데이터의 3시간 예보 이력 부재:** 학습에 사용한 90일 ASOS 관측 데이터에는 과거 시점에 발표된 `getUltraSrtFcst` 예보가 포함되지 않아, 모델이 `fcst_*_delta` 가중치를 학습할 수 없었고 돌발 한파·강풍 시 급락 변동폭이 평균적으로 완만하게 예측되는 경향이 있습니다.
2. **고위험(`≥ 50`) 희소 구간에서의 RF vs GBT 트레이드오프:** 90일 가을~초겨울 실데이터 중 고위험 시간대가 36건(0.24%)으로 희소해, `RandomForestRegressor`는 오경보를 억제하며 높은 정밀도(`0.5000`)와 최저 RMSE(`4.4870`)를 달성했으나 고위험 재현율(`0.2286`)은 `GBTRegressor`(`0.3429`)보다 보수적입니다.
3. **계절적 대표성:** 90일 데이터(2026년 9월~12월)는 가을·초겨울 중심이므로 봄철 황사나 한여름 고농도 오존 에피소드가 충분히 포함되려면 1년 이상 누적 데이터가 필요합니다.

### 8.2 향후 발전 방향
1. **실시간 초단기예보 아카이빙 누적 학습:** 매시간 `--mode api`로 수집하는 `getUltraSrtFcst` 스냅샷이 누적되면 기상 급변 변화량(`fcst_wsd_delta`, `fcst_rain_flag`, `fcst_t1h_delta`)을 직접 학습해 급락 구간 변동폭 포착률을 한층 높일 수 있습니다.
2. **초미세먼지 고농도 권역(중국 발원지·수도권 전구물질) 및 앙상블 확장:** `RandomForest`의 안정적 오차 억제력과 `GBT`/`Quantile Regression`의 극단치 민감도를 결합한 스태킹·블렌딩 또는 고위험 경보 전용 이진 임계값 보정 적용.
3. **Spark Structured Streaming 전환 및 자동 스케줄링:** 현재 분리된 JSONL 마이크로 배치 입출력을 Kafka/파일 스트리밍 소스와 연동해 1시간 주기 자동 수집·추론·알림 서비스로 확장.

---

## 9. 결론 및 재현 가이드

본 프로젝트는 단순한 Mock 실험에 머무르지 않고 **7개 지역 × 90일 실제 공공 빅데이터(14,955건)**를 기반으로 데이터 누수, 기준선 미검증, 피처 인덱스 밀림, 메모리 병목, 보안 노출, 시간대 시차까지 실무 수준으로 진단하고 해결한 결과, **지속 예측 기준선 대비 테스트 RMSE 14.5% 감소(`5.2460 → 4.4870`), 3시간 변화량 설명력 `delta_r2 +0.2683`, 큰 변화 방향 선행 적중률 `81.8%`**를 달성했습니다. 또한 실시간 `getUltraSrtFcst` 연동 추론과 `pytest 11/11` 자동 검증까지 완비해 실운영 확장 기반을 마련했습니다.

### 전체 재현 명령어
```bash
# 1. 환경 및 테스트 검증 (11/11 통과)
.venv\Scripts\pytest.exe tests/ -v

# 2. 7개 지역 90일 실제 공공데이터 수집 -> ETL -> 학습 -> 배치 예측
.venv\Scripts\python.exe scripts/run_ingestion.py --mode history --days 90 --regions 인천,서울,경기,충남,충북,전북,부산
.venv\Scripts\python.exe scripts/run_etl.py --input data/raw --output data/processed/merged_env_data.parquet --horizon 3
.venv\Scripts\python.exe scripts/run_ml.py --mode train --data data/processed/merged_env_data.parquet --task regression --target-mode delta --tune --plot
.venv\Scripts\python.exe scripts/run_ml.py --mode predict --model data/models/best_respiratory_model --data data/processed/merged_env_data.parquet --output outputs/predictions/predictions.parquet

# 3. 실시간 +3h 추론 파이프라인 실행
.venv\Scripts\python.exe scripts/run_ingestion.py --mode api --regions 인천,서울,경기,충남,충북,전북,부산 --output-dir outputs/live_demo/raw
.venv\Scripts\python.exe scripts/run_etl.py --input outputs/live_demo/raw --output outputs/live_demo/processed/live_env_data.parquet --horizon 3 --inference-only
.venv\Scripts\python.exe scripts/run_ml.py --mode predict --model data/models/best_respiratory_model --data outputs/live_demo/processed/live_env_data.parquet --output outputs/live_demo/predictions/live_predictions.parquet
```
