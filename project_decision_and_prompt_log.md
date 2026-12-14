# 프로젝트 의사결정(ADR), 근거 및 사용 프롬프트 종합 기록

* **프로젝트명:** PySpark 기반 실시간 공공 환경 빅데이터 수집 및 호흡기 위험 예측 시스템
* **진행 기간:** 2026-12-06 ~ 2026-12-07 (KST)
* **최종 검증 상태:**
  * 실제 공공데이터 7개 지역(`인천, 서울, 경기, 충남, 충북, 전북, 부산`) × 90일(**14,955건**, 결측치 `0건`, KST 정합성 검증)
  * `RandomForestRegressor` (Delta 회귀) Held-out Test(`n=2,247`): `RMSE 4.4870` (기준선 `5.2460` 대비 **-14.5%**), `R² 0.6642`, 변화량 설명력 `delta_r2 +0.2683`, `|Δ| ≥ 5` 방향 선행 적중률 **81.8%**
  * 실시간 API 수집(`getUltraSrtNcst` + `getUltraSrtFcst`) → `--inference-only` ETL → `+3시간` 추론 검증 완료 (`outputs/live_demo/`)
  * 전체 자동화 테스트(`tests/test_pipeline.py`): **11/11 통과** (`pytest tests/ -v`)

---

## 1. 프로젝트 진화 타임라인 (Phase 0 ~ Phase 7)

```mermaid
flowchart LR
    P0["Phase 0: 명세 보완<br/>(Leakage/API 규칙)"] --> P1["Phase 1: 초기 구현<br/>(Phase 1~5 & Mock)"]
    P1 --> P2["Phase 2: API 연동<br/>(실시간 키 적용)"]
    P2 --> P3["Phase 3: 엄격 재평가<br/>(Baseline & Delta 도입)"]
    P3 --> P4["Phase 4: Mock 선행 고도화<br/>(예보+이류 모델링)"]
    P4 --> P5["Phase 5: 실데이터 전환<br/>(ASOS 30d -> 90d)"]
    P5 --> P6["Phase 6: 동적 풍향 이류<br/>(7개 지역 & 2단 차트)"]
    P6 --> P7["Phase 7: 보안·KST 마감<br/>(마스킹 & 11/11 검증)"]
```

| 단계 | 기간 (KST) | 프롬프트 | 핵심 목표 | 주요 전환 및 결과물 |
| :--- | :--- | :---: | :--- | :--- |
| **Phase 0** | 12-06 03:07~03:11 | `#1 ~ #2` | 구현 명세서 사전 감사 | Target Leakage 방지(`F.lead`), 4-class 지표 정합화, API 제약, JDK/Hadoop 런타임 명세 반영 |
| **Phase 1** | 12-06 03:20~15:02 | `#3 ~ #4` | 전체 시스템 초안 구현 | `.tools` 기반 Windows PySpark 환경 구축, Phase 1~5 전체 코드·CLI·테스트 작성 및 Mock 30일 검증 |
| **Phase 2** | 12-06 15:03~15:19 | `#5 ~ #11` | 실제 Open API 키 연동 및 첫 실행 점검 | 기상청 API `15084084` 채택, `.env` 설정 및 실시간 API 실행 후 클래스 불균형·스퓨리어스 피처·후행 현상 식별 |
| **Phase 3** | 12-06 15:20~16:43 | `#12 ~ #19` | 평가 엄밀화 및 시간 누수 완전 제거 | `PersistenceBaseline` 도입, Test-peeking 제거, Chronological 튜닝, `is_weekend` 제거, Delta 회귀 전환 |
| **Phase 4** | 12-06 16:44~16:57 | `#20 ~ #21` | 선행 예측 한계 진단 및 예보·이류 구조 도입 | 3시간 후행 추종 현상(`corr(pred, risk_t)=0.9935`) 진단 → `getUltraSrtFcst` + 풍상 이류 피처/시뮬레이션 도입 |
| **Phase 5** | 12-06 16:58~18:33 | `#22 ~ #25` | 100% 실제 공공데이터 전환(30d → 90d) | AirKorea `MONTH/3MONTH` + KMA ASOS(`getWthrDataList`) 수집기 구축, OHE 1칸 밀림·반올림 노이즈 수정, 90일 확장 |
| **Phase 6** | 12-06 18:34~19:50 | `#26 ~ #28` | 동적 풍향 이류 + 서해안 7개 지역 확장 | 서해안(`인천, 충남, 전북`) 포함 7개 지역 90일 수집, 동적 풍향 셀프조인 이류, 4GB 힙 OOM 해결, 2단 변화량 차트 |
| **Phase 7** | 12-06 19:51~12-07 18:46 | `#29 ~ #34` | 보안·재현성·KST 시차·문서 최종 마감 | API 키 마스킹, 중복 예보 컬럼 제거 + 트리 정규화, 대표 측정소 고정, KST `timestamp_ntz` 통일, 11/11 통과 |

---

## 2. 핵심 기술 의사결정 기록 및 근거 (ADR-01 ~ ADR-16)

### A. 아키텍처 & 실행 환경

#### ADR-01: Google Colab 대신 로컬 Windows PySpark + 포터블 툴체인 구축
* **결정 내용:** 학습·추론 전체를 로컬 `.venv` (CPython 3.11) + 프로젝트 내 포터블 `.tools/jdk-17` + `.tools/hadoop/bin/{winutils.exe,hadoop.dll}` 환경에서 실행하고, Windows 공백 경로를 8.3 단축 경로(`GetShortPathNameW`)로 자동 변환한다.
* **검토한 대안:** Google Colab(GPU/클라우드) 이관.
* **결정 근거:**
  1. 현재 데이터 규모(30일 `~2,800건` → 90일 7개 지역 `14,955건`)와 Spark ML(RF/GBT/Ridge)은 CPU 연산으로 전체 학습이 **2분 내외**에 끝나며 GPU 가속 이점이 거의 없다.
  2. 로컬 실행이 `data/raw`·`.env` API 키 관리 및 반복 디버깅·재실행 속도 면에서 훨씬 빠르다.
  3. Windows 공백 경로로 인한 `ClassNotFoundException: Public` 및 Hadoop `winutils` 부재 문제를 `spark_session.py`에서 자동 해결해 재현성을 확보했다.
* **관련 파일:** [src/processing/spark_session.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/processing/spark_session.py)

#### ADR-02: 공공 Open API 선정 및 학습(`--mode history`)·실시간 추론(`--mode api`) 2-트랙 분리
* **결정 내용:**
  * 기상청 API는 API허브 연계(`15139470`) 대신 공공데이터포털 일반 인증키(`15084084`, `VilageFcstInfoService_2.0`)를 사용하며, 초단기실황(`getUltraSrtNcst`)과 **초단기예보(`getUltraSrtFcst`)**를 함께 연동한다.
  * 모델 학습용 장기 이력은 AirKorea `getMsrstnAcctoRltmMesureDnsty` (`dataTerm=MONTH|3MONTH`) + 기상청 ASOS 시간자료(`15057210`, `getWthrDataList`)로 수집(`--mode history`)하고, 실시간 서비스는 `--mode api` + `run_etl.py --inference-only`로 분리한다.
* **검토한 대안:** 실시간 `--mode api`를 장기간 주기적 누적 후 학습하는 방식, 기압 필드 강제 유지.
* **결정 근거:**
  1. 동일 `DATA_GO_KR_API_KEY`(Decoding) 하나로 에어코리아와 기상청(`15084084` / `15057210`)을 모두 호출할 수 있다(`15139470` API허브 연계는 별도 인증 체계/도메인).
  2. 기상청 초단기실황 API 명세상 **기압 항목이 미제공**되므로 억지로 남기지 않고 6종 실황(`T1H, REH, RN1, VEC, WSD, PTY`)으로 정합화했다.
  3. 실시간 API 호출 시 AirKorea(`HH:00`)와 KMA(`~40분` 발표 지연으로 `HH-1:00`) 간 1시간 시차가 발생하고 날짜 파일 덮어쓰기(`"w"`)가 발생하므로, 시간별 파일 분할(`hourly_partition=True`)과 `--inference-only` 전용 1시간 허용 조인(`join_spatiotemporal_live`)이 필수적이다.
* **관련 파일:** [config/settings.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/config/settings.py), [src/ingestion/airkorea_client.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/ingestion/airkorea_client.py), [src/ingestion/kma_weather_client.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/ingestion/kma_weather_client.py), [src/processing/etl_pipeline.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/processing/etl_pipeline.py)

#### ADR-03: Spark 분산 보간 확장성 확보 및 7개 지역 학습 OOM(`Java heap space`) 해결
* **결정 내용:**
  * 결측치 전역 평균 보간에서 `Window.partitionBy()`(단일 파티션 셔플 병목)를 제거하고 분산 집계 `df.agg(*[F.avg(c)...]).first()`로 교체한다.
  * 7개 지역 학습 중 Stage 4에서 발생한 `OutOfMemoryError: Java heap space` 해결을 위해 `spark.driver.memory` 기본값을 `2g → 4g`로 상향하고, Stage 4(`train+val` 재학습)의 전처리 파이프라인(`OHE + VectorAssembler + StandardScaler`)을 3회 중복 실행에서 **1회 적합·변환**으로 통합하며 미사용 캐시를 즉시 `unpersist()`한다.
* **결정 근거:**
  1. `Window.partitionBy()`는 Spark 실행 시 `No Partition Defined` 경고와 함께 전체 데이터를 1개 태스크로 몰아 Big Data 분산 처리 원칙에 위배된다.
  2. 7개 지역 90일(`14,955건`, `~70+` 피처)을 2GB 힙에서 후보 3모델마다 `full_pipeline.fit(train_val_df)`로 반복 실행하자 RF Stage 4에서 힙이 고갈되었다. 전처리 1회 통합 + 캐시 즉시 해제 + 4GB 힙 적용 후 학습 시간이 **5분+ 크래시 → 약 2분(1m53s~2m20s) 안정 완료**로 개선되었다.
* **관련 파일:** [src/processing/etl_pipeline.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/processing/etl_pipeline.py), [src/ml/train_predict.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/ml/train_predict.py), [config/settings.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/config/settings.py)

---

### B. 데이터·타겟·평가 체계

#### ADR-04: Target Leakage 방지(`F.lead` + 시간 연속성 검증) 및 공공데이터 정규화
* **결정 내용:** 동일 시점 `t`의 피처로 같은 시점 `t`의 수식 점수를 예측하지 않고 `Window.partitionBy("region_code").orderBy("timestamp_hour")` + `F.lead(..., horizon=3)`로 **3시간 뒤 타겟**을 생성한다. 또한 결측 시간대가 있을 때 건너뛴 미래를 연결하지 않도록 `(unix_timestamp(lead_ts) - unix_timestamp(t)) == horizon * 3600` 연속성(`is_contiguous`)을 검증한다.
* **결정 근거:** 초기 명세대로 시점 `t` 라벨을 예측하면 모델이 CAI+DI 공식을 역산해 비현실적인 0.99+ 정확도를 얻게 된다. 또한 실제 데이터에서는 일부 측정 시간 누락이 발생하므로, 시간 차 검사 없이 `lead(3)`만 쓰면 4~10시간 뒤가 잘못 매칭되는 누수가 생긴다.
* **관련 파일:** [src/processing/etl_pipeline.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/processing/etl_pipeline.py)

#### ADR-05: 다중 분류 지표 정합화 및 `PersistenceBaseline` 기준선 의무 비교
* **결정 내용:**
  * PySpark `MulticlassClassificationEvaluator`는 `AUC-ROC`를 지원하지 않으므로, 기본 지표는 `Accuracy`, `Macro F1`, `Weighted F1/Precision/Recall`, `Confusion Matrix`를 사용하고, `AUC-ROC`는 이진 고위험 여부(`target_risk_level >= 2`) 파생 평가에만 사용한다.
  * 모든 검증·테스트 리포트와 `model_comparison.png`에 **`PersistenceBaseline`(현재 상태가 3시간 뒤에도 유지된다고 예측)**을 함께 평가·출력한다.
* **결정 근거:** Phase 1~2 초기 검토에서 `Accuracy=0.82`로 좋아 보이던 분류 모델을 지속 예측 기준선과 비교한 결과, 기준선(`Macro F1 0.4483`, `고위험 Recall 0.6882`)을 오히려 밑도는(`Macro F1 0.4386`, `Recall 0.4839`) 치명적 착시가 발견되었다. 기준선 비교 없이는 모델의 실질적 예측 가치를 입증할 수 없다.
* **관련 파일:** [src/ml/train_predict.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/ml/train_predict.py), [src/visualization/report_charts.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/visualization/report_charts.py)

#### ADR-06: 시간 누수 제거 — Chronological Hold-out(70/15/15%) & Validation-only 선정
* **결정 내용:** Spark `TrainValidationSplit`(내부 랜덤 분할로 미래 데이터 혼입)과 테스트 세트 기준 모델 선정(`test-peeking`)을 폐기하고, 타임스탬프 순으로 `Train(70%) / Val(15%) / Test(15%)`를 분할한 뒤 Validation 성능으로만 하이퍼파라미터와 최종 모델을 고른다.
* **결정 근거:** 기존 코드는 튜닝 시 미래 데이터를 학습 쪽에 섞고, 테스트 점수로 최종 모델을 뽑아 보고 수치를 낙관적으로 왜곡했다. 엄격한 시간순 검증-단일 테스트 평가만이 실제 운영 일반화 성능을 보장한다.
* **관련 파일:** [src/ml/train_predict.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/ml/train_predict.py)

#### ADR-07: 4-Class 등급 직접 분류에서 3시간 변화량(`target_risk_delta`) 회귀로 전환
* **결정 내용:** 기본 학습 태스크를 4단계 이산 분류(`0~3`)에서 **연속 변화량 예측(`--task regression --target-mode delta`, `target_risk_delta = target_risk_score - risk_score`)**으로 전환하고, `predicted_risk_score = clip(risk_score + pred_delta, 0, 100)`으로부터 파생 등급(`predicted_risk_level`)과 `delta_r2`를 함께 평가한다.
* **검토한 대안:** 가중치 기반 4-class 분류 유지, 절대 점수(`target_risk_score`) 직접 회귀.
* **결정 근거:**
  1. 25/50/75점 경계 주변의 1~2점 변동만으로도 분류 손실이 크게 흔들리고, 다수 클래스(`보통`) 불균형으로 지속 예측을 이기기 어렵다.
  2. 변화량(`delta`) 회귀는 `PersistenceBaseline`(= `delta 0` 예측, `delta_r2 ≈ 0`) 대비 모델이 미래의 **상승/하락 방향과 크기**를 실제로 얼마나 설명하는지 `delta_r2`로 직접 검증할 수 있다.
* **관련 파일:** [src/ml/train_predict.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/ml/train_predict.py)

---

### C. 피처 엔지니어링 & 선행 예측력 고도화

#### ADR-08: 스퓨리어스(우연 상관) 시간 피처 제거 및 순환 일주기 채택
* **결정 내용:** `day_of_week`, `is_weekend`, 선형 `hour`, `season`을 모델 입력 피처(`NUMERIC_FEATURE_COLS`/`CATEGORICAL_FEATURE_COLS`)에서 제외하고, 일주기 순환 변수 `hour_sin`, `hour_cos`만 사용한다.
* **결정 근거:** Mock 데이터 생성 코드에는 요일/주말 효과가 없었음에도 30일(주말 4회) 데이터에서 `day_of_week`(0.0705)와 `is_weekend`(0.0676)가 연속으로 중요도 1위를 차지해 우연한 에피소드 구간을 암기하는 과적합이 확인되었다.
* **관련 파일:** [src/ml/feature_engineering.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/ml/feature_engineering.py)

#### ADR-09: Mock → 100% 실제 공공데이터 전환 및 7개 지역 × 90일 확장
* **결정 내용:** Mock(30일) 검증 이후 100% 실제 공공데이터 파이프라인으로 전환하고, **30일(4개 지역, 2,792건)** → **90일(4개 지역, 8,546건)** → **90일(서해안 포함 7개 지역, 14,955건)**으로 단계적 확장했다.
* **결정 근거:**
  1. 30일 실데이터(`12/01~12/05` 테스트)에서는 고위험(`≥50`) 시간대가 **0건**이라 고위험 예측 평가가 불가능했고, 샘플 수(학습 1,952건) 부족으로 비선형 모델이 선형 모델에 밀렸다.
  2. 90일 확장으로 고위험 테스트 에피소드(20~35건)와 충분한 시계열 패턴을 확보했으며, 기존 4개 지역 중 가장 서쪽이던 `SEOUL`에 서해안 풍상 관문(`인천, 충남, 전북`) 데이터를 공급해 실제 서풍 유입 신호를 확보했다.
* **관련 파일:** [scripts/run_ingestion.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/scripts/run_ingestion.py), [config/settings.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/config/settings.py)

#### ADR-10: 고정 풍상 지역 → PySpark 분산 셀프 조인 기반 동적 풍향 벡터 이류 피처
* **결정 내용:** 고정 목록(`UPWIND_REGION_CODES`)만 평균내던 방식에 더해, 매 시각 `t`마다 각 지역의 실시간 풍향(`vec`)·풍속(`wsd`)과 타 지역 격자 좌표(`nx, ny`)를 Catalyst `create_map` + 분산 셀프 조인으로 결합해 11종 동적 이류 피처(`wind_u`, `wind_v`, `neighbor_*_idw`, `wind_upwind_*`, `wind_upwind_*_diff`, `wind_advection_*_flux`)를 생성한다.
* **검토한 대안:** 트리 깊이/반복수 등 모델 복잡도만 키우는 방식.
* **결정 근거:**
  1. 선행 예측 한계의 근본 원인은 모델 복잡도가 아니라 **서울 서쪽 풍상 입력 데이터 부재**였으므로, 모델만 키워도 없는 신호를 만들 수 없다.
  2. 동적 풍향 이류 피처 + 7개 지역 확장 후 **`wind_advection_risk_flux`와 `wind_upwind_risk_diff`가 실제 Feature Importance 상위 15위 안에 진입**했고, 전체 테스트 `delta_r2`가 `0.1944 → 0.2683`, 경기 지역 변화량 상관계수가 `0.387 → 0.744`(RMSE `-23.2%`)로 크게 도약했다.
* **관련 파일:** [src/ml/feature_engineering.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/ml/feature_engineering.py)

#### ADR-11: 과거 ASOS 중복 예보 원시 컬럼 제거 및 트리 모델 정규화
* **결정 내용:**
  * 모델 입력 피처에서 원시 예보 컬럼(`fcst_t1h_3h`, `fcst_reh_3h`, `fcst_rn1_3h`, `fcst_wsd_3h`, `fcst_discomfort_index`, `fcst_stagnation_interaction`)을 제외하고 **변화량/강수 피처만 유지**(`fcst_*_delta`, `fcst_stagnation_delta`, `fcst_rain_flag`, `fcst_washout_interaction`)한다.
  * 동시에 RF `featureSubsetStrategy="0.5"`, `numTrees=[40, 80]`, GBT `stepSize=0.05`, `subsamplingRate=0.8` 정규화를 적용한다.
* **결정 근거:**
  1. 과거 ASOS에는 예보가 없어 `fcst_t1h_3h == t1h`로 중복되며 `feature_importance.png`에 사실상 동일한 변수가 상위권에 중복 노출되었다.
  2. 중복 컬럼 6개를 제거하자 RF 기본 `featureSubsetStrategy='onethird'` 하에서 검증 RMSE가 `0.0036` 차이로 선형 모델에 밀려 테스트 RMSE가 `4.49 → 4.76`으로 후퇴하는 현상이 관찰되었고, `featureSubsetStrategy="0.5"` 및 정규화 그리드 보완을 통해 중복 없는 깔끔한 피처 중요도와 최고 성능(`RMSE 4.4870, delta_r2 +0.2683`)을 동시에 달성했다.
* **관련 파일:** [src/ml/feature_engineering.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/ml/feature_engineering.py), [src/ml/train_predict.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/ml/train_predict.py)

---

### D. 버그 수정, 보안, 시각화 및 시간대 정합성

#### ADR-12: OHE `Off-by-1` 피처명 밀림 및 `fcst_di_delta` 반올림 노이즈 수정
* **결정 내용:**
  * `extract_feature_names()`가 `StringIndexerModel`만 보지 않고 `OneHotEncoderModel.categorySizes`/`dropLast`/`handleInvalid`를 직접 읽어 벡터 길이(`65`/`74`)와 1:1 일치하도록 수정하고, 불일치 시 예외를 발생시키도록 검증을 추가한다.
  * `fcst_di_delta`를 소수 둘째 자리 반올림된 `discomfort_index`가 아닌 원시 불쾌지수 수식(`cur_di`) 기준으로 빼서 예보 부재 시 정확한 `0.0`이 되도록 수정한다.
* **결정 근거:** 30일 실데이터 검토 시 예보가 없는 ASOS 데이터에서 `fcst_t1h_delta`가 중요도 상위에 뜨고, `fcst_washout_interaction`과 `national_pm25_mean`의 계수가 6자리까지 일치(`0.337751`)하는 이상 현상을 역추적한 결과, `StringIndexer(keep)` + `OneHotEncoder(keep, dropLast=False)`가 invalid 슬롯을 1칸 더 추가해 **모든 수치 피처 이름이 1칸씩 밀리고**, `±0.005` 반올림 오차가 `StandardScaler`로 ~350배 증폭되고 있던 버그를 찾아냈다.
* **관련 파일:** [src/ml/feature_engineering.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/ml/feature_engineering.py), [src/ml/train_predict.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/ml/train_predict.py)

#### ADR-13: 2단 변화량 차트 개편 및 단독 `report_charts.py` 테스트 구간 통일
* **결정 내용:** `actual_vs_predicted_trend.png`를 **상단(위험 지수 추이) + 하단(실제 3h 변화량 막대 vs 예측 3h 변화량 + 상관계수·적중률 배지)** 2단 구성으로 개편하고, 메타데이터 `test_start_timestamp`를 이용해 `report_charts.py` 단독 실행 시 기본 `--split test`로 테스트 구간만 필터링한다.
* **결정 근거:** 절대값 그래프만 보면 급변 시 평균 회귀 축소 때문에 모델이 단순히 3시간 후행하는 것처럼 오해되기 쉽고, `report_charts.py` 단독 실행 시 Train 데이터까지 섞여 인샘플 과대 수치가 배지에 찍히는 문제를 막기 위함이다.
* **관련 파일:** [src/visualization/report_charts.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/visualization/report_charts.py)

#### ADR-14: 보안(API 키 마스킹) 및 실험 재현성(대표 측정소 우선순위 고정) 강화
* **결정 내용:** HTTP 재시도 경고 및 예외 메시지의 `serviceKey`/`api_key` 값을 `***REDACTED***`로 마스킹(`redact_sensitive_text`)하고, `AirKoreaClient.fetch_region_history()`에서 `REGION_CONFIG`의 대표 도시대기 측정소를 1순위로 선택하도록 고정한다.
* **결정 근거:** 네트워크 오류 시 `requests` 예외 문자열에 전체 인증키가 노출되는 보안 위험과, 90일 재실행마다 서울 측정소가 `(중구, 한강대로, 종로구)` vs `(서초구, 도산대로, 강남대로)`로 달라져 baseline/성능이 흔들리는 비재현성을 제거했다.
* **관련 파일:** [src/ingestion/\_\_init\_\_.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/ingestion/__init__.py), [src/ingestion/airkorea_client.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/ingestion/airkorea_client.py)

#### ADR-15: 실시간 운영 경로 격리 검증 (`outputs/live_demo/`)
* **결정 내용:** 학습용 `data/raw`를 오염시키지 않기 위해 별도 출력 경로(`--output-dir outputs/live_demo/raw`)를 사용해 `--mode api` → `run_etl.py --inference-only` → `run_ml.py --mode predict` 실시간 엔드투엔드 파이프라인을 검증한다.
* **결정 근거:** Phase 2에서 `--mode api`를 `data/raw/`에 직접 실행해 Mock 파일이 덮어씌워진 교훈을 반영해 학습 데이터와 실시간 추론 데모 경로를 격리했다.
* **관련 파일:** [scripts/run_ingestion.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/scripts/run_ingestion.py), [outputs/live_demo/predictions/live_predictions.parquet](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/outputs/live_demo/predictions/live_predictions.parquet)

#### ADR-16: Parquet · Pandas · 차트 9시간 UTC/KST 표시 시차 해소 및 `.env.example` 동기화
* **결정 내용:** Parquet 저장 시 `timestamp_hour`를 `timestamp_ntz`로 캐스팅하고, `test_start_timestamp`·차트용 DataFrame·CSV 내보내기에 `F.date_format(..., "yyyy-MM-dd HH:mm:ss")` (Spark 세션 타임존 `Asia/Seoul`)을 적용하며, `.env.example`의 `SPARK_DRIVER_MEMORY`를 `4g`로 맞춘다.
* **결정 근거:** Spark는 내부적으로 `Asia/Seoul` 시간대로 계산하되 Parquet에는 UTC 인스턴스로 기록하므로, Pandas/PyArrow 조회 시 모든 시각이 `-9시간` 이르게(`20:00 KST → 11:00`, 오존 피크 `07:00`) 표시되는 문제가 확인되었다. 수정 후 Parquet·메타데이터·실시간 예측·차트 X축이 모두 정확한 KST(`20:00`, 오존 피크 `16:00`)로 일치한다.
* **관련 파일:** [src/processing/etl_pipeline.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/processing/etl_pipeline.py), [src/ml/train_predict.py](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/src/ml/train_predict.py), [.env.example](file:///c:/Real-Time%20Public%20Environmental%20Big%20Data%20Collection%20and%20Respiratory%20Risk%20Prediction%20System%20Based%20on%20PySpark/.env.example)

---

## 3. 단계별 정량 성능 및 데이터 진화 비교

### 3.1 마일스톤별 Held-out Test 성능 비교

| 단계 | 데이터셋 (테스트 건수) | 선정 모델 | 기준선 RMSE → 모델 RMSE | R² (설명력) | 변화량 `delta_r2` | 주요 변화 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Phase 1~2** | Mock 30일 4지역 (분류, n=428~432) | `RandomForestClassifier` | (분류 Accuracy `0.7708`) | – | – | `PersistenceBaseline` 대비 Macro F1(`0.4386 < 0.4483`) 열세 발견 |
| **Phase 3~4** | Mock 30일 4지역 (Delta 회귀, n=432) | `RandomForestRegressor` | `9.2998 → 5.6672` (`-39.1%`) | `0.733 → 0.901` | `+0.629` | Delta 회귀 전환 + 예보·이류 모사(단, Mock 합성 신호 특성 반영) |
| **Phase 5a** | **실데이터 30일 4지역 (n=420)** | `LinearRegression` | `4.6359 → 4.1251` (`-11.0%`) | `0.583 → 0.670` | `+0.202` | **100% 실제 공공데이터** 첫 검증 (단, 테스트 고위험 0건·소규모) |
| **Phase 5b** | **실데이터 90일 4지역 (n=1,284)** | `RandomForestRegressor` | `5.8915 → 5.2875` (`-10.3%`) | `0.477 → 0.579` | `+0.194` | 90일 확장으로 비선형 RF 우위 확인 및 고위험 20건 포함 |
| **Phase 6~7** | **실데이터 90일 7지역 + 풍상 이류 (n=2,247)** | **`RandomForestRegressor`** | **`5.2460 → 4.4870` (`-14.5%`)** | **`0.541 → 0.664`** | **`+0.268`** | 동적 풍향 이류 11종 + 중복 피처 제거 + `0.5` 서브샘플링 + KST 통일 |

### 3.2 최종 7개 지역별 Test 성능 및 한계점 (n=321/지역)

| 지역 | `Persistence RMSE` → 모델 RMSE (감소율) | 3h 변화량 상관계수 (`delta_corr`) | 해석 |
| :--- | :---: | :---: | :--- |
| **`GYEONGGI`** | `5.835 → 4.480` (**`-23.2%`**) | **`0.744`** | 인천·충남 서해안 풍상 유입 피처 추가 효과를 가장 크게 받음 (Phase 5b `0.387` → `0.744`) |
| **`CHUNGBUK`** | `4.831 → 4.004` (**`-17.1%`**) | **`0.602`** | 서쪽 수도권·충남 이류 신호의 내륙 전파 포착 |
| **`SEOUL`** | `6.441 → 5.522` (**`-14.3%`**) | **`0.565`** | `|Δ| ≥ 5` 큰 변화 방향 적중률 `72.1%` 달성 |
| **`BUSAN`** | `4.308 → 3.782` (**`-12.2%`**) | `0.493` | 30일 데이터(`-1.1%`) 대비 장기·다지역 학습으로 크게 안정화 |
| **`JEONBUK`** | `4.168 → 3.676` (`-11.8%`) | `0.480` | 신규 서해안 남부권 안정적 예측 |
| **`CHUNGNAM`** | `4.960 → 4.441` (`-10.5%`) | `0.493` | 서해안 유입 관문 역할 수행 |
| **`INCHEON`** | `5.766 → 5.177` (`-10.2%`) | `0.457` | 수도권 최서단 관문 지역 |

* **솔직한 물리적·통계적 한계 (명시 사항):**
  1. **과거 ASOS의 3시간 예보 부재:** 과거 학습용 ASOS API에는 3시간 예보 이력이 없어 돌발 한파·강풍으로 먼지가 급락하는 구간에서 변동폭이 실제보다 보수적(축소)으로 예측된다.
  2. **RF vs GBT 고위험 민감도 트레이드오프:** 최종 Test에서 `RandomForestRegressor`가 전체 오차(`RMSE 4.4870`, `delta_r2 +0.2683`, 정밀도 `0.500`)에서 1위인 반면, 고위험(`≥50`, 35건) 재현율은 `GBTRegressor`(`0.343`)가 RF(`0.229`)보다 높다.

---

## 4. 사용 프롬프트 전체 기록 (Prompts #1 ~ #34)

모든 프롬프트는 실제 세션 타임라인(KST) 순서로 정리했으며, 인증키나 개인 환경변수가 포함되지 않도록 마스킹 처리했습니다.

### Phase 0: 명세 검토 및 사전 보완 (12-06 03:07 ~ 03:11)
| 번호 | 시각 (KST) | 사용 프롬프트 (원문) | 의도 및 도출된 핵심 결정 |
| :---: | :--- | :--- | :--- |
| **#1** | 12-06 03:07 | `readme.md를 읽고 보완할 점 있나 검토해줘` | 초기 명세의 Target Leakage(`t` 시점 예측), 4-class `AUC-ROC` 불일치, `CrossValidator` 시간 누수, 공공 API 실무 제약 식별 |
| **#2** | 12-06 03:10 | `전부반영해줘` | 1~6번 보완 항목 전체를 `project_implementation_readme.md`에 반영 (ADR-01, ADR-04, ADR-05 기초 확립) |

### Phase 1: 전체 코드 구현 및 Mock 자가 검증 (12-06 03:20 ~ 15:02)
| 번호 | 시각 (KST) | 사용 프롬프트 (원문) | 의도 및 도출된 핵심 결정 |
| :---: | :--- | :--- | :--- |
| **#3** | 12-06 03:20 | *(아래 접힌 블록 참조 — Phase 1~5 단계별 구현 및 자가 검증 마스터 프롬프트)* | `.tools` 기반 JDK/Hadoop 자동 탐색, 8.3 단축경로 우회, Phase 1~5 전체 모듈 및 테스트 구현, Mock 30일 End-to-End 검증 |
| **#4** | 12-06 03:20 | *(프롬프트 #3과 동일 내용 재전송)* | 동일 작업 연속 수행 확인 |

<details>
<summary><b>프롬프트 #3 원문 펼치기</b></summary>

```markdown
현재 워크스페이스에 있는 `project_implementation_readme.md`를 정독하고, 문서에 명시된 아키텍처, 디렉터리 구조, 구현 명세 및 체크리스트에 따라 프로젝트 전체 코드를 단계별로 구현해 줘.

### 작업 수행 원칙
1. **명세 엄수:** `project_implementation_readme.md`의 3번(디렉터리 구조), 4번(상세 구현 명세), 5번(CLI 인터페이스)을 정확히 따를 것. 임의로 모듈 경로나 CLI 옵션을 변경하지 말 것.
2. **핵심 제약사항 준수:**
   - **Ingestion:** `.env.example`에 공공데이터포털 Decoding 키 안내 포함, `"24:00"` 타임스탬프 익일 `00:00` 변환, 결측 문자열(`-`, `통신장애` 등) `null` 정규화, Exponential Backoff 재시도, `--mode mock --days 30` 현실적 시공간 패턴 더미 데이터 생성기 구현.
   - **ETL (`src/processing/`):** 명시적 `StructType` 스키마 사용, `.toPandas()` 변환 없이 Spark `Window` 함수로 분산 결측 보간 및 시도(`region_code`)·시간(`timestamp_hour`) 단위 집계 후 조인. Target Leakage 방지를 위해 `F.lead(..., horizon)` 기반의 미래 시점 타겟(`target_risk_score`, `target_risk_level`) 생성 및 `.cache()` 적용.
   - **ML (`src/ml/`):** 시간 순서 기반 Train/Val/Test 분할, `TrainValidationSplit` + `ParamGridBuilder` 튜닝, 분류(`Accuracy`, `Weighted F1/Precision/Recall`, `Confusion Matrix`) 및 회귀(`RMSE`, `MAE`, `R2`) 평가, `--mode predict` 추론 파이프라인 구현.
   - **시각화 및 프로파일링 (`src/visualization/`):** OS별 한글 폰트 자동 설정 및 `axes.unicode_minus = False` 적용, Spark Action 기준 Stage 소요 시간 및 `.cache()` 전후 비교 로깅.
3. **코드 품질:** 모든 주요 함수에 타입 힌트(Type Hints)와 간단한 docstring을 작성하고, `placeholder`나 `TODO` 없이 실행 가능한 완전한 코드로 작성할 것.

### 단계별 구현 및 검증 순서
아래 순서대로 파일을 생성하고, 각 단계 완료 시 진행 상황을 짧게 보고해 줘.
- **Phase 1:** 기본 설정 파일(`.gitignore`, `requirements.txt`, `.env.example`, `config/settings.py`) 생성
- **Phase 2:** `src/ingestion/` 및 `scripts/run_ingestion.py` 구현
- **Phase 3:** `src/processing/` 및 `scripts/run_etl.py` 구현
- **Phase 4:** `src/ml/`, `src/visualization/` 및 `scripts/run_ml.py` 구현
- **Phase 5:** `tests/test_pipeline.py` 작성

### 최종 자가 검증 (구현 완료 후 반드시 실행)
모든 구현이 끝나면 터미널에서 아래 명령어를 순차적으로 실행해 에러가 없는지 검증하고, 에러 발생 시 직접 수정해 줘.
1. `python scripts/run_ingestion.py --mode mock --days 30`
2. `python scripts/run_etl.py --input data/raw --output data/processed/merged_env_data.parquet --horizon 3`
3. `python scripts/run_ml.py --mode train --data data/processed/merged_env_data.parquet --task classification --tune --plot`
4. `python scripts/run_ml.py --mode predict --model data/models/best_respiratory_model --data data/processed/merged_env_data.parquet --output outputs/predictions/predictions.parquet`
5. `pytest tests/`

지금 바로 `project_implementation_readme.md`를 읽고 Phase 1부터 시작해 줘.
```

</details>

### Phase 2: 실제 Open API 연동 및 초기 실행 점검 (12-06 15:03 ~ 15:19)
| 번호 | 시각 (KST) | 사용 프롬프트 (원문) | 의도 및 도출된 핵심 결정 |
| :---: | :--- | :--- | :--- |
| **#5** | 12-06 15:03 | `실행 해보려고 하는데 step별로 안내해줘` | 사용자 실행 단계 안내(`.env` 설정, 수집 → ETL → 학습 → 예측) |
| **#6** | 12-06 15:05 | `어떤 OpenAPI키 사용해야 돼?` | 에어코리아 + 기상청 단기예보 `Decoding` 인증키 1종 사용 안내 |
| **#7** | 12-06 15:07 | `기상청_단기예보 조회서비스(기상청API허브 연계) 이거 쓰면되나` | API허브 연계(`15139470`)는 엔드포인트·인증이 달라 일반 `기상청_단기예보` 신청 안내 |
| **#8** | 12-06 15:10 | `https://www.data.go.kr/data/15084084/openapi.do` / `둘 중 뭐써야되나?` | `15084084` 확인 및 API 선택 확정 (ADR-02) |
| **#9** | 12-06 15:11 | `https://www.data.go.kr/data/15139470/openapi.do` | `15084084` vs `15139470` 비교 질문 → `15084084` 최종 확정 |
| **#10** | 12-06 15:13 | `python scripts/run_ingestion.py --mode api --regions 서울,경기,충북,부산` 실행 후 `.env` placeholder 트레이스백 붙여넣기 | `.env` 미복사/미입력 상태 해결 및 실제 Decoding 키 적용 안내 |
| **#11** | 12-06 15:18 | `step다 수행했어 분석 검토 해줘` | 클래스 불균형(`고위험 Recall 39.8%`), `day_of_week` 과적합, 3h 후행 추종, `--mode api` 덮어쓰기·1h 시차 발견 |

### Phase 3: 평가 엄밀화 및 시간 누수 완전 제거 (12-06 15:20 ~ 16:43)
| 번호 | 시각 (KST) | 사용 프롬프트 (원문) | 의도 및 도출된 핵심 결정 |
| :---: | :--- | :--- | :--- |
| **#12** | 12-06 15:20 | `1번부터 3번까지 차례대로 보완` | 클래스 가중치(`weightCol`), 시간별 JSONL 분할 + `--inference-only` 1h 지연 조인, 차트 UI 보완 |
| **#13** | 12-06 15:33 | `모델학습을 코랩에서 진행할 필요는 없지?` | 로컬 PySpark CPU 실행으로 충분함을 확인 (ADR-01 확정) |
| **#14** | 12-06 15:34 | `결과 분석 및 검토 다시 수행해줘` | 첫 번째 재분석 요청 (중단 후 #15로 재요청) |
| **#15** | 12-06 15:36 | `결과 분석 및 검토` | **결정적 전환점:** 지속 예측 기준선 비교 시 모델이 Macro F1에서 밀림, Test-peeking·랜덤 TVS 시간 누수·`is_weekend` 우연 상관·`Window.partitionBy()` 경고 적발 |
| **#16** | 12-06 15:40 | `1번부터 5번까지 전부 반영` | 기준선 필수 포함, Validation-only 선정, Chronological 튜닝, 스퓨리어스 피처 제거, Delta 회귀 전환(ADR-03, ADR-05, ADR-06, ADR-07, ADR-08) |
| **#17** | 12-06 16:20 | `Clean stale files, update tests, and run full verification 다시 수행` | 구버전 `predictions.csv` 정리 및 전체 `pytest` 7/7 재검증 |
| **#18** | 12-06 16:42 | `일주일 간격으로 한 이유가 있어?` | 차트 X축 눈금 간격(`matplotlib` 자동 날짜 간격) 관련 확인 질문 |
| **#19** | 12-06 16:42 | `데이터가 10일치까지만 있던데 raw에` | `predictions`에 비해 `raw`가 10일치처럼 보인 원인(이전 실행 날짜와 30일치 구성) 설명 및 확인 |

### Phase 4: 선행 예측력 진단 및 예보·이류 고도화 (12-06 16:44 ~ 16:57)
| 번호 | 시각 (KST) | 사용 프롬프트 (원문) | 의도 및 도출된 핵심 결정 |
| :---: | :--- | :--- | :--- |
| **#20** | 12-06 16:44 | `실제값 vs 예측값 보니까 제대로 예측하진 못하는 것 같은데` | 예측선이 현재값(`corr=0.9935`)에 묶여 평균 회귀 축소만 하는 한계 정량 진단 |
| **#21** | 12-06 16:45 | `1번으로 업그레이드해봐` | 기상청 초단기예보(`getUltraSrtFcst`) 3h 선행 피처 + 서→동 공간 이류 피처/시뮬레이션 도입 |

### Phase 5: 100% 실제 공공데이터 전환 — 30일 → 90일 (12-06 16:57 ~ 18:33)
| 번호 | 시각 (KST) | 사용 프롬프트 (원문) | 의도 및 도출된 핵심 결정 |
| :---: | :--- | :--- | :--- |
| **#22** | 12-06 16:57 | `지금 학습에 mock데이터 쓴거야?` | 학습 데이터가 `--mode mock` 30일치였음을 투명하게 확인하고 100% 실데이터 수집 방안 제시 |
| **#23** | 12-06 16:58 | `첫번째방법으로 진행해줘` | `--mode history` 구현: AirKorea(`dataTerm=MONTH|3MONTH`) + 기상청 ASOS 시간자료(`15057210`) 연동 (ADR-02, ADR-09) |
| **#24** | 12-06 17:54 | `실행했고 검토해봐` | 사용자 ASOS API 신청 후 30일 실데이터(`2,792건`) 첫 검증 → `LinearRegression RMSE 4.64→4.13`, `extract_feature_names` 1칸 밀림·반올림 노이즈 버그 2건 발견 |
| **#25** | 12-06 17:59 | `버그 2건 수정하고 90일치 확장까지 진행해서 재검증해` | OHE 1칸 밀림 & `fcst_di_delta` 노이즈 수정 + **90일 실데이터(8,546건)** 수집 → `RandomForest` 부상(`RMSE 5.89→5.29`, 전 지역 개선) |

### Phase 6: 동적 풍향 공간 이류 + 서해안 7개 지역 확장 (12-06 18:34 ~ 19:50)
| 번호 | 시각 (KST) | 사용 프롬프트 (원문) | 의도 및 도출된 핵심 결정 |
| :---: | :--- | :--- | :--- |
| **#26** | 12-06 18:34 | `actual_vs_predicted_trend.png보니까 선행예측을 못하고 있는 것으로 보이는데` | 실데이터에서도 변동폭 37% 축소·`corr(actual(t), pred(t+3h))=0.968` 후행 착시 + 서울 서쪽 풍상 부재 원인 정량 진단 |
| **#27** | 12-06 18:39 | `추천방향은 어떤 쪽이야?` | **1번(서해안 풍상 확장 + 동적 풍향 이류) + 3번(2단 변화량 차트)** 조합 추천 및 근거 설명 |
| **#28** | 12-06 18:40 | `그 방향으로 진행하자` | 7개 지역(`인천,서울,경기,충남,충북,전북,부산`) 90일 수집(`14,955건`), 동적 풍향 이류 11종, 4GB 힙 OOM 해결, 2단 차트 완성 (`delta_r2 +0.266`) |

### Phase 7: 전수 감사, 보안·정규화·KST 시차 최종 마감 (12-06 19:51 ~ 12-07 18:46)
| 번호 | 시각 (KST) | 사용 프롬프트 (원문) | 의도 및 도출된 핵심 결정 |
| :---: | :--- | :--- | :--- |
| **#29** | 12-06 19:51 | `더 개선할 부분은 없는지 검토` | API 키 로그 평문 노출, 중복 예보 컬럼, 측정소 비재현성, 단독 차트 Train 혼입, README 미동기화, 실시간 추론 데모 미수행 6건 도출 |
| **#30** | 12-06 19:53 | `1~6 전부 반영` | 1~6번 전체 반영 (마스킹, 중복 제거+RF/GBT 정규화로 `RMSE 4.4870 / delta_r2 +0.2683` 달성, 대표 측정소 고정, 실시간 데모 완료, README 최신화) |
| **#31** | 12-07 18:24 | `현재까지 진행 사항 검토 부탁해` | 서버 재시작 후 타임스탬프 KST/UTC(-9시간) 시차 점검 착수 |
| **#32** | 12-07 18:26 | `현재까지 진행 사항 검토 이어서 부탁해` | 전체 재검토 완료: Parquet/Pandas/차트 9시간 시차 이슈 + `.env.example` `2g` 불일치 2건 최종 색출 |
| **#33** | 12-07 18:29 | `마무리해줘` | `timestamp_ntz` & `F.date_format` KST 통일, `.env.example` `4g` 동기화, 전 산출물 재생성, `pytest 11/11` 최종 통과 |
| **#34** | 12-07 18:46 | `지금까지 결정사항들과 결정 근거, 사용 프롬프트 정리한 문서 만들어줘` | 본 종합 문서(`project_decision_and_prompt_log.md`) 작성 |

---

## 5. 프롬프트 활용 및 엔지니어링 회고

이 프로젝트의 품질을 결정적으로 끌어올린 것은 거창한 1회성 프롬프트보다 **단계별 비판적 검토 프롬프트**였습니다.

1. **"구현 전 명세 선검토" (`#1 → #2 → #3`):** 코드 작성 전 `readme.md`를 먼저 검토시켜 Target Leakage와 PySpark API 불일치를 구현 전에 차단했다.
2. **"차트와 결과 수치에 대한 회의적 검증" (`#15`, `#20`, `#26`):** "제대로 예측하지 못하는 것 같다"는 직관적 피드백을 정량 지표(`PersistenceBaseline`, `corr(pred, risk_t)`, 변화량 폭 축소율, 방향 적중률)로 확인하면서 평가 누수를 제거하고 실질적인 피처 공학(동적 풍향 이류)으로 연결했다.
3. **"데이터 원천 투명성 확인" (`#22 → #23 → #25`):** Mock 데이터 한계를 넘기 위해 `100% 실제 공공데이터 30일 → 90일 → 7개 지역`으로 확장해 실제 대기 이류 현상을 검증했다.
4. **"마감 전 다층 감사" (`#29`, `#31~#32`):** 기능이 동작한 뒤에도 "더 개선할 부분은 없는지" 재검토를 요청함으로써 OHE 1칸 밀림, 반올림 노이즈 증폭, API 키 로그 노출, UTC/KST 9시간 시차 등 발견하기 어려운 실무 버그까지 모두 해결할 수 있었다.
