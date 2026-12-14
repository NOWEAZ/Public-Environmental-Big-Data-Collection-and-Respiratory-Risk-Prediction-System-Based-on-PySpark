# PySpark 기반 실시간 공공 환경 빅데이터 수집 및 호흡기 위험 예측 시스템

에어코리아 대기오염 정보와 기상청(초단기실황·초단기예보·ASOS) 실데이터를 PySpark로 분산 정제하고, **동적 풍향 이류(Advection) 피처와 3시간 변화량(Delta) 회귀**를 결합해 **+3시간 뒤 호흡기 건강 위험 지수(`0~100점`)**를 선행 예측하는 엔드투엔드 빅데이터 파이프라인입니다.

---

## 핵심 성과 (실제 공공데이터 7개 지역 × 90일, 14,955건)

| 평가 항목 | 결과 | 비고 |
| :--- | :--- | :--- |
| **Test RMSE** | **4.49** (`-14.5%`) | 지속 예측 기준선(`5.25`) 대비 개선, 경기 최대 **`-23.2%`** (`5.84 → 4.48`) |
| **설명력 ($R^2$ / $\Delta R^2$)** | **`0.664` / `+0.268`** | 파생 4단계 등급 정확도 **`82.78%`** (실제-예측 상관계수 `0.817`) |
| **방향 선행 적중률** | **`81.8%` / `85.5%`** | 전체 7개 지역 $\lvert\Delta\rvert \ge 5$ (`81.8%`), 급변 $\lvert\Delta\rvert \ge 8$ (`85.5%`), 서울 단독 `72.1%` |
| **PySpark 최적화 & 품질** | **`12.2배` 가속 · `11 / 11`** | `.cache()` 반복 조회 `2.105s → 0.172s`, `pytest` 자동화 회귀 테스트 전체 통과 |

---

## 주요 결과 시각화

| 모델별 성능 비교 (Held-out Test) | 서울 3시간 선행 추이 및 변화량 진단 |
| :---: | :---: |
| ![모델별 성능 비교](outputs/charts/model_comparison.png) | ![실제값 vs 예측값 추이](outputs/charts/actual_vs_predicted_trend.png) |

---

## 시스템 아키텍처 & 핵심 기술

```text
[Track 1: 장기 학습]  AirKorea(3MONTH) + KMA ASOS(90일) ─▶ PySpark 분산 ETL ─▶ Parquet(Snappy) ─▶ Spark ML 학습/검증
[Track 2: 실시간 추론] AirKorea 실시간 + KMA 실황/초단기예보 ─▶ 1h 지연 허용 조인(--inference-only) ─▶ +3h 위험 예측
```

* **동적 풍향 이류 11종 & Delta 회귀:** PySpark 셀프 조인으로 매 시각 풍향 벡터와 서해안 풍상 관문(인천·충남·전북)을 결합하고, `target_risk_delta = risk(t+3h) - risk(t)`를 예측해 후행 착시를 해소했습니다.
* **누수 차단 & 분산 보간:** `.toPandas()` 병목 없이 Spark `Window` 3단계 보간을 수행하고, `F.lead(3)` + 시간 연속성(`is_contiguous`) 검증 및 엄격한 시간순 `70/15/15%` 분할(Validation-only 모델 선정)을 적용했습니다.
* **운영 안정성:** `timestamp_ntz` 기반 KST 시각 통일, 재시도 로그 `serviceKey` 마스킹(`***REDACTED***`), `Stage 4` 전처리 1회 통합 및 `4GB` 드라이버 힙 구성을 완료했습니다.

---

## 디렉터리 구조

```text
├── config/               # API 엔드포인트, Spark 설정, 16개 시도·격자·대표 측정소 매핑
├── src/
│   ├── ingestion/        # AirKorea(실시간/3MONTH) · KMA(실황/초단기예보/ASOS) · Mock 수집기
│   ├── processing/       # SparkSession 팩토리(로컬 JDK/Hadoop 자동 탐색) · 분산 ETL
│   ├── ml/               # 동적 풍향 이류 피처 엔지니어링 · 시간순 학습/기준선 검증/추론
│   └── visualization/    # 리포트용 차트 4종 생성 (report_charts.py)
├── scripts/              # CLI 진입점 (run_ingestion.py, run_etl.py, run_ml.py)
├── tests/                # 파이프라인 단위·통합 회귀 테스트 11종 (test_pipeline.py)
└── outputs/charts/       # 최종 실험 시각화 PNG 4종
```

---

## 빠른 실행 (Quick Start)

### 1. 사전 준비
* **필수 환경:** Python 3.9+, JDK 11/17 (`JAVA_HOME`), Windows 환경의 경우 Hadoop 바이너리(`HADOOP_HOME` 또는 프로젝트 루트 `.tools/` 자동 탐색 지원)
* **의존성 설치 및 환경변수 설정:**

```bash
pip install -r requirements.txt
cp .env.example .env   # 공공데이터포털 Decoding API 키 입력 (DATA_GO_KR_API_KEY)
```

### 2. 파이프라인 실행

```bash
# ① Mock 데이터로 전체 파이프라인 빠르게 확인 (API 키 불필요)
python scripts/run_ingestion.py --mode mock --days 7
python scripts/run_etl.py
python scripts/run_ml.py --mode train --task regression --target-mode delta --tune

# ② 실제 공공데이터 90일 이력 수집 및 학습 (7개 지역)
python scripts/run_ingestion.py --mode history --days 90 --regions 인천,서울,경기,충남,충북,전북,부산
python scripts/run_etl.py
python scripts/run_ml.py --mode train --task regression --target-mode delta --tune --plot

# ③ 실시간 초단기예보(+3h) 연동 추론 데모
python scripts/run_ingestion.py --mode api --regions 인천,서울,경기,충남,충북,전북,부산 --output-dir outputs/live_demo/raw
python scripts/run_etl.py --input outputs/live_demo/raw --output outputs/live_demo/processed.parquet --inference-only
python scripts/run_ml.py --mode predict --data outputs/live_demo/processed.parquet --output outputs/live_demo/predictions

# ④ 자동화 테스트 실행 (11/11)
pytest tests/ -v
```

---

## 상세 문서

* [최종 결과 보고서 (`final_project_report.md`)](final_project_report.md)
* [시스템 구현 명세서 (`project_implementation_readme.md`)](project_implementation_readme.md)
* [설계 결정 및 프롬프트 기록 (`project_decision_and_prompt_log.md`)](project_decision_and_prompt_log.md)
