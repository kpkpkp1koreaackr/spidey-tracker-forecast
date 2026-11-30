# Spidey Tracker · Kaggle 공개 노트북 비교

2026-11-30 UTC 기준, [Kaggle 데이터셋의 Code 목록](https://www.kaggle.com/datasets/umuttuygurr/spidey-tracker-spiderman-dataset/code)에서 이 데이터셋을 입력으로 사용하는 공개 노트북 **3개**를 확인했다. Kaggle의 데이터셋 메타데이터도 노트북 수를 3개로 반환했다. 아래 내용은 제작자의 Starter 1편과 외부 작성자의 노트북 2편에서 **원본 코드와 저장된 실행 출력**을 대조한 결과다. 원저자의 모델을 재학습하는 대신, 필요한 경우 혼동행렬에서 지표를 계산하고 원본 CSV에서 분할과 입력 칼럼을 확인했다.

| 노트북 | 공개 버전 | 진행한 과제 | 대표 결과 |
|---|---:|---|---|
| [UmutUygurr · Starter Notebook](https://www.kaggle.com/code/umuttuygurr/spidey-tracker-spiderman-starter-notebook) | v3 · 343481588 | 다섯 미션의 EDA와 시각화 | 학습 모델과 평가 점수 미제시 |
| [saranyodeyasi · Spidey Tracker Solutions](https://www.kaggle.com/code/saranyodeyasi/spidey-tracker-solutions) | v1 · 345137548 | 진위 판별, 목격자 특성 시연, 다음 위도 회귀, 기지 후보, 속도 이상 후보 | 좌표·시간 Random Forest 정확도 **65.70%**. 위도 회귀의 표시상 **100.00%**에는 정답 입력 누수가 확인됨 |
| [sumedh1507 · Urban Sighting Detection & Intelligence Suite](https://www.kaggle.com/code/sumedh1507/urban-sighting-detection-intelligence-suite) | v1 · 346487019 | 진위 분류와 앙상블, 일별 제보량 예측, 이상 탐지, 군집화 | XGBoost·LightGBM **ROC-AUC 0.82**. XGBoost 정확도 **75.77%**, 저장된 혼동행렬로 재계산 |

두 외부 노트북 모두 실행 결과가 확인된 지도학습에는 로지스틱 회귀 또는 트리 모델을 사용했다. **신경망 학습과 진위 점수를 연결한 다음 위치 예측 실험은 이 공개 목록에서 확인되지 않았다.** Urban Suite의 LSTM·Transformer·H3 기반 GNN은 결론에 적힌 후속 아이디어다.

## 1. 제작자 Starter · 데이터와 미션 이해

- **이진·7종 분류** · 확인 여부에 따라 목격자 수·트래커 신뢰도·사진 품질의 평균을 보고, 세부 유형별 트래커 점수를 정리했다. `is_verified`와 `verification_status`는 각각 이진·7종 분류의 정답으로 소개한다.
- **다음 목격 위치** · 과거 좌표 5개와 다음 정답 좌표 1개를 지도에 표시한다. 마지막 좌표를 그대로 예측한 뒤 평균 Haversine 거리로 평가하는 기준선을 제안했다. 노트북 저장 출력에는 이 기준선의 수치가 없다.
- **이상 이동·기지 추정** · 확인된 목격을 시각순으로 정렬해 Haversine 거리와 경과 시간으로 요구 이동속도를 계산했다. 또 오전 5시 이전 기록을 전날 밤에 붙여 밤별 마지막 목격 위치를 표시했다. 속도가 큰 사례에는 신고 시각 차이도 영향을 주며, 기지 위치나 이상 이동의 정답과 대조한 결과는 공개되어 있지 않다. [Starter 원본](https://www.kaggle.com/code/umuttuygurr/spidey-tracker-spiderman-starter-notebook)

## 2. Spidey Tracker Solutions · Random Forest와 공간 분석

| 미션 | 입력과 기법 | 평가 방식과 공개 수치 | 결과를 읽는 기준 |
|---|---|---|---|
| 진위 판별 | 시각에서 추출한 시(hour), 위도, 경도. 트리 100개의 Random Forest | `is_verified` 기준 층화 무작위 80/20, seed 42. 테스트 17,327건, 정확도 **65.70%** | 같은 테스트에서 전부 확인 제보로 예측하면 **63.04%**다. 좌표·시각 모델의 정확도 개선은 **2.66%p**다. |
| 목격자 신뢰도 | `witness_id` 공통 키를 확인한 뒤, 키가 없어 난수로 만든 `historical_accuracy`·`reports_filed`와 시각을 Random Forest에 사용 | 같은 이진 라벨과 층화 무작위 80/20. 정확도 **58.48%** | 실제 목격자 프로필은 결합되지 않았다. 이 수치는 난수 특성을 사용한 시연의 결과다. |
| 다음 위도 | 과거 위도·경도와 칼럼 선택에 포함된 정답 위도. 트리 100개의 Random Forest Regressor | 54,606개 행을 무작위 80/20 분할. **위도 RMSE 0.00002°**, `R² × 100`을 **100.00%**로 표시 | `target_latitude`가 입력과 정답에 동시에 포함됐다. 두 좌표의 거리 오차 및 시간순 미래 성능을 판단하려면 누수 없는 평가가 필요하다. |
| 기지 후보 | 확인 목격 54,611건의 위도·경도에 K-means, `k=5` | 중심점 5개, **94.69%** 표시 | 94.69%는 군집 내 제곱거리 합을 변환한 점수다. 기지 정답과의 비교는 없다. |
| 속도 이상 후보 | 확인 여부와 관계없이 시각순으로 인접한 두 제보의 Haversine 거리와 경과 시간 사용. 300 km/h 초과 규칙 | **86,630**개 전이 중 **16,775개(19.36%)** 표시 | 출력의 **98.20%**는 코드에 고정된 문구다. 실제 확인 결과는 규칙을 넘은 전이의 개수와 비율이다. |

위도 모델에서 누수가 생긴 지점은 칼럼 선택 조건이다. `or`의 왼쪽은 칼럼명에 `lat`이 들어가면 참이다. 따라서 `target` 제외 규칙은 경도 조건에만 적용됐다. 원본 CSV에 이 조건을 적용해 보니 과거 좌표 10개와 **정답 위도 1개**가 선택됐고, 마지막에서 두 번째 칼럼으로 잡은 회귀 정답도 같은 `target_latitude`였다. 같은 seed의 무작위 분할을 다시 만들었을 때 테스트 **10,922개 전부**가 학습 쪽의 인접 6점 윈도우와 관측을 공유했다. 다음 좌표 예측을 비교할 때에는 과거 칼럼을 명시적으로 선택하고 시간순 분할의 경계에서 겹치는 윈도우를 제거해야 한다. [Solutions 원본 코드와 출력](https://www.kaggle.com/code/saranyodeyasi/spidey-tracker-solutions)

## 3. Urban Sighting Detection & Intelligence Suite · 분류 기준과 시계열·군집 탐색

### 진위 분류

목격 데이터의 일부 수치 결측을 전체 데이터 중앙값으로 대치하고 범죄 ID의 빈 값을 `NONE`으로 표시했다. `evidence_score`는 사진·영상·음성과 온라인 흔적이 있는지를 더한 값이다. 실제 비교에 쓰인 8개 피처는 트래커 점수, 목격자 수, 고유 출처 수, 군중 밀도, 위치 분산, 신고 지연, 추정 속도, 증거 점수다. 노트북은 추가로 목격자당 신뢰도와 속도/고도 비율을 탐색했지만, 이 두 피처는 표의 분류 모델 입력에 포함되지 않았다.

`is_verified`가 정답이며 **무작위 80/20, seed 42, 층화 없이** 평가했다. 테스트 17,327건 중 확인 10,888건, 미확인 6,439건이다. ROC-AUC는 저장된 ROC 그림 범례의 소수점 두 자리까지 옮겼다. 정확도와 미확인 재현율은 원본 혼동행렬의 정수값으로 계산했다. [Urban Suite의 분류 코드와 그래프](https://www.kaggle.com/code/sumedh1507/urban-sighting-detection-intelligence-suite)

| 모델 | 공개 ROC-AUC | 혼동행렬로 계산한 정확도 | 미확인 재현율 |
|---|---:|---:|---:|
| Logistic Regression | 0.72 | — | — |
| Random Forest | 0.79 | — | — |
| Gradient Boosting | 0.81 | — | — |
| XGBoost | **0.82** | **75.77%** | **56.19%** |
| LightGBM | **0.82** | — | — |
| Stacking · RF + Gradient Boosting + Extra Trees → Logistic Regression | 그래프 공개 | **75.25%** | **53.24%** |

XGBoost의 혼동행렬은 실제 0행이 `[3618, 2821]`, 실제 1행이 `[1377, 9511]`이다. 정확도는 `(3618 + 9511) / 17327`로 계산했다. 스태킹의 해당 두 행은 `[3428, 3011]`, `[1277, 9611]`이다. 이 분할의 다수 클래스 기준 정확도는 **62.84%**다. LightGBM의 막대 높이는 XGBoost와 비슷하고 조금 높지만, 정확한 수치는 그림에 표시되지 않아 표에는 넣지 않았다.

Random Forest와 Gradient Boosting의 내장 중요도, 로지스틱 회귀 계수, Random Forest permutation importance도 시각화했다. 중앙값은 분할 전에 계산했고, 신고 지연은 실제 예측 시점에 확보할 수 있는지 별도 확인이 필요한 피처다. 자체 실험과 비교할 때는 대치를 학습 행에서만 적합하고, 입력을 사용할 수 있는 시점과 테스트 기간을 맞춰야 한다. [Urban Suite](https://www.kaggle.com/code/sumedh1507/urban-sighting-detection-intelligence-suite) · [우리 전처리 검증](preprocessing-research.md)

### 그 외 과제

| 과제 | 기법 | 저장된 결과와 평가 범위 |
|---|---|---|
| 일별 제보량 예측 | 날짜별 개수로 집계하고 가법 추세·7일 계절성을 갖는 Holt–Winters 적용. 1,825일을 외삽 | 예측곡선과 잔차 표준편차 기반 밴드를 표시했다. 미래 홀드아웃 MAE·RMSE와 구간 포함률은 제시되지 않았다. 이는 제보량 예측이며 다음 목격 좌표 회귀와 출력 단위가 다르다. |
| 이상 탐지 | Isolation Forest, Local Outlier Factor, Elliptic Envelope. 주 비교에서 오염 비율 3% | 이상점 지도, 점수 분포, 모델 간 일치도. 정답 이상 플래그로 측정한 정밀도·재현율은 제시되지 않았다. |
| 군집화·공간 EDA | 3,000건을 표준화해 K-means·DBSCAN·계층 군집. 별도로 KDE, hexbin, 좌표 K-means 시각화 | 군집별 확인률, 군집 중심, elbow를 탐색했다. 군집화의 독립 정답 검증 수치는 없다. |
| 다음 목격 좌표 | 최근 좌표와 정답 좌표의 차이를 시각화 | 궤적 잔차 EDA가 실행됐다. LSTM·Transformer는 후속 제안으로 적혀 있어, 비교 가능한 위치 모델의 테스트 거리 오차는 확인되지 않았다. |

[Urban Suite 원본과 저장 출력](https://www.kaggle.com/code/sumedh1507/urban-sighting-detection-intelligence-suite)

## 4. 우리 프로젝트와 비교할 때

- **진위 판별** · 외부 노트북의 XGBoost·LightGBM ROC-AUC 0.82는 무작위 20% 테스트다. 우리 파이프라인의 진위 모델은 시간순 테스트에서 ROC-AUC **0.9159**, 미확인 AP **0.8765**를 기록했다. 사용한 입력과 테스트 행이 달라 이 숫자로 모델 우위를 판단할 수 없다. 공정하게 비교할 때에는 두 모델을 같은 시간순 테스트와 같은 예측 가능 피처로 평가하고, 같은 양성 클래스의 AP와 정상 제보 오탐률을 같이 기록해야 한다. [우리 진위 테스트](results/cpu_pipeline/verification_final.csv)
- **다음 위치** · 외부 노트북의 위도 RMSE는 단일 좌표축이며 정답 입력이 포함됐다. 우리 실험은 위도·경도를 함께 예측하고 평균 Haversine 거리(km)를 기록한다. 확인 목격 이력을 사용한 3점 MLP는 **5.6890 km**, 미확인 제보까지 섞이는 연결 평가에서 검증으로 선택한 필터링 MLP는 **8.2602 km**였다. 각각 다른 시점에 예측을 시작하므로 우리 두 결과도 별개의 평가 조건으로 읽어야 한다. [확인 이력 실험](followup-experiments.md) · [연결 파이프라인 실험](pipeline-experiments.md)
- **비교에 활용할 항목** · XGBoost·LightGBM의 동일 시간순 분할 재평가, 모델별 미확인 재현율과 혼동행렬, 위치 회귀의 마지막 좌표 기준선이 재사용 가능한 비교 방식이다. 기지 후보나 이상 탐지 결과에는 별도의 검증 데이터를 마련해야 한다. [Starter](https://www.kaggle.com/code/umuttuygurr/spidey-tracker-spiderman-starter-notebook) · [Urban Suite](https://www.kaggle.com/code/sumedh1507/urban-sighting-detection-intelligence-suite)
