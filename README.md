# Spidey Tracker · 다음 목격 위치 예측

확인된 목격 5건을 바탕으로 다음에 기록될 목격의 위도와 경도를 예측한다. 마지막 관측점 기준선, Ridge 회귀, PyTorch GRU를 동일한 테스트 행에서 비교한다. 좌표는 목격자가 신고한 위치를 집계한 값이다. 예측 시점은 다음 신고가 올 때이며, 고정된 시간 간격의 위치 예측은 별도 과제다.

데이터는 뉴욕을 본뜬 가상 도시에서 단일 시뮬레이션으로 생성됐다. 결과는 이미 확인된 목격 기록을 입력받는 조건에서의 성능이다. [Kaggle 원본, v2, CC0](https://www.kaggle.com/datasets/umuttuygurr/spidey-tracker-spiderman-dataset)

위치 예측과 진위 분류의 CPU 비교 실험은 [모델·전처리 실험 보고서](experiments.md)에 정리했다. 목격 이력 길이와 7종 보조 학습은 [CPU 후속 실험](followup-experiments.md)에서 비교했다. 위치 후보와 과거 제보 흐름은 [CPU 추가 실험](context-experiments.md)에 정리했다.

같은 데이터셋을 사용한 공개 노트북의 과제·기법·성능은 [Kaggle 노트북 비교](kaggle-notebook-review.md)에 정리했다.

좌표 반복, 실제 뉴욕 지명 매핑, 군집화 결과는 [위치·공간 검증](spidey-spatial-audit.md)에 정리했다.

Marvel 코믹스의 추적 장치, 영화 속 앱, 공식 캠페인 기능은 [스파이디 트래커 원작·공식 자료 조사](spidey-tracker-source-research.md)에 정리했다.

VAE·Diffusion·Transformer·LSTM의 적용 가설과 검증 계획은 [딥러닝 모델 연구](deep-learning-model-research.md)에 정리했다.

## 번호별 실험 실행 파일

| 실행 파일 | 실험 | 실행 예시 |
|---|---|---|
| [runfile_1.py](runfile_1.py) | 위치 후보와 과거 제보 집계 모델 비교 | `python runfile_1.py route`, `python runfile_1.py verification` |
| [runfile_2.py](runfile_2.py) | 시간순 교차검증과 진위·위치 연결 파이프라인 | `python runfile_2.py all`, 이어서 `python runfile_2.py predict` |

새 실험 실행 파일은 `runfile_3.py`부터 번호를 올린다. 각 실험의 설정과 결과 경로는 보고서에 기록한다. [연결 파이프라인 보고서](pipeline-experiments.md)

## 실행

Python 3.12와 CPU에서 실행을 확인했다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest -v
python forecast.py
```

기본 실행은 공개 Kaggle ZIP을 `data/spidey-tracker-v2.zip`에 받아 캐시한다. ZIP이나 원본 시퀀스 CSV가 이미 있다면 `python forecast.py --data /path/to/forecast_sequences.csv --output results`처럼 경로를 지정할 수 있다. 새 실험의 기존 결과를 보존하려면 별도 출력 디렉터리를 지정한다.

## 실험 방법

- 시퀀스는 가장 오래된 관측부터 최신 관측까지 5점이다. 입력은 동서·남북 위치와 마지막 관측 기준 시간 차이다. 각 `hist_*_hours_before_target`에서 `hist_t-1_hours_before_target`을 빼 미지의 다음 목격까지 남은 시간의 공통 성분을 제거한다. 공개 오프셋은 0.001시간 단위로 반올림되어 있다. `target_timestamp`는 분할과 결과 기록에만 사용한다.
- Kaggle의 시간순 테스트를 유지하고, 원래 학습 구간의 마지막 20%를 검증으로 쓴다. 같은 정답 시각을 가진 행은 한 구간에 묶고, 각 경계의 뒤쪽에서 관측 기록을 공유하는 첫 5개 윈도우를 제외한다. 최종 학습·검증·테스트는 각각 **34,947 / 8,732 / 10,917개**다.
- Ridge와 GRU는 마지막 관측점에서의 동서·남북 이동량을 예측한다. 표준화는 학습 데이터에서만 적합한다. 검증 평균 Haversine 거리로 Ridge 규제 강도와 GRU 체크포인트를 선택한 뒤 세 모델 모두 동일한 테스트 구간에서 평가한다. GRU는 시드 42, 1개 GRU 층(은닉 크기 64), 최대 30 에폭을 기본으로 사용한다.

## 테스트 결과

| 모델 | 평균 오차 | 중앙값 | 90백분위 |
|---|---:|---:|---:|
| 마지막 관측 위치 | 5.890 km | **3.579 km** | 14.654 km |
| Ridge | 6.208 km | 4.434 km | **13.319 km** |
| GRU | **5.745 km** | 3.584 km | 13.925 km |

테스트 10,917건에서 GRU는 마지막 위치 기준선보다 평균 오차를 0.146 km(2.47%) 줄였다. 마지막 위치 기준선의 중앙값은 GRU보다 약 5 m 낮았고, Ridge의 90백분위 오차는 GRU보다 약 0.61 km 낮았다. GRU는 검증 오차가 가장 낮은 16번째 에폭의 가중치를 사용했다.

## 산출물

| 파일 | 내용 |
|---|---|
| [metrics.csv](results/metrics.csv) | 검증·테스트의 평균, 중앙값, 90백분위 Haversine 오차(km) |
| [prediction_map.png](results/prediction_map.png) | 오차 분포의 6개 지점에서 고른 테스트 사례의 과거 관측 5점, GRU 예측점, 실제 다음 목격점 |
| [test_predictions.csv](results/test_predictions.csv) | 테스트 행별 실제 좌표, 3개 모델 예측 좌표 및 오차 |
| [run.json](results/run.json) | 분할 경계, 학습 설정, Ridge 검증 결과 및 GRU 에폭별 검증 오차 |
| [gru.pt](results/gru.pt) | 선택한 GRU 가중치 및 표준화 파라미터 |

지도는 가상 도시의 공간 분포를 동일한 축척으로 표시한다. 회색 점은 학습 구간 목격 위치이며, 지도 원점은 위도 40.7°, 경도 −74.0°다.
