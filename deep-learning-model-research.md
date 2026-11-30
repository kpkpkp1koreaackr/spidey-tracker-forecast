# Spidey Tracker 딥러닝 모델 연구 · VAE, Diffusion, Transformer, LSTM

**다음 목격 위치의 주력 후보는 조건부 VAE(CVAE), 제보 확인 여부 분류의 주력 후보는 FT-Transformer다.** LSTM과 시공간 Transformer는 불규칙하게 들어오는 과거 제보를 읽는 인코더로 비교한다. Diffusion은 여러 미래 목격점의 공동 분포를 생성하는 확장 실험에 적합하다. 아래 수치는 기존 실험 결과이며, 새 모델과 설정은 검증할 연구 가설이다.

## 1. 데이터와 기존 실험

- `sightings.csv`는 전체 **86,631건**, 확인 목격 **54,611건**을 포함한다. `forecast_sequences.csv`의 **54,606개** 윈도우는 과거 목격 5건과 다음 목격 1건으로 구성되며, 인접 윈도우는 같은 목격을 공유한다. [EDA](eda.md)
- 확인된 과거 3건과 이동 특징을 받은 MLP는 테스트 평균 오차 **5.6890km**, 마지막 위치 기준선은 **5.8901km**였다. 3·5·10·20건을 비교했을 때 이력이 더 길면 일관되게 유리하다는 근거는 없었다. [이력 길이 비교](followup-experiments.md)
- 같은 테스트 10,902건 가운데 직전 목격에서 **10km 이상 떨어진 사례는 2,037건(18.68%)**이었다. 원본 시퀀스의 연속 정답 시각과 좌표를 대조해 계산한 결과, 5분 이내이면서 10km 이상 떨어진 사례도 **125건**이었다. 거리와 시간은 목격 기록 간의 차이이며 신고 지연의 영향을 받는다. [거리별 결과](followup-experiments.md) · [Kaggle 데이터 설명](https://www.kaggle.com/datasets/umuttuygurr/spidey-tracker-spiderman-dataset)
- 10km 이상 구간에서 MLP와 마지막 위치 기준선의 평균 오차는 각각 **15.74km**, **17.10km**였다. 2km 미만 구간은 각각 **1.37km**, **0.95km**였다. 구역 모델은 Top-1 **28.68%**, Top-3 **53.92%**, 마지막 구역 유지 기준선은 Top-1 **40.69%**였다. [거리별 결과](followup-experiments.md) · [구역 예측 실험](context-experiments.md)

## 2. 다음 목격 위치 예측

| 모델 | 모델 입력과 출력 | 검증할 가설 |
| --- | --- | --- |
| **LSTM·Time-Aware LSTM** | 최근 목격의 상대좌표, 마지막 절대좌표, 이동 벡터, 실제 시간 간격을 받아 다음 좌표나 구역 확률을 출력한다. 시간 인식 LSTM은 시간 간격에 따라 과거 상태의 영향을 조절한다. | 짧은 간격의 일관된 이동과 오래된 기록만 남은 경우를 구분하는 데 도움이 되는지 확인한다. MLP·GRU·LSTM은 같은 입력과 출력을 사용한다. [LSTM 원 논문](https://doi.org/10.1162/neco.1997.9.8.1735) · [Time-Aware LSTM](https://www.kdd.org/kdd2017/papers/view/patient-subtyping-via-time-aware-lstm-networks) |
| **시공간 Transformer** | 과거 제보마다 위치·경과 시간·신고 채널·확인 확률 토큰을 만들고, 제보 간 거리와 시차를 attention에 반영한다. 예측 전에 이용 가능한 범죄·구역 정보를 추가하는 실험도 가능하다. | 여러 제보가 서로 맞아떨어지는 경우를 학습하는지 확인한다. 미확인 제보가 섞인 기존 파이프라인에서 GRU와 비교한다. [STAN 연구](https://doi.org/10.1145/3442381.3449998) · [기존 GRU 파이프라인](pipeline-experiments.md) |
| **조건부 VAE(CVAE)** | 과거 기록을 조건으로 잠재변수를 여러 번 샘플링해 다음 좌표를 생성한다. 다음 한 지점부터 시작해 다음 3개 목격점과 간격의 공동 예측으로 확장할 수 있다. 추론에서는 과거 이력을 조건으로 잠재변수를 샘플링한다. | 근거리 재목격과 장거리 이동처럼 떨어진 후보를 한꺼번에 표현하는지 확인한다. 후보 다양성, 실제 위치 포함률과 지도 면적을 함께 본다. [CVAE 원 논문](https://papers.nips.cc/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html) · [Trajectron++](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/3094_ECCV_2020_paper.php) |
| **조건부 Diffusion** | 미래 좌표 또는 미래 목격점 시퀀스에 노이즈를 넣고, 과거 제보를 조건으로 복원하도록 학습한다. 여러 번 샘플링해 후보와 확률 지도를 만든다. | 다음 한 좌표에서 MDN·CVAE와 비교한 뒤 다음 3~5개 목격점의 공동 분포에서 추가 효과를 확인한다. 후보 수와 추론 시간도 비교한다. [Diffusion 기반 궤적 예측](https://openaccess.thecvf.com/content/CVPR2022/html/Gu_Stochastic_Trajectory_Prediction_via_Motion_Indeterminacy_Diffusion_CVPR_2022_paper.html) · [MDN 원 논문](https://www.microsoft.com/en-us/research/publication/mixture-density-networks/) |

장거리 이동 실험에서는 **다음 목격이 10km 이상 떨어질 확률**과 **확률이 높은 후보 구역 3개 및 대표 좌표**를 제공한다. 서로 먼 후보 좌표를 평균하면 두 후보 사이에 한 점이 찍힐 수 있다. 기존 구역이나 굵은 H3 셀로 시작하고, 마지막 구역과 학습 구간의 구역 전이 빈도로 후보 3개를 내는 기준선과 같은 조건에서 비교한다. 정답 시각과 이동 거리는 학습 정답이나 평가에만 사용한다. [거리·구역별 실험](context-experiments.md) · [H3·뉴욕 구역 분석](spidey-spatial-audit.md)

## 3. 제보 확인 여부 분류

이진 라벨은 `is_verified`, 7종 라벨은 `verification_status`다. 여섯 미확인 유형에는 오인·모방·중복·SNS 허위·고의 조작·센서 오류가 포함된다. 기존 **미확인 AP**는 과거 제보 특징을 쓴 CatBoost **0.8773**, GRU 결합 분류기 **0.8765**였다. 각 수치는 별도 실험에서 얻었으므로 새 모델을 추가할 때 같은 평가 조건에서 다시 비교한다. [EDA](eda.md) · [CatBoost 실험](context-experiments.md) · [GRU 실험](pipeline-experiments.md)

| 모델 | 적용 방식과 평가 |
| --- | --- |
| **FT-Transformer** | 현재 제보의 신고 채널, 구역, 활동 유형, 목격자 수, 위치 퍼짐, 사진 유무 등을 칼럼별 토큰으로 바꿔 상호작용을 학습한다. 동일한 피처의 CatBoost·Residual MLP와 비교한다. 이진 판정에 7종 보조 손실도 비교할 수 있다. [FT-Transformer 연구](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d86d83f925f2149e9edb0ac3b49229c-Abstract.html) |
| **LSTM·시공간 Transformer** | 먼저 들어온 주변 제보의 순서, 시간 차, 방향, 채널을 읽는다. 단시간 반복이나 연속 이동 단서가 확인·중복 유형 분류에 도움이 되는지 기존 집계 특징과 GRU를 기준으로 확인한다. [과거 제보 실험](context-experiments.md) |
| **표 형태 VAE** | 제보 임베딩과 복원 오차를 보조 특징으로 사용한다. 확인 제보의 관측 패턴을 학습한 뒤 드문 제보 조합을 검토 순위에 올리는 실험도 가능하다. 드물게 발생하는 확인 제보를 얼마나 함께 올리는지 확인한다. [VAE 원 논문](https://arxiv.org/abs/1312.6114) |
| **Tabular Diffusion·TVAE** | 전체 627건(약 0.72%)인 센서 오류처럼 희귀한 유형의 합성 학습 예시를 만든다. 가중 손실과 균형 샘플링을 기준으로 두고, 원본 테스트의 유형별 재현율·Macro F1·확인 제보 오탐률을 측정한다. 생성 행은 사진 유무와 품질 등 구조적 제약을 지킨다. [TabDDPM](https://proceedings.mlr.press/v202/kotelnikov23a.html) · [TVAE 연구](https://proceedings.neurips.cc/paper_files/paper/2019/hash/254ed7d2de3b23ab10936522dd547b78-Abstract.html) |

### 결측과 관측 누락

사진이 없는 제보 **27,709건**의 품질값은 적용 대상이 아니다. 속도·고도 또한 활동 유형에 따라 값이 비므로, 해당 없음과 관측된 0을 구분한다. VAE 또는 Diffusion으로 복원할 실험은 값이 실제 존재하는 속도·고도나 과거 목격점을 가리고 진행한다. 단일 관측과 연속 구간 누락을 각각 모의해 복원 오차와 분류·예측 성능을 비교한다. [결측 EDA](eda.md) · [MIWAE](https://proceedings.mlr.press/v97/mattei19a.html) · [CSDI](https://papers.neurips.cc/paper/2021/hash/cfe8504bda37b575c70ee1a8276f3486-Abstract.html)

## 4. 확장 과제

| 과제 | 실험과 검증 |
| --- | --- |
| **다음 목격의 시간·위치 예측** | LSTM·Transformer로 다음 목격까지의 시간과 위치 분포를 함께 예측한다. “30분 안에 이 구역에서 목격될 확률”을 계산하고 시간 전용·위치 전용 모델과 비교한다. [신경 시간점과정 연구](https://ijcai.org/proceedings/2021/623) |
| **다음 3~5개 목격점 예측** | LSTM·Transformer의 순차 생성과 CVAE·Diffusion의 공동 생성을 비교한다. 목격점 순서별 거리와 최종 지점 오차, 후보 적중률을 계산한다. 각 점은 예측한 목격 위치로 표시한다. |
| **비정상 이동·누락 탐지** | 거리·시각 규칙, LSTM 잔차, VAE 복원 점수, Diffusion 예측 분포를 비교한다. 위치 교체·시각 뒤바꿈을 주입한 사례에 대한 탐지율과 원본에서 찾은 의심 사례를 기록한다. 원본의 이상 전이 라벨은 공개되지 않았다. [Kaggle 미션](https://www.kaggle.com/datasets/umuttuygurr/spidey-tracker-spiderman-dataset) |
| **시간대별 핫스팟 예측** | H3·구역별 시간당 제보를 집계한다. LSTM·Transformer는 건수를, Diffusion은 도시 전체의 가능한 제보 밀도 지도를 예측할 수 있다. 전주 같은 시간대와 최근 평균을 비교 기준으로 둔다. [공간 분석](spidey-spatial-audit.md) |
| **이동 행동 군집화·기지 후보 탐색** | VAE로 시간대, 정지 빈도, 이동 거리, 구역 전이를 압축해 군집화한다. 야간 첫·마지막 목격 집중도와 함께 후보를 만든다. 공개된 기지 정답이 없어 기간별 후보 순위의 재현성을 본다. [Kaggle 미션](https://www.kaggle.com/datasets/umuttuygurr/spidey-tracker-spiderman-dataset) |

## 5. 실행 순서와 평가

1. **CPU에서 좌표 기준선 비교.** 마지막 위치, 3점 MLP, GRU, 소형 LSTM을 같은 입력과 단일 좌표 출력으로 비교한다.
2. **CPU에서 확률 예측 비교.** 구역 Top-3, 3~5개 성분의 MDN, CVAE를 비교한다. 평균과 90백분위 거리 오차, 같은 후보 수의 Top-3 적중률, 10km 이상 이동 AP, 예측 지역의 포함률과 면적을 기록한다.
3. **CPU에서 Transformer 비교.** FT-Transformer와 과거 제보를 읽는 시공간 Transformer를 순서대로 추가한다. 확인 확률을 위치 모델에서 쓸 때는 더 과거 데이터로 학습한 분류기의 점수를 전달한다. [연결 파이프라인](pipeline-experiments.md)
4. **CPU 소규모 검증 후 GPU Diffusion 실험.** 다음 한 점 생성부터 확인한 후 다음 3개 목격점 공동 예측으로 확장한다. 동일 후보 수의 CVAE와 예측 분포, 오차, 추론 시간을 비교한다. 여러 시드와 샘플 수를 비교하는 본실험은 GPU가 유리하다.

데이터는 시간순으로 분할하고 경계에서 목격을 공유하는 윈도우를 제거한다. 스케일러·공간 전이 빈도·생성 모델은 학습 구간에서 적합한다. 범죄·날씨·주변 제보는 예측 시점에 이용 가능한 정보로 제한한다. 결과표에는 전체 성능과 장거리 이동 구간 성능을 함께 남긴다. [기존 시간순 평가](followup-experiments.md) · [과거 정보 사용 조건](pipeline-experiments.md)
