# tools/baselines — 고정 기준선 (엔진 밖 평가 도구)

계획 항목 3 "기준선 고정"의 도구다. SimThink D 판정 기록마다 같은 자료 · 같은 나눔으로 일반 모델 기준선을 함께 남기기 위해 쓴다. 엔진(`src/simthinkd`)은 바꾸지 않는다.

## 하는 일

1. 행 목록을 받는다. 행 하나 = 특징 dict · 정답 · 묶음 키(예: 영상).
2. 묶음 단위 5겹 나눔을 씨앗마다 만든다. 규칙: 묶음 키를 정렬하고 `random.Random(씨앗)`으로 섞은 뒤 i번째 묶음을 i % 5 겹에 둔다(s7 · s12 트랙과 같은 규칙).
3. 모델 넷을 돌린다. 겹마다 바깥 학습 부분 안에서만 묶음 단위 3겹 안쪽 나눔으로 작은 격자 하나를 고르고, 바깥 학습 부분 전체로 다시 맞춘다.
   - RandomForest(나무 300 · max_depth None/6 × min_samples_leaf 1/3)
   - LightGBM(나무 200 · num_leaves 7/15 × learning_rate 0.05/0.1) · 설치돼 있지 않으면 `{"skipped": "lightgbm not installed"}`로 남긴다
   - HistGradientBoosting(반복 200 · 조기 멈춤 끔 · max_leaf_nodes 7/15 × learning_rate 0.05/0.1)
   - 로지스틱 회귀(표준화 · C 0.1/1/10)
4. 모델마다 정확도 · ECE(10칸) · 확신 높은 70% 정확도를 씨앗별과 평균으로 낸다. 갈래별 정확도도 낸다.
5. 다른 모델의 겹 밖 예측(예: SimThink D)을 받으면, 그 모델과 각 기준선(또 다른 모델끼리)의 정확도 차를 짝 부트스트랩으로 구간을 낸다. 묶음째 다시 뽑고, 행별 점수는 씨앗 평균 정답 여부다(`improve_lib.boot_video_diff`와 같은 뽑기).
6. `extra_train`(예: 합성 행)은 학습에만 더한다. 시험과 안쪽 점수 매기기에는 쓰지 않는다.

## 결정론

씨앗 고정 · 모델은 한 스레드 · 동점이면 격자 앞 설정 · JSON 키 정렬. 같은 입력이면 같은 출력이다(`tests/test_baselines.py::test_same_input_same_output`). 걸린 시간은 `record_time=True`(명령줄 `--time`)일 때만 `timing` 칸에 따로 넣는다.

## 쓰는 법

```
python -X utf8 tools/baselines/baselines.py --input rows.json --out result.json [--seeds 20261126 20261127 20261128] [--models RandomForest LogisticRegression] [--n-boot 2000] [--boot-seed 20261133] [--time]
```

`rows.json`:

```
{"rows": [{"id": "s2:17", "x": {"f1": 0.3, "f2": null}, "y": "static", "group": "video_a"}],
 "classes": ["static", "..."],
 "extra_train": [{"x": {...}, "y": "..."}],
 "others": {"D": {"20261126": {"s2:17": {"choice": "static", "conf": 0.71}}}},
 "seeds": [20261126, 20261127, 20261128]}
```

파이썬에서: `from baselines import run_baselines` → `run_baselines(rows, classes=..., seeds=..., extra_train=..., others=...)`.

빈 값(None)은 NaN 이 된다. RandomForest · 로지스틱은 중앙값으로 채우고, 부스팅 둘은 그대로 받는다.

## 한계

- 짝 부트스트랩은 정확도 차에만 건다. ECE · 확신 높은 70% 정확도의 차 구간은 내지 않는다.
- 격자는 작다(3~4개). 더 넓게 튜닝하면 순위가 바뀔 수 있다.
- 이 도구는 기록을 남긴다. 판정 기준(사전 등록)을 대신하지 않는다.

## 시험

```
PYTHONPATH=src python -X utf8 -m pytest -q tests/test_baselines.py
```

첫 적용: `reavideo_simthinkd_20261122/s16_baselines/run_baselines_s12.py` (s12 281샷 · D 입력 · D OOF).
