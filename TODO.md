# TODO

마감: **12/7(월) 최종발표 7분** (발표 5분 + 데모 2분, 발표자 A → B 한 번 교대). 자세한 계획은 [팀플 기획서.md](팀플%20기획서.md), 학습 순서는 [학습 계획.md](학습%20계획.md)를 보세요.

완료한 항목은 `[x]`로 바꿔 주세요.

## 지금 상태
- 데이터: 아이폰 103장, 갤럭시 107장 → train 148 / val 31 / test 31 (`data/split.csv`, seed 42)
- 최종 모델: **`convnext_tiny_finetune_augon_s42_v2`** — val 100%, test 100% (31/31), 확률 중앙값 99.9%
- 비교 모델: ResNet-18 finetune 20 epoch — val 평균 94.6% (seed 3개), test 87.1%
- 결과: `results/summary.csv`. 가중치는 Drive `MyDrive/projectT/checkpoints/`와 로컬 `checkpoints/` (Git 제외)
- E3·E4 (로컬 CPU 평가, 12/7): 최종 모델 test_masked 96.8% (30/31), test_real 100% (20/20), CPU 85ms/장
- 웹앱: `app/app.py` (conda `cv` 환경에 gradio 6.33 설치, 실행: `conda activate cv` → `python app/app.py`)

## 할 일
- [x] **실제 사진 촬영**: 아이폰·갤럭시 각 10장 → `data/test_real/{iphone,galaxy}/` (원래 파일 이름은 `data/test_real/sources.csv`. test셋과 같은 사진 1장 제외)
- [x] **로고 가린 test셋**: test 31장 → `data/test_masked/{iphone,galaxy}/` (19장에 박스, 좌표는 `data/test_masked/boxes.csv`. 로고가 안 보이는 12장은 원본 그대로)
- [x] 두 사진 셋을 커밋하고 푸시
- [x] E3·E4 평가: Colab 대신 로컬 CPU에서 `evaluate.py` 실행 (conda `cv` 환경), 모델 4개 → `results/`
- [x] E3·E4 결과 분석: 아래 "발표·보고서에 넣을 내용" 참고
- [x] 결과표 완성: `results/summary.csv`의 `cpu` 행 (모델별 `val / test / test_masked / test_real / 추론 시간`)
- [x] **웹앱 `app/app.py`** 작성: Gradio, `src/predict.py`의 `Predictor` 사용, 사진 업로드 + 웹캠, 클래스별 확률 표시
  - 가중치: `checkpoints/convnext_tiny_finetune_augon_s42_v2.pth`
  - 앱을 켤 때 모델을 한 번만 불러오고, 빈 이미지로 한 번 예측해 둠 (첫 예측 지연 방지)
  - `--share` 옵션 (필요할 때 폰으로 접속)
- [x] 발표 노트북(이 PC) 환경: conda `cv` (torch 2.14 CPU, gradio 6.33), 가중치 `checkpoints/`, 웹앱 실행 확인
- [x] 발표 노트북 CPU 추론 시간: ConvNeXt-Tiny 약 85ms/장, ResNet-18 약 50ms/장
- [ ] 강의실 조건으로 데모 리허설: 현장에서 폰 촬영 → 예측, 로고를 손가락으로 가린 사진. **데모는 케이스 낀 폰으로 진행** (12/7 케이스 낀 상태로 웹캠 시험: 잘 맞힘)
- [x] ~~백업 데모 영상 녹화~~ 생략 (웹앱 예시 사진으로 대신)
- [x] 발표 자료 8장 초안 (발표자 노트 포함): https://claude.ai/artifact/2TNAvvpFbTKQBtps5YyUwU, 원본은 `ppt/최종발표/`
- [ ] README: 진행 상태 문구(11/30 기준) 고치기, 결과표·최종 모델 이름·웹앱 실행 방법 추가
- [ ] 리허설 2번: 발표 5분, 전체 7분 타이머
- [ ] 보고서 (방법·실험, 데이터·데모)
- [ ] 코드 주석 정리, 팀플 소감
- [ ] 발표 전: 노트북 전원 연결, 고성능 모드, 웹앱 미리 켜 두기 (`python app/app.py --share` → 폰으로 링크 접속, 카메라로 촬영)
- [ ] 최종발표 · 데모 (발표 0:00–1:55 A, 1:55–7:00 B)

## 결정 필요
- [ ] 케이스인지 애매한 사진 3장을 남길지: 갤럭시 `62c04daa….png`, `cetizen_s27ultrarumor_04.jpg`, 아이폰 `images (6).jpeg`

## 발견한 오류
- [x] **전이학습 BatchNorm 버그 (12/7 발견, 수정·재실험 완료)**: 전이학습 모드에서 가중치는 고정했지만 학습 중 `model.train()` 때문에 고정한 층의 BatchNorm이 train 모드로 동작했다. batch(16장, 증강) 통계로 정규화하고 ImageNet 통계(running mean/var)를 덮어써서, 마지막 층이 epoch마다 바뀌는 특징을 학습했다
  - 증상: `resnet18_transfer_augon_s42_e20` 손실 그래프가 6·11·20 epoch에서 튀고, 16 epoch부터 train 손실이 오히려 오름 (0.31 → 0.59), train 정확도가 90%를 못 넘음
  - 영향: E1의 전이학습 결과(val 77.4%)가 불리한 조건에서 나온 값. 파인튜닝·ConvNeXt(LayerNorm)는 영향 없음
  - 수정: `src/train.py`의 `run_epoch`에서 학습할 파라미터가 없는 BatchNorm은 학습 중에도 평가 모드로 둠
  - 재실험 (로컬 CPU, seed 42): 10 epoch val 77.4% → **83.9%** (`_bnfix`), 20 epoch 83.9% → **87.1%** (`_bnfix_e20`). 수정 후 손실 그래프가 꾸준히 내려가고 끝에서 다시 오르지 않음
  - 파인튜닝과 비교: 10 epoch 83.9 vs 90.3%, 20 epoch 87.1 vs 93.5% → 차이가 13%p에서 약 6%p (val 31장 중 2장)로 줄었지만 파인튜닝이 여전히 높음
  - 40 epoch (`_bnfix_e40`): 최고 90.3% (36 epoch 한 번, 마지막은 80.6~87.1% 사이), val 손실 0.25까지 천천히 내려감. 파인튜닝 20 epoch 93.5% (마지막 3 epoch 유지, val 손실 최저 0.236)보다 느리고 조금 낮음
  - [x] 발표 자료 5번(E1 수치·제목·노트)과 7번(한계에 버그 한 줄) 고침
  - seed 반복 (Colab T4, `_s1_bnfix`, `_s2_bnfix`, `..._e20`): 전이학습 10 epoch 83.9/87.1/90.3 → 평균 **87.1%**, 20 epoch 87.1/87.1/93.5 → **89.2%**. 파인튜닝 평균 92.4% / 94.6%와 차이 약 5%p, seed별로도 파인튜닝이 같거나 높음

## 시간이 남으면
- [ ] Grad-CAM 히트맵: 모델이 카메라를 보는지 확인. **흰 배경의 흰색 아이폰 15 Pro**(`g-zxi4HT2Rww8-unsplash.jpg`, ResNet이 계속 갤럭시로 틀림)부터 보기
- [ ] 같은 작가의 연작 사진을 한 셋에 몰아넣도록 `split.py` 수정 (지금은 test Unsplash 15장 중 8장이 같은 작가의 다른 사진과 train에 섞여 있어 점수가 낙관적)

## 발표·보고서에 넣을 내용
- E1 (seed 3개 평균): 전이학습 87.1% → 파인튜닝 92.4% (val, 10 epoch), 20 epoch는 89.2% vs 94.6%. seed 42만: 10 epoch 83.9 vs 90.3%, 20 epoch 87.1% vs 93.5%, 전이학습 40 epoch는 90.3% → 파인튜닝이 더 빨리, 조금 더 높게 감. (처음 77.4%는 BatchNorm 버그 때문, "발견한 오류" 참고)
- E2: 20 epoch까지 학습한 ResNet-18 val 평균 94.6% vs ConvNeXt-Tiny 2 epoch 만에 100% (seed 3개씩)
- 증강 on/off: val이 둘 다 100%라 구분 불가 → E4(`test_real`)에서 비교
- 저장 기준 수정 효과: test 확률 중앙값 93.1% → 99.9%
- 재현성: 같은 seed로 다시 학습하니 Colab GPU에서도 epoch별 기록이 똑같이 나옴
- E3 (로고 가림): ConvNeXt `_v2` 100% → 96.8% (흰 배경 흰색 아이폰 15 Pro 1장만 갤럭시로, p=0.45), ResNet-18 87.1% → 80.6% (틀린 사진 4 → 6장, 가린 아이폰 2장 추가로 틀림). 로고를 가려도 ConvNeXt는 거의 유지 → 로고보다 카메라 모양 등을 본다고 볼 수 있음
- E4 (실제 사진 20장): 4개 모델 모두 100%. 정답 확률 최솟값은 ConvNeXt `_v2` 0.992, ResNet-18 0.726
- 증강 on/off (저장 기준 수정 전 모델끼리): E3·E4 모두 100%로 정확도 차이 없음. 정답 확률 중앙값은 off가 오히려 높음 (test_real 0.983 vs 0.966) → 이 데이터에선 증강 효과 확인 못 함
- CPU 추론 시간 (이 PC): ConvNeXt-Tiny 약 85ms/장, ResNet-18 약 50ms/장
- 데모 포인트: 학습은 케이스 없는 사진만 썼는데 케이스 낀 폰도 맞힘 (12/7 웹캠 시험) → 학습 범위 밖 일반화 사례
- 한계: val·test가 각 31장(1장 = 3.2%p), 비슷한 연작 사진이 섞여 test 100%는 낙관적, 로고 의존 여부는 E3로 확인

## 완료
- [x] 기획서, README, 폴더 구조, 아이디어 발표 자료
- [x] 사진 수집: 아이폰 51 → 103장, 갤럭시 54 → 107장 (폴더블 포함으로 범위 변경)
- [x] 원본 정리 스크립트 `src/prepare_raw.py` (EXIF 회전, 투명 배경 → 흰색, 긴 변 1024px)
- [x] 분할 (`data/split.csv`, 중복 0장)
- [x] 학습 코드와 Colab 노트북 (1~13단계)
- [x] E1, E2, 증강 비교, seed 반복 (1차)
- [x] 저장 기준 수정(정확도 같으면 val 손실 낮은 epoch), ConvNeXt 재학습(`_v2`), ResNet-18 20 epoch (2차)
- [x] 최종 모델 결정 (val 기준), test 평가
- [x] 2차 학습 결과 커밋 (`results/`의 `_v2`, `_e20` 4개 실행, `summary.csv`)
