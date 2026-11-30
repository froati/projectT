# projectT — 카메라 모듈로 아이폰·갤럭시 구분하기

2026 컴퓨터비전응용 13조 팀 프로젝트

케이스를 벗긴 휴대폰 뒷면 사진 한 장으로 **아이폰인지 갤럭시인지** 맞히는 이진분류 모델과 로컬 웹앱을 만듭니다. 두 제조사는 카메라 모듈의 배치와 모양이 뚜렷하게 다릅니다. 아이폰은 사각 섬 안에 렌즈가 모여 있고, 최근 갤럭시는 렌즈가 세로로 따로 튀어나와 있습니다. 이 차이를 사전학습 CNN이 로고 없이도 학습할 수 있는지 확인합니다.

자세한 계획은 [팀플 기획서.md](팀플%20기획서.md)를 보세요.

> **진행 상태 (2026-11-30)**: 사진 수집 중이고, 분할·학습·평가 코드와 Colab 노트북이 준비되어 있습니다. 웹앱(`app/`)과 로고 가림 스크립트는 아직 없습니다.

## 목표

- 학습에 쓰지 않은 test셋에서 정확도 **90% 이상**, 직접 찍은 실제 사진에서도 확인
- 실험으로 답할 질문
  1. 수업에서 쓴 ResNet-18과 최신 사전학습 모델 ConvNeXt-Tiny 중 어느 쪽이 이 데이터에 더 맞는가?
  2. **로고를 가려도** 카메라 형태만으로 구분되는가?
  3. 인터넷 사진으로만 학습한 모델이 **직접 찍은 실제 사진**에도 통하는가?

## 데이터

학습 데이터는 **인터넷 사진만** 씁니다. 직접 찍은 사진은 실제 환경 평가에만 씁니다.

| 출처 | 용도 | 수량(클래스당) | 내용 |
| --- | --- | --- | --- |
| 인터넷 사진 | 학습·검증·test | 약 100장 (여러 기종을 고르게 섞음, 10개 이상) | 공식 사진, 리뷰, 중고 거래 사진. 기종별로 고르게 수집하고 중복 제거 |
| 직접 촬영 | 실제 환경 test만 | 폰 1대 이상 × 10장 | 케이스를 벗기고 강의실 책상·조명에서 촬영 |

- **범위**: 바 형태 스마트폰(예: 아이폰 11 이후, 갤럭시 S·A 시리즈)
- **파일 이름**: 인터넷 사진은 `iphone_15pro_012.jpg` (클래스, 기종, 번호), 직접 찍은 사진은 `galaxy_real_p01_005.jpg`
- **메타데이터**: `metadata.csv`에 파일, 클래스, 기종, 출처(공식/리뷰/중고/직접 촬영)를 기록
- **중복 제거**: 분할 전에 이미지 해시로 같은·비슷한 사진을 지움
- **무작위 분할**: 클래스 비율을 맞춰 70 / 15 / 15로 무작위 분할(seed 고정). 같은 기종이 train과 test에 함께 있어 점수가 다소 낙관적일 수 있으므로 `test_real`로 따로 확인
- **로고 가린 test셋**: test 사진의 로고 자리를 검은 박스로 가린 사본(`test_masked`)
- **실제 사진 test셋**: 직접 찍은 사진(`test_real`)은 분할하지 않고 평가에만 사용

## 모델과 실험

수업에서 쓴 ResNet-18을 기준으로, 이 주제(적은 데이터, 카메라 모듈의 세부 형태, 인터넷 사진 → 실제 사진)에 맞는 최신 사전학습 모델과 비교합니다.

| 역할 | 모델 | 학습 방식 |
| --- | --- | --- |
| 기준 | ResNet-18 | 전이학습(`fc`만) / 파인튜닝 |
| 주력 | ConvNeXt-Tiny | 파인튜닝 |

- 입력: 224×224, ImageNet 평균·표준편차 정규화
- 학습: `CrossEntropyLoss`, SGD(momentum 0.9) 또는 AdamW, lr 0.001(파인튜닝은 0.0001도 시도), epoch 5~10
- 증강: 무작위 자르기, 좌우 뒤집기, 밝기·대비 변화, 작은 회전 (실제 촬영 환경의 조명·각도 변화 대비)
- **모델 선택은 val 정확도로만** 합니다. 차이가 작으면 seed 3번 평균으로 보고, 비슷하면 작고 빠른 모델을 고릅니다. test셋은 최종 모델을 정한 뒤 한 번씩만 평가합니다.

| 실험 | 비교 | 질문 |
| --- | --- | --- |
| E1 학습 방법 | ResNet-18 전이학습 vs 파인튜닝 | 백본까지 학습해야 하는가 |
| E2 모델 | ResNet-18 vs ConvNeXt-Tiny | 최신 모델이 수업 모델보다 나은가 |
| E3 로고 가림 | `test` vs `test_masked`, 모델별 하락 폭 | 카메라 형태만으로 구분되는가 |
| E4 실제 환경 | 인터넷 `test` vs 직접 찍은 `test_real`, 증강 전후 | 인터넷 사진으로 학습한 모델이 실제 사진에 통하는가 |

평가는 정확도, 혼동행렬, 학습 곡선, 추론 시간으로 하고, 결과는 모델마다 `val / test / test_masked / test_real / 추론 시간` 한 표로 정리합니다. 틀린 사진은 기종·출처별로 분석하고, 시간이 남으면 Grad-CAM으로 모델이 카메라 모듈을 보는지 확인합니다.

## 웹앱

노트북에서 도는 Python 웹앱(Gradio 또는 Streamlit)입니다. 사진을 올리면 "아이폰 / 갤럭시"와 클래스별 확률을 보여 줍니다. 학습된 가중치(`.pth`)를 불러와 학습 때와 같은 검증용 transform으로 예측합니다.

## 폴더 구조

사진 데이터는 저장소에 포함합니다(수업 과제용). 모델 가중치(`.pth`)와 분할된 복사본(`data/train|val|test`)은 올리지 않습니다(`.gitignore`). 분할 결과는 `data/split.csv`에 기록되어 같은 seed로 다시 만들 수 있습니다.

```
projectT/
├── data/
│   ├── raw/{iphone,galaxy}/         # 인터넷 사진 원본 (분할 전)
│   ├── train/{iphone,galaxy}/       # ImageFolder 형식, 무작위 분할 결과
│   ├── val/{iphone,galaxy}/
│   ├── test/{iphone,galaxy}/
│   ├── test_masked/{iphone,galaxy}/ # 로고 가린 test셋 (E3)
│   ├── test_real/{iphone,galaxy}/   # 직접 찍은 실제 사진 test셋 (E4)
│   ├── split.csv                    # 어떤 사진이 어느 셋으로 갔는지
│   └── duplicates.csv               # 분할할 때 중복으로 빠진 사진
├── src/
│   ├── transforms.py  # 학습과 웹앱이 같이 쓰는 전처리 (정사각형 여백 → 224 → 정규화)
│   ├── models.py      # ResNet-18, ConvNeXt-Tiny 만들기와 .pth 불러오기
│   ├── split.py       # 중복 제거, 무작위 70/15/15 분할
│   ├── train.py       # 학습, val 최고 epoch 가중치 저장
│   ├── evaluate.py    # test·test_masked·test_real 평가
│   └── predict.py     # 사진 한 장 예측 (웹앱에서 사용)
├── notebooks/
│   └── train_colab.ipynb  # Colab에서 분할부터 평가까지 순서대로 실행
├── app/               # 웹앱 (예정)
├── checkpoints/       # 학습한 가중치 .pth (Git 제외)
├── results/           # 실험별 metrics.json, 학습 곡선, 평가 결과, summary.csv
└── docs/              # 보고서
```

## 실행 방법

### Colab (추천)
[notebooks/train_colab.ipynb](notebooks/train_colab.ipynb)를 Colab에서 열고 런타임을 **T4 GPU**로 바꾼 뒤 위에서부터 실행합니다. 가중치와 결과는 Google Drive의 `MyDrive/projectT/`에 저장됩니다.

### 로컬
```bash
pip install -r requirements.txt

# 1. 분할 (중복 검사 + 무작위 70/15/15, seed 고정)
python src/split.py --seed 42

# 2. 학습 (val 정확도가 가장 높은 epoch을 checkpoints/에 저장)
python src/train.py --model resnet18 --mode transfer     # E1
python src/train.py --model resnet18 --mode finetune     # E1
python src/train.py --model convnext_tiny --mode finetune  # E2
python src/train.py --model convnext_tiny --mode finetune --aug off  # 증강 전후

# 3. val로 최종 모델을 고른 뒤 test셋 평가 (E3·E4 포함, 사진이 없는 셋은 건너뜀)
python src/evaluate.py --ckpt checkpoints/convnext_tiny_finetune_augon_s42.pth

# 사진 한 장 예측
python src/predict.py --ckpt checkpoints/convnext_tiny_finetune_augon_s42.pth 사진.jpg
```

기본값: epoch 10, batch 16, ResNet-18은 SGD(momentum 0.9, lr 0.001), ConvNeXt-Tiny는 AdamW(lr 0.0001). `--epochs`, `--lr`, `--optimizer`, `--seed`로 바꿀 수 있습니다.

## 일정

| 날짜 | 할 일 |
| --- | --- |
| 11/30 (월) | 기획서 작성 |
| 12/1 | 인터넷 사진 수집 (A 아이폰, B 갤럭시) |
| 12/2 | 중복 제거와 무작위 분할, 로고 가린 사본, 실제 사진 촬영, 웹앱 뼈대 |
| 12/3 | E1, E2 모델 학습, 웹앱에 모델 연결 |
| 12/4 | E2 마무리, E3, E4, 오류 분석과 추가 수집 |
| 12/5~12/6 | val로 최종 모델 확정, PPT, 보고서, README |
| **12/7 (월)** | **최종발표 · 데모 (7분: 발표 5분 + 데모 2분)** |

## 역할

| 담당 | 맡은 일 |
| --- | --- |
| 팀원 A | 아이폰 사진 수집, 중복 제거와 무작위 분할, 모델 학습과 실험 E1~E4 |
| 팀원 B | 갤럭시 사진 수집, 로고 가린 test셋, 실제 사진 test셋 촬영, 오류 분석과 추가 수집, 웹앱(Grad-CAM 포함)과 데모 |
| 공동 | README, 코드 주석, PPT, 보고서 |
