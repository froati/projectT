# projectT — 카메라 모듈로 아이폰·갤럭시 구분하기

2026 컴퓨터비전응용 13조 팀 프로젝트

케이스를 벗긴 휴대폰 뒷면 사진 한 장을 보고 **아이폰인지 갤럭시인지** 맞히는 이진분류 모델과 로컬 웹앱입니다. 두 제조사는 카메라 배치가 다릅니다. 아이폰은 렌즈가 한곳에 모여 있고, 최근 갤럭시는 렌즈가 하나씩 따로 세로로 놓여 있습니다. 사전학습 CNN이 로고 없이 이 차이만으로 구분할 수 있는지 확인합니다.

> **진행 상태 (2026-11-30)**: 사진 수집 중(아이폰 51장, 갤럭시 54장)입니다. 분할·학습·평가 코드와 Colab 노트북은 준비되어 있지만 아직 실행 전입니다. 웹앱(`app/`)과 로고 가림 스크립트는 아직 없습니다.
>
> 계획: [팀플 기획서.md](팀플%20기획서.md) · 학습: [학습 계획.md](학습%20계획.md) · 할 일: [TODO.md](TODO.md)

## 한눈에 보기

| 항목 | 내용 |
| --- | --- |
| 문제 | 폰 뒷면 사진 → 아이폰 / 갤럭시 (2클래스) |
| 데이터 | 인터넷 사진 클래스당 약 100장(학습·검증·test), 직접 찍은 사진 약 20장(평가 전용) |
| 모델 | ResNet-18(수업 모델, 기준) vs ConvNeXt-Tiny(최신 모델) |
| 목표 | test 정확도 90% 이상, 직접 찍은 사진에서도 확인 |
| 결과물 | 학습 코드, 로컬 웹앱(Gradio), 발표 7분(발표 5분 + 데모 2분), 보고서 |

## 실험

| 실험 | 비교 | 답하는 질문 |
| --- | --- | --- |
| E1 학습 방법 | ResNet-18 전이학습(마지막 층만) vs 파인튜닝(전체) | 모델 전체를 다시 학습해야 하는가 |
| E2 모델 | ResNet-18 vs ConvNeXt-Tiny | 최신 모델이 수업 모델보다 나은가 |
| E3 로고 가림 | `test` vs `test_masked`(로고를 검은 박스로 가림) | 로고 없이 카메라 모양만으로 구분되는가 |
| E4 실제 환경 | `test` vs `test_real`(직접 찍은 사진), 증강 전후 | 인터넷 사진으로 배운 모델이 실제 사진에도 통하는가 |

- **모델은 val 정확도로만 고릅니다.** test셋 세 가지는 최종 모델을 정한 뒤 한 번씩만 평가합니다.
- 결과는 모델마다 `val / test / test_masked / test_real / 추론 시간`을 한 표(`results/summary.csv`)로 정리합니다.

## 데이터

| 출처 | 용도 | 수량(클래스당) | 내용 |
| --- | --- | --- | --- |
| 인터넷 사진 | 학습·검증·test | 약 100장 | 공식 사진, 리뷰, 중고 거래 사진. 다양한 색상·각도·배경 |
| 직접 촬영 | 실제 환경 평가만 | 폰 1대 이상 × 10장 | 케이스를 벗기고 강의실 책상·조명에서 촬영 |

- **범위**: 케이스를 씌우지 않은 폰의 뒷면만 씁니다(바 형태와 폴더블 모두 포함). 케이스 사진과 그림(목업)은 뺍니다.
- **파일 이름**: 클래스는 폴더(`iphone/`, `galaxy/`)로 구분하므로 인터넷 사진은 받은 이름 그대로 둡니다. 직접 찍은 사진만 `galaxy_real_005.jpg`처럼 붙입니다.
- **중복 제거**: 같은 사진이나 크기만 다른 사본은 분할 전에 자동으로 뺍니다(`data/duplicates.csv`).
- **분할**: 클래스 비율을 맞춰 70 / 15 / 15로 무작위 분할하고 seed를 고정합니다(`data/split.csv`). 비슷한 인터넷 사진이 train과 test에 나뉘어 점수가 다소 높게 나올 수 있어서, 직접 찍은 `test_real`로 따로 확인합니다.

## 모델과 학습

| 모델 | 학습 방식 | 마지막 층 | 기본 최적화 |
| --- | --- | --- | --- |
| ResNet-18 | 전이학습 / 파인튜닝 | `fc` → 2개 출력 | SGD(momentum 0.9), lr 0.001 |
| ConvNeXt-Tiny | 파인튜닝 | `classifier[2]` → 2개 출력 | AdamW, lr 0.0001 |

- 둘 다 `torchvision`의 ImageNet 사전학습 가중치를 씁니다. 처음 실행할 때 자동으로 내려받습니다.
- **입력**: 폰 사진은 세로로 길고 카메라가 위쪽 구석에 있어서, 자르지 않고 정사각형 여백을 채운 뒤 224×224로 줄이고 ImageNet 평균·표준편차로 정규화합니다.
- **증강**: 무작위 자르기(75% 이상 유지), 좌우 뒤집기, 작은 회전, 밝기·대비 변화.
- **기본값**: epoch 10, batch 16, seed 42. val 정확도가 가장 높은 epoch의 가중치를 저장합니다.

## 실행 방법

### Colab (추천)

[notebooks/train_colab.ipynb](notebooks/train_colab.ipynb)를 Colab에서 열고 런타임을 **T4 GPU**로 바꾼 뒤 위에서부터 실행합니다. 분할 → E1 → E2 → 증강 비교 → val 비교 → test 평가 순서입니다. 가중치와 결과는 Google Drive의 `MyDrive/projectT/`에 저장됩니다.

### 로컬

```bash
pip install -r requirements.txt

# 0. 원본 정리 (사진을 새로 넣었을 때: EXIF 회전, 투명 배경→흰색, 긴 변 1024px로 축소)
python src/prepare_raw.py

# 1. 분할 (중복 검사 + 무작위 70/15/15)
python src/split.py --seed 42

# 2. 학습 (가중치는 checkpoints/, 기록은 results/<실행 이름>/)
python src/train.py --model resnet18 --mode transfer                  # E1
python src/train.py --model resnet18 --mode finetune                  # E1, E2
python src/train.py --model convnext_tiny --mode finetune             # E2
python src/train.py --model convnext_tiny --mode finetune --aug off   # 증강 전후

# 3. val로 최종 모델을 고른 뒤 test셋 평가 (사진이 없는 셋은 건너뜀)
python src/evaluate.py --ckpt checkpoints/convnext_tiny_finetune_augon_s42.pth

# 사진 한 장 예측
python src/predict.py --ckpt checkpoints/convnext_tiny_finetune_augon_s42.pth 사진.jpg
```

실행 이름은 `모델_방식_aug{on|off}_s{seed}` 형식이고, epoch을 10이 아닌 값으로 바꾸면 끝에 `_e{epoch}`이 붙습니다. val 정확도가 가장 높은 epoch을 저장하되, 정확도가 같으면 val 손실이 낮은 epoch을 저장합니다. `--epochs`, `--lr`, `--optimizer`, `--seed`로 설정을 바꿀 수 있습니다.

## 폴더 구조

사진은 저장소에 포함합니다(수업 과제용). 분할된 복사본(`data/train|val|test`)과 가중치(`.pth`)는 다시 만들 수 있어서 올리지 않습니다.

```
projectT/
├── data/
│   ├── raw/{iphone,galaxy}/         # 인터넷 사진 원본
│   ├── train|val|test/              # split.py가 만드는 분할 결과 (Git 제외)
│   ├── test_masked/{iphone,galaxy}/ # 로고 가린 test셋 (E3)
│   ├── test_real/{iphone,galaxy}/   # 직접 찍은 사진 (E4)
│   ├── split.csv                    # 사진별 분할 기록
│   └── duplicates.csv               # 중복으로 빠진 사진
├── src/
│   ├── transforms.py   # 전처리 (학습과 웹앱이 같이 씀)
│   ├── models.py       # 모델 만들기, .pth 불러오기
│   ├── prepare_raw.py  # 원본 정리 (회전, 투명 배경, 크기 축소)
│   ├── split.py        # 중복 제거, 무작위 분할
│   ├── train.py        # 학습
│   ├── evaluate.py     # test셋 평가
│   └── predict.py      # 사진 한 장 예측 (웹앱용)
├── notebooks/train_colab.ipynb
├── app/                # 웹앱 (예정)
├── checkpoints/        # 학습한 가중치 (Git 제외)
├── results/            # 학습 기록, 학습 곡선, 평가 결과, summary.csv
├── docs/               # 보고서
├── requirements.txt    # 발표용 PC·로컬 실행용 (Colab은 설치 불필요)
├── TODO.md
└── 팀플 기획서.md
```

## 일정과 역할

마감은 **12/7(월) 최종발표 7분**(발표 5분 + 데모 2분)입니다. 발표는 팀원 A가 주제·데이터·모델·E1·E2를, 팀원 B가 E3·E4·결론·데모를 맡습니다. 날짜별 할 일은 [TODO.md](TODO.md)에 있습니다.

| 담당 | 맡은 일 |
| --- | --- |
| 팀원 A | 아이폰 사진 수집, 분할, 학습과 실험 E1~E4, 최종 모델 선택 |
| 팀원 B | 갤럭시 사진 수집, 로고 가린 test셋, 실제 사진 촬영, 오류 분석, 웹앱과 데모 |
| 공동 | README, 코드 주석, 발표 자료, 보고서, 팀플 소감 |
