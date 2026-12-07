# projectT — 카메라 모듈로 아이폰·갤럭시 구분하기

2026 컴퓨터비전응용 13조 팀 프로젝트

휴대폰 뒷면 사진 한 장을 보고 **아이폰인지 갤럭시인지** 맞히는 이진분류 모델과 로컬 웹앱입니다. 두 제조사는 카메라 배치가 다릅니다. 아이폰은 사각 섬 안에 렌즈가 모여 있고, 최근 갤럭시는 렌즈가 하나씩 따로 세로로 놓여 있습니다. 사전학습 CNN이 로고 없이 이 차이만으로 구분할 수 있는지 확인합니다.

**결론**: 최종 모델 ConvNeXt-Tiny는 test 31장을 모두 맞혔고, 로고를 가려도 96.8%(30/31), 직접 찍은 사진 20장도 모두 맞혔습니다. 케이스 사진 없이 학습했지만 케이스 낀 사진 6장도 모두 맞혔습니다.

계획: [팀플 기획서.md](팀플%20기획서.md) · 학습 순서: [학습 계획.md](학습%20계획.md) · 할 일: [TODO.md](TODO.md) · 발표 대본: [docs/발표대본.md](docs/발표대본.md)

## 한눈에 보기

| 항목 | 내용 |
| --- | --- |
| 문제 | 폰 뒷면 사진 → 아이폰 / 갤럭시 (2클래스) |
| 데이터 | 인터넷 사진 210장(아이폰 103, 갤럭시 107) → train 148 / val 31 / test 31, 직접 찍은 사진 20장(평가 전용) |
| 모델 | ResNet-18(수업 모델, 기준) vs ConvNeXt-Tiny(최신 모델) |
| 최종 모델 | `convnext_tiny_finetune_augon_s42_v2` — val 100%, test 100% |
| 결과물 | 학습·평가 코드, Grad-CAM, 로컬 웹앱(Gradio, 폰에서 QR로 접속), 발표 7분(발표 5분 + 데모 2분) |

## 결과

### 최종 평가 (`results/summary.csv`, 발표 노트북 CPU)

모델은 val 정확도로만 골랐고, test셋 세 가지는 최종 모델을 정한 뒤 한 번씩만 평가했습니다.

| 모델 | val | test | test_masked (E3) | test_real (E4) | CPU 추론 |
| --- | --- | --- | --- | --- | --- |
| **ConvNeXt-Tiny 파인튜닝 (`_v2`, 최종)** | 100% | 100% | 96.8% | 100% | 85ms/장 |
| ResNet-18 파인튜닝 20 epoch | 93.5% | 87.1% | 80.6% | 100% | 51ms/장 |

val·test는 각 31장이라 1장이 3.2%p입니다.

### 실험별 정리

| 실험 | 비교 | 결과 |
| --- | --- | --- |
| E1 학습 방법 | ResNet-18 전이학습(마지막 층만) vs 파인튜닝(전체), seed 3개 평균 val | 10 epoch 87.1% vs **92.4%**, 20 epoch 89.2% vs **94.6%**. seed별로도 파인튜닝이 같거나 높음 |
| E2 모델 | ResNet-18 vs ConvNeXt-Tiny | ResNet-18은 20 epoch에 val 평균 94.6%, ConvNeXt-Tiny는 **2 epoch 만에 100%** (seed 3개 모두) |
| E3 로고 가림 | `test` vs `test_masked` | ConvNeXt 100% → **96.8%** (흰 배경의 흰색 아이폰 1장만 틀림), ResNet-18 87.1% → 80.6% → ConvNeXt가 로고에 덜 기댐 |
| E4 실제 환경 | `test` vs `test_real`(직접 찍은 사진 20장) | 두 모델 모두 100%. 정답 확률 최솟값은 ConvNeXt 0.992, ResNet-18 0.726 |
| 증강 on/off | ConvNeXt-Tiny 증강 켬 vs 끔 | val·E3·E4 모두 100%로 차이 없음 → 이 데이터에선 증강 효과를 확인하지 못함 |

- **Grad-CAM**: 로고가 보이면 로고와 카메라를 함께 보고, 같은 사진에서 로고를 가리면 시선이 카메라 렌즈로 옮겨갑니다. 그림은 `results/convnext_tiny_finetune_augon_s42_v2/gradcam_*.png`.
- **케이스 낀 사진**: 학습에 케이스 사진을 넣지 않았지만 케이스 낀 사진 6장([data/테스트 사진 케이스 포함/](data/테스트%20사진%20케이스%20포함/))을 모두 맞혔습니다(`gradcam_test_case.png`).
- **저장 기준**: val 정확도가 같으면 val 손실이 낮은 epoch를 저장하도록 바꾸자 test 정답 확률 중앙값이 93.1% → 99.9%로 올랐습니다.
- **재현성**: 분할·학습 모두 seed를 고정해서, 같은 seed로 다시 학습하면 epoch별 기록이 똑같이 나옵니다.

### 발견한 버그: 전이학습 BatchNorm

전이학습에서 가중치는 고정했지만 `model.train()`이 고정한 층의 BatchNorm까지 학습 모드로 바꿔, batch 통계로 ImageNet running mean/var를 덮어썼습니다(버퍼라서 `requires_grad`를 꺼도 막히지 않음). 손실 그래프가 튀고 16 epoch부터 train 손실이 다시 올랐습니다(0.31 → 0.59). [src/train.py](src/train.py)의 `run_epoch`에서 학습하지 않는 BatchNorm을 평가 모드로 두도록 고쳤고, 전이학습 val이 77.4% → 83.9%(seed 42, 10 epoch)로 올랐습니다. 위 E1 수치는 모두 고친 뒤 값이고, 이름 끝이 `_bnfix`인 실행입니다. 파인튜닝과 ConvNeXt(LayerNorm)는 영향이 없습니다.

### 한계

- val·test가 각 31장뿐이라 1장에 3.2%p가 움직입니다.
- 같은 작가의 비슷한 연작 사진이 train과 test에 나뉘어 있어 test 100%는 낙관적입니다. 그래서 직접 찍은 `test_real`로 따로 확인했습니다.
- 증강 효과는 확인하지 못했습니다.

## 데이터

| 셋 | 수량 | 내용 |
| --- | --- | --- |
| `data/raw/{iphone,galaxy}/` | 103 / 107장 | 인터넷 사진(Unsplash 약 절반, 공식·리뷰·중고 거래 사진). 뒷면만, 바 형태·폴더블 포함, 케이스·목업 제외 |
| `data/test_masked/` | 31장 | test 사진에서 로고를 검은 박스로 가림(19장에 박스, 로고가 안 보이는 12장은 그대로). 좌표는 `boxes.csv` |
| `data/test_real/` | 20장 | 직접 찍은 사진, 클래스당 10장. 원래 파일 이름은 `sources.csv` |
| `data/테스트 사진 케이스 포함/` | 6장 | 케이스 낀 폰 사진 (Grad-CAM 확인용) |

- **파일 이름**: 클래스는 폴더로 구분하므로 인터넷 사진은 받은 이름 그대로 둡니다. 직접 찍은 사진만 `galaxy_real_005.jpg`처럼 붙입니다.
- **원본 정리**: [src/prepare_raw.py](src/prepare_raw.py)가 EXIF 회전, 투명 배경 → 흰색, 긴 변 1024px 축소를 합니다.
- **중복 제거**: 같은 사진이나 크기만 다른 사본은 분할 전에 자동으로 뺍니다(`data/duplicates.csv`, 현재 0장).
- **분할**: 클래스 비율을 맞춰 70 / 15 / 15로 무작위 분할, seed 42 고정(`data/split.csv`).

## 모델과 학습

| 모델 | 학습 방식 | 마지막 층 | 기본 최적화 |
| --- | --- | --- | --- |
| ResNet-18 | 전이학습 / 파인튜닝 | `fc` → 2개 출력 | SGD(momentum 0.9), lr 0.001 |
| ConvNeXt-Tiny | 파인튜닝 | `classifier[2]` → 2개 출력 | AdamW, lr 0.0001 |

- 둘 다 `torchvision`의 ImageNet 사전학습 가중치를 씁니다. 처음 실행할 때 자동으로 내려받습니다.
- **입력**: 폰 사진은 세로로 길고 카메라가 위쪽 구석에 있어서, 자르지 않고 정사각형 여백을 채운 뒤 224×224로 줄이고 ImageNet 평균·표준편차로 정규화합니다.
- **증강**: 무작위 자르기(75% 이상 유지), 좌우 뒤집기, 작은 회전, 밝기·대비 변화.
- **기본값**: epoch 10, batch 16, seed 42. val 정확도가 가장 높은 epoch, 같으면 val 손실이 낮은 epoch의 가중치를 저장합니다.

## 실행 방법

### 웹앱 (데모)

```bash
pip install -r requirements.txt          # 발표 노트북은 conda `cv` 환경에 설치되어 있음

python app/app.py            # 노트북에서만: http://127.0.0.1:7860
python app/app.py --lan      # 같은 Wi-Fi의 폰에서 접속
python app/app.py --share    # 공개 https 링크 (Wi-Fi로 안 붙을 때, 인터넷 필요)
```

- 가중치 `checkpoints/convnext_tiny_finetune_augon_s42_v2.pth`가 있어야 합니다(Git 제외, Google Drive `MyDrive/projectT/checkpoints/`에 있음). 다른 가중치는 `--ckpt`로 지정합니다.
- **예측** 탭: 사진 업로드나 카메라 촬영 → 클래스별 확률. 폰에서는 후면 카메라로 바로 찍습니다. 예시 사진(실제 사진·로고 가린 사진)과 최근 예측 5장이 나오고, 눌러서 다시 예측할 수 있습니다.
- **폰 접속 (QR)** 탭: `--lan`이나 `--share`로 켰을 때 접속 주소 QR 코드를 보여 줍니다.

### 학습 (Colab 추천)

[notebooks/train_colab.ipynb](notebooks/train_colab.ipynb)를 Colab에서 열고 런타임을 **T4 GPU**로 바꾼 뒤 위에서부터 실행합니다. 분할 → E1 → E2 → 증강 비교 → val 비교 → test 평가 순서이고, 가중치와 결과는 Google Drive `MyDrive/projectT/`에 저장됩니다. 전이학습 seed 반복과 50 epoch 실험은 [transfer_seeds_colab.ipynb](notebooks/transfer_seeds_colab.ipynb), [transfer_e50_colab.ipynb](notebooks/transfer_e50_colab.ipynb)에 있습니다.

### 로컬 명령

```bash
# 0. 원본 정리 (사진을 새로 넣었을 때)
python src/prepare_raw.py

# 1. 분할 (중복 검사 + 무작위 70/15/15)
python src/split.py --seed 42

# 2. 학습 (가중치는 checkpoints/, 기록은 results/<실행 이름>/)
python src/train.py --model resnet18 --mode transfer                  # E1
python src/train.py --model resnet18 --mode finetune                  # E1, E2
python src/train.py --model convnext_tiny --mode finetune             # E2
python src/train.py --model convnext_tiny --mode finetune --aug off   # 증강 전후

# 3. 로고 가린 test셋 만들기 (사진마다 마우스로 로고에 박스)
python src/mask_logo.py

# 4. val로 최종 모델을 고른 뒤 test셋 평가 (사진이 없는 셋은 건너뜀)
python src/evaluate.py --ckpt checkpoints/convnext_tiny_finetune_augon_s42_v2.pth

# 5. Grad-CAM 히트맵 (results/<실행 이름>/gradcam_<셋>.png)
python src/gradcam.py --ckpt checkpoints/convnext_tiny_finetune_augon_s42_v2.pth

# 사진 한 장 예측
python src/predict.py --ckpt checkpoints/convnext_tiny_finetune_augon_s42_v2.pth 사진.jpg
```

실행 이름은 `모델_방식_aug{on|off}_s{seed}` 형식이고, epoch을 10이 아닌 값으로 바꾸면 끝에 `_e{epoch}`이 붙습니다(`--name`으로 직접 지정 가능). `--epochs`, `--lr`, `--optimizer`, `--seed`로 설정을 바꿀 수 있습니다.

## 폴더 구조

사진은 저장소에 포함합니다(수업 과제용). 분할된 복사본(`data/train|val|test`)과 가중치(`.pth`)는 다시 만들 수 있어서 올리지 않습니다.

```
projectT/
├── data/
│   ├── raw/{iphone,galaxy}/         # 인터넷 사진 원본
│   ├── train|val|test/              # split.py가 만드는 분할 결과 (Git 제외)
│   ├── test_masked/{iphone,galaxy}/ # 로고 가린 test셋 (E3)
│   ├── test_real/{iphone,galaxy}/   # 직접 찍은 사진 (E4)
│   ├── 테스트 사진 케이스 포함/     # 케이스 낀 사진 (Grad-CAM 확인용)
│   ├── split.csv                    # 사진별 분할 기록
│   └── duplicates.csv               # 중복으로 빠진 사진
├── src/
│   ├── transforms.py   # 전처리 (학습과 웹앱이 같이 씀)
│   ├── models.py       # 모델 만들기, .pth 불러오기
│   ├── prepare_raw.py  # 원본 정리 (회전, 투명 배경, 크기 축소)
│   ├── split.py        # 중복 제거, 무작위 분할
│   ├── train.py        # 학습
│   ├── mask_logo.py    # 로고 가린 test셋 만들기 (E3)
│   ├── evaluate.py     # test셋 평가
│   ├── gradcam.py      # Grad-CAM 히트맵
│   └── predict.py      # 사진 한 장 예측 (웹앱이 씀)
├── notebooks/          # Colab 노트북 (학습, 전이학습 seed 반복, 50 epoch)
├── app/app.py          # 웹앱 (Gradio)
├── checkpoints/        # 학습한 가중치 (Git 제외)
├── results/            # 실행별 학습 기록·곡선·평가·Grad-CAM, summary.csv
├── docs/발표대본.md    # 최종발표 대본, 질의응답 준비
├── requirements.txt    # 발표 노트북·로컬 실행용 (Colab은 설치 불필요)
├── TODO.md
└── 팀플 기획서.md
```

## 일정과 역할

최종발표는 **12/7(월) 7분**(발표 5분 + 데모 2분)입니다. 한동재가 0:00–1:55(표지 ~ 모델), 정윤서가 1:55–7:00(E1·E2, BatchNorm 버그, E3·E4, Grad-CAM, 결론, 데모)을 맡습니다.

| 담당 | 맡은 일 |
| --- | --- |
| 한동재 | 아이폰 사진 수집, 분할, 학습과 실험 E1~E4, 최종 모델 선택 |
| 정윤서 | 갤럭시 사진 수집, 로고 가린 test셋, 실제 사진 촬영, 오류 분석, 웹앱과 데모 |
| 공동 | README, 코드 주석, 발표 자료, 보고서, 팀플 소감 |
