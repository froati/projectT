"""학습과 웹앱이 같이 쓰는 이미지 전처리.

웹앱(app/)도 반드시 이 파일의 get_eval_transform()을 써야 학습 때와 같은 입력이 들어간다.
"""
from PIL import Image
from torchvision import transforms as T

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# 정사각형으로 맞출 때 채우는 색. ImageNet 평균색이라 정규화하면 0에 가깝다.
PAD_COLOR = tuple(int(m * 255) for m in IMAGENET_MEAN)


class PadToSquare:
    """긴 변에 맞춰 정사각형으로 여백을 채운다.

    폰 뒷면 사진은 세로로 길고 카메라가 위쪽 구석에 있다.
    CenterCrop을 쓰면 카메라가 잘려 나갈 수 있어서, 자르지 않고 여백을 채운다.
    """

    def __init__(self, fill=PAD_COLOR):
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), self.fill)
        canvas.paste(img, ((side - w) // 2, (side - h) // 2))
        return canvas


def get_eval_transform():
    """검증·테스트·웹앱용: 여백 채우기 → 224×224 → 정규화."""
    return T.Compose([
        PadToSquare(),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_train_transform(augment: bool = True):
    """학습용. augment=False면 검증용과 같다(증강 전후 비교용)."""
    if not augment:
        return get_eval_transform()
    return T.Compose([
        PadToSquare(),
        # 카메라가 잘리지 않도록 원본의 75% 이상을 남긴다.
        T.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0), ratio=(0.85, 1.18)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10, fill=PAD_COLOR),
        # 실제 촬영 환경의 조명 차이를 흉내 낸다.
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
