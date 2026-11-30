"""모델 만들기와 체크포인트 불러오기. 학습, 평가, 웹앱이 같이 쓴다."""
import torch
import torch.nn as nn
from torchvision import models

MODEL_NAMES = ("resnet18", "convnext_tiny")


def build_model(name: str, num_classes: int = 2, mode: str = "finetune", pretrained: bool = True):
    """ImageNet 사전학습 모델을 불러와 마지막 층을 num_classes 출력으로 바꾼다.

    mode="transfer": 마지막 층만 학습(나머지는 고정)
    mode="finetune": 전체 층 학습
    """
    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        head = model.fc
    elif name == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.convnext_tiny(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
        head = model.classifier
    else:
        raise ValueError(f"모델 이름은 {MODEL_NAMES} 중 하나여야 합니다: {name}")

    if mode == "transfer":
        for p in model.parameters():
            p.requires_grad = False
        for p in head.parameters():
            p.requires_grad = True
    elif mode != "finetune":
        raise ValueError(f"mode는 transfer 또는 finetune이어야 합니다: {mode}")
    return model


def save_checkpoint(path, model, model_name, mode, classes, extra=None):
    torch.save({
        "model_name": model_name,
        "mode": mode,
        "classes": list(classes),
        "state_dict": model.state_dict(),
        **(extra or {}),
    }, path)


def load_checkpoint(path, device="cpu"):
    """학습한 .pth를 불러온다. 사전학습 가중치를 다시 받지 않으므로 인터넷이 없어도 된다."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], num_classes=len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
