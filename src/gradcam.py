"""Grad-CAM: 모델이 사진의 어디를 보고 예측했는지 히트맵으로 그린다.

사용법:
    python src/gradcam.py --ckpt checkpoints/convnext_tiny_finetune_augon_s42_v2.pth
    python src/gradcam.py --ckpt <경로> --sets test test_masked test_real

결과: results/<실행 이름>/gradcam_<셋>.png  (사진마다 입력, 히트맵 겹침, 파일 이름·정답·예측·확률)

예측한 클래스 점수의 기울기로 마지막 특징 지도(ConvNeXt: features[-1], ResNet: layer4)의
채널별 중요도를 구하고, 그 가중합에서 양수 부분만 남겨 224×224로 키운다.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from evaluate import list_set
from models import load_checkpoint
from transforms import IMAGENET_MEAN, IMAGENET_STD, get_eval_transform

ROOT = Path(__file__).resolve().parent.parent
TILE = 224


def target_layer(model, model_name):
    return model.layer4 if model_name == "resnet18" else model.features[-1]


def grad_cam(model, layer, x):
    """(히트맵 0~1 224×224, 클래스별 확률)."""
    store = {}
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    try:
        out = model(x)
        prob = torch.softmax(out, dim=1)[0].detach()
        model.zero_grad()
        out[0, int(prob.argmax())].backward()
    finally:
        h1.remove()
        h2.remove()
    act, grad = store["act"][0], store["grad"][0]           # (C, h, w)
    weights = grad.mean(dim=(1, 2))                          # 채널별 중요도
    cam = torch.relu((weights[:, None, None] * act).sum(0))
    cam = torch.nn.functional.interpolate(cam[None, None], size=(TILE, TILE), mode="bilinear",
                                          align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().numpy(), prob.numpy()


def to_image(x):
    """정규화된 입력 텐서 → 모델이 본 그대로의 224×224 사진."""
    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]
    a = (x[0].detach() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    return (a * 255).astype(np.uint8)


def overlay(rgb, cam, alpha=0.5):
    """히트맵(파랑 → 빨강)을 사진 위에 겹친다."""
    c = cam[..., None]
    heat = np.concatenate([np.clip(2 * c, 0, 1), np.clip(2 - np.abs(4 * c - 2), 0, 1) * 0.8,
                           np.clip(1 - 2 * c, 0, 1)], axis=2) * 255
    return (rgb * (1 - alpha) + heat * alpha).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sets", nargs="+", default=["test", "test_masked", "test_real"])
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args()

    model, ckpt = load_checkpoint(args.ckpt, "cpu")
    classes = ckpt["classes"]
    name = ckpt.get("run_name", Path(args.ckpt).stem)
    layer = target_layer(model, ckpt["model_name"])
    tf = get_eval_transform()
    out_dir = Path(args.results) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    for s in args.sets:
        items = list_set(Path(args.data) / s, classes)
        if not items:
            print(f"  {s}: 사진 없음, 건너뜀")
            continue
        cols = 6
        rows = math.ceil(len(items) / cols)
        cell_w, cell_h = TILE * 2 + 12, TILE + 40
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (250, 250, 248))
        draw = ImageDraw.Draw(sheet)
        for k, (path, label) in enumerate(items):
            x = tf(Image.open(path).convert("RGB")).unsqueeze(0).requires_grad_(True)
            cam, prob = grad_cam(model, layer, x)
            rgb = to_image(x)
            pred = int(prob.argmax())
            ox, oy = (k % cols) * cell_w, (k // cols) * cell_h
            sheet.paste(Image.fromarray(rgb), (ox, oy))
            sheet.paste(Image.fromarray(overlay(rgb, cam)), (ox + TILE + 4, oy))
            ok = "O" if pred == label else "X"
            text = f"{ok} {classes[label]}->{classes[pred]} {prob[pred]:.2f}  {path.stem[:22]}"
            draw.text((ox + 2, oy + TILE + 4), text, fill=(20, 20, 20) if ok == "O" else (200, 30, 30))
        dst = out_dir / f"gradcam_{s}.png"
        sheet.save(dst)
        print(f"  {s}: {len(items)}장 → {dst}")


if __name__ == "__main__":
    main()
