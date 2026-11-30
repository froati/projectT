"""사진 한 장 예측. 웹앱(app/)에서 가져다 쓴다.

사용법:
    python src/predict.py --ckpt checkpoints/<이름>.pth 사진.jpg

웹앱에서:
    import sys; sys.path.insert(0, "src")
    from predict import Predictor
    predictor = Predictor("checkpoints/<이름>.pth")
    predictor(pil_image)   # {"galaxy": 0.06, "iphone": 0.94}
"""
import argparse

import torch
from PIL import Image

from models import load_checkpoint
from transforms import get_eval_transform


class Predictor:
    def __init__(self, ckpt_path, device="cpu"):
        self.device = device
        self.model, ckpt = load_checkpoint(ckpt_path, device)
        self.classes = ckpt["classes"]
        self.tf = get_eval_transform()  # 학습 때 검증용과 같은 전처리

    @torch.no_grad()
    def __call__(self, img: Image.Image) -> dict:
        x = self.tf(img.convert("RGB")).unsqueeze(0).to(self.device)
        prob = torch.softmax(self.model(x), dim=1)[0]
        return {c: float(p) for c, p in zip(self.classes, prob)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()
    predictor = Predictor(args.ckpt)
    for path in args.images:
        probs = predictor(Image.open(path))
        best = max(probs, key=probs.get)
        print(f"{path}: {best} ({probs[best]:.1%})  {probs}")
