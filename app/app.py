"""아이폰·갤럭시 분류 데모 웹앱 (Gradio).

사용법:
    python app/app.py                  # http://127.0.0.1:7860
    python app/app.py --share          # 폰으로 접속할 공개 링크도 만든다 (웹캠은 https라서 폰에서도 동작)
    python app/app.py --ckpt checkpoints/<이름>.pth

사진을 올리거나 웹캠으로 찍으면 아이폰/갤럭시 확률을 보여 준다.
"""
import argparse
import sys
import time
from pathlib import Path

import gradio as gr
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from predict import Predictor  # noqa: E402

DEFAULT_CKPT = ROOT / "checkpoints" / "convnext_tiny_finetune_augon_s42_v2.pth"
KOREAN = {"iphone": "아이폰", "galaxy": "갤럭시"}
LOW_CONFIDENCE = 0.7  # 이보다 낮으면 "확신 낮음"으로 표시

# 데모용 예시 사진: 실제 사진(E4)과 로고 가린 사진(E3)
EXAMPLES = [
    "data/test_real/iphone/iphone_real_001.jpg",
    "data/test_real/galaxy/galaxy_real_001.jpg",
    "data/test_masked/iphone/thai-nguyen-nCQBvJ7mBd8-unsplash.jpg",
    "data/test_masked/galaxy/images (5).jpg",
]


def build_app(predictor: Predictor):
    def predict(img):
        if img is None:
            return None, ""
        t0 = time.perf_counter()
        probs = predictor(img)
        ms = 1000 * (time.perf_counter() - t0)
        best = max(probs, key=probs.get)
        label = {KOREAN.get(c, c): p for c, p in probs.items()}
        msg = f"### 결과: **{KOREAN.get(best, best)}** ({probs[best]:.1%})"
        if probs[best] < LOW_CONFIDENCE:
            msg += "\n\n확신이 낮습니다. 폰 뒷면(카메라 쪽)이 잘 보이게 다시 찍어 보세요."
        msg += f"\n\n추론 시간 {ms:.0f}ms"
        return label, msg

    with gr.Blocks(title="아이폰 vs 갤럭시 분류") as demo:
        gr.Markdown(
            "# 아이폰 vs 갤럭시 분류\n"
            "폰 **뒷면** 사진을 올리거나 웹캠으로 찍으세요. 케이스를 끼운 사진은 학습 범위 밖입니다."
        )
        with gr.Row():
            with gr.Column():
                image = gr.Image(
                    type="pil",
                    sources=["upload", "webcam", "clipboard"],
                    webcam_options=gr.WebcamOptions(mirror=False),  # 좌우 반전 없이 찍힌 그대로
                    label="폰 뒷면 사진",
                    height=420,
                )
                button = gr.Button("예측", variant="primary")
            with gr.Column():
                label = gr.Label(num_top_classes=2, label="클래스별 확률")
                info = gr.Markdown()
        examples = [str(ROOT / p) for p in EXAMPLES if (ROOT / p).exists()]
        if examples:
            gr.Examples(examples=examples, inputs=image, label="예시 (실제 사진, 로고 가린 사진)")

        button.click(predict, inputs=image, outputs=[label, info])
        image.change(predict, inputs=image, outputs=[label, info])  # 사진을 넣으면 바로 예측
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--share", action="store_true", help="공개 링크 만들기 (폰 접속용)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    if not Path(args.ckpt).exists():
        sys.exit(f"가중치가 없습니다: {args.ckpt}\nDrive projectT/checkpoints/에서 받아 checkpoints/에 넣으세요.")

    # 앱을 켤 때 한 번만 불러오고, 빈 이미지로 한 번 예측해 첫 예측이 느려지지 않게 한다.
    t0 = time.perf_counter()
    predictor = Predictor(args.ckpt, args.device)
    predictor(Image.new("RGB", (224, 224)))
    print(f"모델 준비 완료: {Path(args.ckpt).name} ({time.perf_counter() - t0:.1f}s)")

    build_app(predictor).launch(share=args.share, server_port=args.port, inbrowser=True)


if __name__ == "__main__":
    main()
