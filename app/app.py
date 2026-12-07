"""아이폰·갤럭시 분류 데모 웹앱 (Gradio).

사용법:
    python app/app.py                  # 노트북에서만: http://127.0.0.1:7860
    python app/app.py --share          # 폰 접속용 공개 링크(https://….gradio.live) 생성. 인터넷 필요
    python app/app.py --lan            # 같은 와이파이의 폰에서 http://<노트북 IP>:7860 으로 접속

--share나 --lan으로 켜면 노트북 화면 위쪽에 접속 주소 QR 코드가 나온다. 폰 카메라로 찍어 접속한다.
    python app/app.py --ckpt checkpoints/<이름>.pth

폰에서 사진 칸을 누르고 "사진 찍기"(카메라)를 고르면 후면 카메라로 바로 찍어 예측한다.
"""
import argparse
import socket
import sys
import time
import webbrowser
from pathlib import Path

import gradio as gr
import qrcode
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from predict import Predictor  # noqa: E402

DEFAULT_CKPT = ROOT / "checkpoints" / "convnext_tiny_finetune_augon_s42_v2.pth"
KOREAN = {"iphone": "아이폰", "galaxy": "갤럭시"}
LOW_CONFIDENCE = 0.7  # 이보다 낮으면 "확신 낮음"으로 표시
PHONE_URL = {"url": None}  # 폰 접속 주소. 앱을 켠 뒤(공개 링크가 생긴 뒤) 채운다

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
            "사진 칸을 눌러 **카메라로 폰 뒷면**을 찍으세요. 찍으면 바로 결과가 나옵니다.\n"
            "케이스를 끼운 사진은 학습 범위 밖입니다."
        )
        # 노트북 화면에만 보이는 QR 코드: 폰으로 찍어 접속한다 (폰 화면에서는 숨김)
        with gr.Accordion("폰으로 접속 (QR 코드)", open=True, visible=False) as qr_box:
            with gr.Row():
                qr_image = gr.Image(show_label=False, interactive=False, buttons=[], height=220, width=220)
                qr_text = gr.Markdown()
        with gr.Row():
            with gr.Column():
                # 폰에서는 업로드 칸을 누르면 "사진 찍기"(기본 카메라 앱, 후면)가 뜬다. 가장 안정적인 방법.
                # 웹캠 탭은 https(--share)에서만 폰 카메라를 쓸 수 있어서 보조로 둔다.
                image = gr.Image(
                    type="pil",
                    sources=["upload", "webcam"],
                    webcam_options=gr.WebcamOptions(
                        mirror=False,  # 좌우 반전 없이 찍힌 그대로
                        constraints={"video": {"facingMode": "environment"}},  # 폰에서는 후면 카메라
                    ),
                    label="폰 뒷면 사진",
                    height=360,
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

        def show_qr(request: gr.Request):
            url = PHONE_URL["url"]
            host = (request.headers.get("host", "") if request else "").split(":")[0]
            if not url or host not in ("127.0.0.1", "localhost"):  # 폰(공개 링크·LAN 주소)에서는 숨김
                return gr.Accordion(visible=False), None, ""
            return gr.Accordion(visible=True), make_qr(url), f"폰 카메라로 QR을 찍어 접속하세요.\n\n`{url}`"

        demo.load(show_qr, outputs=[qr_box, qr_image, qr_text])
    return demo


def make_qr(url):
    qr = qrcode.QRCode(border=2, box_size=10)
    qr.add_data(url)
    return qr.make_image(fill_color="black", back_color="white").get_image().convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--share", action="store_true", help="공개 https 링크 만들기 (폰 접속용, 인터넷 필요)")
    ap.add_argument("--lan", action="store_true", help="같은 와이파이의 폰에서 접속 허용")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    if not Path(args.ckpt).exists():
        sys.exit(f"가중치가 없습니다: {args.ckpt}\nDrive projectT/checkpoints/에서 받아 checkpoints/에 넣으세요.")

    # 앱을 켤 때 한 번만 불러오고, 빈 이미지로 한 번 예측해 첫 예측이 느려지지 않게 한다.
    t0 = time.perf_counter()
    predictor = Predictor(args.ckpt, args.device)
    predictor(Image.new("RGB", (224, 224)))
    print(f"모델 준비 완료: {Path(args.ckpt).name} ({time.perf_counter() - t0:.1f}s)")

    demo = build_app(predictor)
    _, local_url, share_url = demo.launch(
        share=args.share,
        server_name="0.0.0.0" if args.lan else None,
        server_port=args.port,
        prevent_thread_lock=True,  # 공개 링크 주소를 받은 뒤 QR을 만들려고 여기서 멈추지 않게 한다
    )
    if share_url:
        PHONE_URL["url"] = share_url
    elif args.lan:
        PHONE_URL["url"] = f"http://{lan_ip()}:{args.port}"
    elif args.share:
        print("공개 링크를 만들지 못했습니다 (인터넷·백신 확인). --lan으로 다시 켜 보세요.")
    if PHONE_URL["url"]:
        print(f"폰 접속 주소: {PHONE_URL['url']}")
    webbrowser.open(f"http://127.0.0.1:{args.port}")  # QR이 준비된 뒤에 노트북 브라우저를 연다
    demo.block_thread()


def lan_ip():
    """이 노트북의 와이파이 IP (실제로 패킷을 보내지는 않음)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


if __name__ == "__main__":
    main()
