"""아이폰·갤럭시 분류 데모 웹앱 (Gradio).

사용법:
    python app/app.py                  # 노트북에서만: http://127.0.0.1:7860
    python app/app.py --share          # 폰 접속용 공개 링크(https://….gradio.live) 생성. 인터넷 필요
    python app/app.py --lan            # 같은 와이파이의 폰에서 http://<노트북 IP>:7860 으로 접속
    python app/app.py --ckpt checkpoints/<이름>.pth

탭:
    예측          폰에서 사진 칸을 누르고 "사진 찍기"(카메라)를 고르면 후면 카메라로 찍어 바로 예측한다.
                  예시 밑에 최근 예측한 사진 5장이 나온다 (app/recent/에 임시 저장, 2초마다 새로고침 →
                  폰에서 찍은 사진도 노트북에 뜬다). 사진을 사진 칸으로 끌어다 놓거나 누르면 다시 예측한다
    폰 접속 (QR)  --share나 --lan으로 켰을 때 접속 주소 QR 코드. 폰 카메라로 찍어 접속한다
"""
import argparse
import hashlib
import socket
import sys
import threading
import time
import webbrowser
from datetime import datetime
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

RECENT_DIR = ROOT / "app" / "recent"  # 최근 예측 사진 임시 저장 (Git에 올리지 않음)
RECENT_KEEP = 5
RECENT_MAX_SIDE = 800  # 저장할 때 긴 변 크기 (폰 원본은 너무 커서 줄인다)
_recent_lock = threading.Lock()

# 최근 예측 사진을 사진 칸으로 끌어다 놓기: 브라우저 안의 사진은 파일이 아니라서 Gradio가 받지 못한다.
# 그래서 놓은 사진의 파일 이름을 숨은 입력란(#recent-drop)에 적고, 서버가 그 사진을 사진 칸에 넣는다.
DROP_JS = """
() => {
  const recentImg = (el) => el && el.closest && el.closest('#recent-gallery') && el.closest('img, button, .thumbnail-item');
  const dropZone = (el) => el && el.closest && el.closest('#input-image');
  document.addEventListener('dragstart', (e) => {
    const item = recentImg(e.target);
    if (!item) return;
    const img = item.tagName === 'IMG' ? item : item.querySelector('img');
    if (!img) return;
    const name = decodeURIComponent((img.currentSrc || img.src).split('?')[0]).split(/[\\/=]/).pop();
    e.dataTransfer.setData('text/x-recent', name);
    e.dataTransfer.effectAllowed = 'copy';
  }, true);
  document.addEventListener('dragover', (e) => {
    if (dropZone(e.target) && e.dataTransfer.types.includes('text/x-recent')) e.preventDefault();
  }, true);
  document.addEventListener('drop', (e) => {
    if (!dropZone(e.target)) return;
    const name = e.dataTransfer.getData('text/x-recent');
    if (!name) return;  // 컴퓨터의 파일을 끌어온 경우는 Gradio가 원래대로 처리
    e.preventDefault();
    e.stopPropagation();
    const box = document.querySelector('#recent-drop textarea, #recent-drop input');
    if (!box) return;
    box.value = name + '|' + Date.now();  // 같은 사진을 두 번 놓아도 바뀐 것으로 보이게
    box.dispatchEvent(new Event('input', { bubbles: true }));
    box.dispatchEvent(new Event('change', { bubbles: true }));
  }, true);
}
"""
CSS = "#recent-drop { display: none !important; }"

# 데모용 예시 사진: 실제 사진(E4)과 로고 가린 사진(E3)
EXAMPLES = [
    "data/test_real/iphone/iphone_real_001.jpg",
    "data/test_real/galaxy/galaxy_real_001.jpg",
    "data/test_masked/iphone/thai-nguyen-nCQBvJ7mBd8-unsplash.jpg",
    "data/test_masked/galaxy/images (5).jpg",
]


def save_recent(img: Image.Image, best: str, prob: float):
    """예측한 사진을 저장하고 최신 RECENT_KEEP장만 남긴다. 파일 이름에 시각·결과를 넣는다."""
    img = img.convert("RGB")
    img.thumbnail((RECENT_MAX_SIDE, RECENT_MAX_SIDE))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    with _recent_lock:
        RECENT_DIR.mkdir(parents=True, exist_ok=True)
        img.save(RECENT_DIR / f"{stamp}_{best}_{prob * 100:.1f}.jpg", quality=90)
        for old in sorted(RECENT_DIR.glob("*.jpg"), reverse=True)[RECENT_KEEP:]:
            old.unlink(missing_ok=True)


def _pixels_hash(img: Image.Image) -> str:
    return hashlib.md5(img.convert("RGB").tobytes()).hexdigest()


def is_recent(img: Image.Image) -> bool:
    """최근 예측 사진을 다시 넣은 것이면 True (같은 사진을 또 저장하지 않으려고)."""
    if not RECENT_DIR.exists() or max(img.size) > RECENT_MAX_SIDE:
        return False
    h = _pixels_hash(img)
    with _recent_lock:
        files = list(RECENT_DIR.glob("*.jpg"))
    for f in files:
        try:
            with Image.open(f) as saved:
                if saved.size == img.size and _pixels_hash(saved) == h:
                    return True
        except OSError:
            pass
    return False


def load_recent(name: str):
    """최근 예측 폴더의 사진 하나를 연다. 폴더 밖 경로는 받지 않는다."""
    path = RECENT_DIR / Path(name).name
    if path.suffix != ".jpg" or not path.exists():
        return None
    with Image.open(path) as im:
        return im.copy()


def list_recent():
    """최근 예측 사진 (최신이 먼저)과 설명: '아이폰 98.7% · 14:03:21'."""
    items = []
    with _recent_lock:
        files = sorted(RECENT_DIR.glob("*.jpg"), reverse=True)[:RECENT_KEEP] if RECENT_DIR.exists() else []
    for f in files:
        try:
            date, hms, _, cls, prob = f.stem.split("_")
            caption = f"{KOREAN.get(cls, cls)} {prob}% · {hms[:2]}:{hms[2:4]}:{hms[4:]}"
        except ValueError:
            caption = f.stem
        items.append((str(f), caption))
    return items


def make_qr(url):
    qr = qrcode.QRCode(border=2, box_size=10)
    qr.add_data(url)
    return qr.make_image(fill_color="black", back_color="white").get_image().convert("RGB")


def build_app(predictor: Predictor):
    def predict(img):
        if img is None:
            return None, ""
        t0 = time.perf_counter()
        probs = predictor(img)
        ms = 1000 * (time.perf_counter() - t0)
        best = max(probs, key=probs.get)
        if not is_recent(img):  # 최근 예측 사진을 다시 넣은 경우는 또 저장하지 않는다
            save_recent(img, best, probs[best])
        label = {KOREAN.get(c, c): p for c, p in probs.items()}
        msg = f"### 결과: **{KOREAN.get(best, best)}** ({probs[best]:.1%})"
        if probs[best] < LOW_CONFIDENCE:
            msg += "\n\n확신이 낮습니다. 폰 뒷면(카메라 쪽)이 잘 보이게 다시 찍어 보세요."
        msg += f"\n\n추론 시간 {ms:.0f}ms"
        return label, msg

    def show_qr():
        url = PHONE_URL["url"]
        if not url:
            return None, "`--share` 또는 `--lan`으로 켜면 폰 접속용 QR 코드가 나옵니다."
        return make_qr(url), f"### 폰 카메라로 QR을 찍어 접속하세요\n\n`{url}`"

    def refresh_recent(shown):
        items = list_recent()
        if items == shown:  # 바뀐 게 없으면 다시 그리지 않는다 (끌어다 놓는 중에 사진이 사라지지 않게)
            return gr.skip(), shown
        return items, items

    def pick_recent(evt: gr.SelectData):
        """최근 예측 사진을 누르면 사진 칸에 넣는다 (끌어다 놓기가 안 될 때 대신)."""
        value = evt.value or {}
        path = (value.get("image") or {}).get("path") if isinstance(value, dict) else None
        return load_recent(path) if path else gr.skip()

    def drop_recent(payload):
        """끌어다 놓은 최근 예측 사진(파일 이름|시각)을 사진 칸에 넣는다."""
        name = (payload or "").split("|")[0]
        img = load_recent(name) if name else None
        return img if img is not None else gr.skip()

    with gr.Blocks(title="아이폰 vs 갤럭시 분류") as demo:
        gr.Markdown("# 아이폰 vs 갤럭시 분류")
        with gr.Tabs():
            with gr.Tab("예측"):
                gr.Markdown(
                    "사진 칸을 눌러 **카메라로 폰 뒷면**을 찍으세요. 찍으면 바로 결과가 나옵니다.\n"
                    "케이스를 끼운 사진은 학습 범위 밖입니다."
                )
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
                            elem_id="input-image",
                        )
                    with gr.Column():
                        label = gr.Label(num_top_classes=2, label="클래스별 확률")
                        info = gr.Markdown()
                examples = [str(ROOT / p) for p in EXAMPLES if (ROOT / p).exists()]
                if examples:
                    gr.Examples(examples=examples, inputs=image, label="예시 (실제 사진, 로고 가린 사진)")

                gr.Markdown(
                    f"#### 최근 예측 {RECENT_KEEP}장\n"
                    "최신이 왼쪽입니다. 폰에서 찍은 사진도 여기에 뜹니다. "
                    "사진을 위의 사진 칸으로 **끌어다 놓거나 누르면** 다시 예측합니다."
                )
                gallery = gr.Gallery(value=list_recent, show_label=False, columns=RECENT_KEEP, height=260,
                                     object_fit="contain", allow_preview=False, elem_id="recent-gallery")
                # 끌어다 놓은 사진 이름을 서버로 넘기는 숨은 입력란 (CSS로 숨김, DROP_JS가 채운다)
                drop_box = gr.Textbox(elem_id="recent-drop", container=False)
                shown = gr.State([])

            with gr.Tab("폰 접속 (QR)"):
                with gr.Row():
                    qr_image = gr.Image(show_label=False, interactive=False, buttons=[], height=320, width=320)
                    qr_text = gr.Markdown()

        image.change(predict, inputs=image, outputs=[label, info])  # 사진을 넣으면 바로 예측
        gallery.select(pick_recent, outputs=image)
        drop_box.change(drop_recent, inputs=drop_box, outputs=image)
        gr.Timer(2).tick(refresh_recent, inputs=shown, outputs=[gallery, shown])  # 폰에서 찍은 사진도 반영
        demo.load(show_qr, outputs=[qr_image, qr_text])
    return demo


def lan_ip():
    """이 노트북의 와이파이 IP (실제로 패킷을 보내지는 않음)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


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
    _, _, share_url = demo.launch(
        share=args.share,
        server_name="0.0.0.0" if args.lan else None,
        server_port=args.port,
        allowed_paths=[str(RECENT_DIR)],  # 최근 예측 사진을 화면에 보여 주려면 필요
        js=DROP_JS,
        css=CSS,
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


if __name__ == "__main__":
    main()
