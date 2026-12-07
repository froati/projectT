"""E3용 로고 가린 test셋을 만든다: test 사진을 하나씩 띄워 마우스로 로고에 박스를 그리면 검게 칠해 저장한다.

사용법:
    python src/mask_logo.py            # 아직 안 한 사진만 (중간에 끄고 다시 켜도 이어서 진행)
    python src/mask_logo.py --redo     # 이미 저장한 사진도 다시

조작:
    마우스 드래그   로고에 박스 그리기 (여러 개 가능)
    Enter / Space   저장하고 다음 사진
    z               마지막 박스 취소
    r               박스 모두 지우기
    b               이전 사진으로
    q / Esc         종료

입력: data/split.csv의 test 사진 (data/raw/{클래스}/ 원본)
결과: data/test_masked/{클래스}/{원본 파일 이름}
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MAX_SIDE = 900  # 화면에 띄울 때 긴 변 크기 (저장은 원본 크기로)
WIN = "mask_logo"


def load_test_items():
    with open(ROOT / "data" / "split.csv", encoding="utf-8") as f:
        return [(r["class"], r["file"]) for r in csv.DictReader(f) if r["split"] == "test"]


def edit(img_rgb, title):
    """박스를 그리게 하고 (동작, 원본 좌표 박스 목록)을 돌려준다."""
    h, w = img_rgb.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    view = cv2.resize(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), (round(w * scale), round(h * scale)))
    boxes, drag = [], {"start": None, "now": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            drag["start"] = drag["now"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drag["start"]:
            drag["now"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and drag["start"]:
            (x0, y0), (x1, y1) = drag["start"], (x, y)
            if abs(x1 - x0) > 2 and abs(y1 - y0) > 2:
                boxes.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
            drag["start"] = drag["now"] = None

    cv2.setMouseCallback(WIN, on_mouse)
    while True:
        canvas = view.copy()
        for x0, y0, x1, y1 in boxes:
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 0, 0), -1)
        if drag["start"]:
            cv2.rectangle(canvas, drag["start"], drag["now"], (0, 0, 255), 2)
        cv2.putText(canvas, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow(WIN, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32):
            action = "save"
        elif key == ord("z") and boxes:
            boxes.pop(); continue
        elif key == ord("r"):
            boxes.clear(); continue
        elif key == ord("b"):
            action = "back"
        elif key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            action = "quit"
        else:
            continue
        # 화면 좌표 → 원본 좌표
        return action, [tuple(round(v / scale) for v in b) for b in boxes]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redo", action="store_true", help="이미 저장한 사진도 다시 띄운다")
    args = ap.parse_args()

    items = load_test_items()
    out_dirs = {c: ROOT / "data" / "test_masked" / c for c, _ in items}
    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    todo = [it for it in items if args.redo or not (out_dirs[it[0]] / it[1]).exists()]
    print(f"test {len(items)}장 중 {len(todo)}장 남음")

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    i = 0
    while 0 <= i < len(todo):
        cls, name = todo[i]
        src = ROOT / "data" / "raw" / cls / name
        img = np.asarray(Image.open(src).convert("RGB"))
        print(f"[{i + 1}/{len(todo)}] {cls}/{name}")
        action, boxes = edit(img, f"{i + 1}/{len(todo)} {cls}  Enter=save z=undo b=back q=quit")
        if action == "quit":
            break
        if action == "back":
            i = max(0, i - 1)
            continue
        if not boxes:
            print("  박스 없이 저장 (로고가 안 보이는 사진)")
        out = img.copy()
        for x0, y0, x1, y1 in boxes:
            out[y0:y1, x0:x1] = 0
        dst = out_dirs[cls] / name
        fmt = Image.open(src).format
        Image.fromarray(out).save(dst, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))
        print(f"  저장: {dst.relative_to(ROOT)} (박스 {len(boxes)}개)")
        i += 1
    cv2.destroyAllWindows()

    done = sum((out_dirs[c] / n).exists() for c, n in items)
    print(f"완료 {done}/{len(items)}장")


if __name__ == "__main__":
    main()
