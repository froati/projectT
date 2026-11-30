"""data/raw/{클래스}/ 원본을 중복 검사 후 train/val/test로 무작위 분할한다.

사용법:
    python src/split.py                  # 70/15/15, seed 42
    python src/split.py --seed 1 --val 0.15 --test 0.15

결과:
    data/train|val|test/{클래스}/   분할된 사진 (복사본, Git에 올리지 않음)
    data/split.csv                  어떤 사진이 어디로 갔는지 기록 (Git에 올림)
    data/duplicates.csv             중복으로 빠진 사진 목록
"""
import argparse
import csv
import hashlib
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
SPLITS = ("train", "val", "test")
# 64×64로 줄인 픽셀의 상관계수가 이 값 이상이면 같은 사진(크기만 다른 사본)으로 본다.
# 흰 배경 제품 사진끼리는 다른 폰이어도 0.92~0.98까지 나와서 높게 잡았다.
NEAR_DUP_THRESHOLD = 0.995


def list_images(folder: Path):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def signature(path: Path):
    img = Image.open(path).convert("RGB").resize((64, 64), Image.LANCZOS)
    a = np.asarray(img, dtype=np.float32).ravel()
    return (a - a.mean()) / (a.std() + 1e-6)


def find_duplicates(paths):
    """완전히 같은 파일(md5)과 크기만 다른 사본을 찾는다. 해상도가 큰 쪽을 남긴다."""
    info = []
    for p in paths:
        with Image.open(p) as im:
            area = im.width * im.height
        info.append({"path": p, "md5": hashlib.md5(p.read_bytes()).hexdigest(),
                     "sig": signature(p), "area": area})
    info.sort(key=lambda d: -d["area"])  # 큰 사진부터 남긴다

    kept, dups = [], []
    for d in info:
        twin = None
        for k in kept:
            if d["md5"] == k["md5"]:
                twin = k
                break
            if float(np.dot(d["sig"], k["sig"]) / d["sig"].size) >= NEAR_DUP_THRESHOLD:
                twin = k
                break
        if twin is None:
            kept.append(d)
        else:
            dups.append((d["path"], twin["path"]))
    return [d["path"] for d in kept], dups


def clear_split_dirs(data_dir: Path, classes):
    for split in SPLITS:
        for c in classes:
            folder = data_dir / split / c
            folder.mkdir(parents=True, exist_ok=True)
            for f in folder.iterdir():
                if f.is_file() and f.name != ".gitkeep":
                    f.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"), help="data 폴더 경로")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data)
    raw_dir = data_dir / "raw"
    classes = sorted(p.name for p in raw_dir.iterdir() if p.is_dir())
    if len(classes) < 2:
        raise SystemExit(f"{raw_dir} 아래에 클래스 폴더가 2개 이상 있어야 합니다.")

    rng = random.Random(args.seed)
    clear_split_dirs(data_dir, classes)
    rows, dup_rows = [], []

    print(f"클래스: {classes}  seed={args.seed}")
    for c in classes:
        kept, dups = find_duplicates(list_images(raw_dir / c))
        dup_rows += [(c, a.name, b.name) for a, b in dups]
        kept.sort(key=lambda p: p.name)  # 실행 환경과 상관없이 같은 순서에서 섞는다
        rng.shuffle(kept)

        n = len(kept)
        n_val, n_test = round(n * args.val), round(n * args.test)
        parts = {"val": kept[:n_val], "test": kept[n_val:n_val + n_test], "train": kept[n_val + n_test:]}
        for split, files in parts.items():
            for p in files:
                shutil.copy2(p, data_dir / split / c / p.name)
                rows.append((p.name, c, split))
        print(f"  {c:8s} 원본 {n + len(dups):4d}  중복 제외 {len(dups):3d}  "
              f"train {len(parts['train']):3d}  val {len(parts['val']):3d}  test {len(parts['test']):3d}")

    with open(data_dir / "split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "class", "split"])
        w.writerows(sorted(rows, key=lambda r: (r[2], r[1], r[0])))
    with open(data_dir / "duplicates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "removed", "kept"])
        w.writerows(dup_rows)
    print(f"기록: {data_dir / 'split.csv'}, 중복 {len(dup_rows)}장: {data_dir / 'duplicates.csv'}")


if __name__ == "__main__":
    main()
