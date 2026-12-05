"""data/raw/{클래스}/ 원본 사진을 학습하기 좋게 정리한다. 사진을 새로 넣을 때마다 split.py 전에 한 번 실행한다.

하는 일:
    1. EXIF 회전 정보를 픽셀에 반영한다 (PIL은 회전 정보를 무시하고 불러와서 사진이 누워 보일 수 있다).
    2. 투명 배경(RGBA, 팔레트 PNG)을 흰 배경으로 합친다. 그냥 RGB로 바꾸면 투명한 곳이 검게 변한다.
    3. 긴 변이 MAX_SIDE보다 크면 줄인다. 학습 입력은 224×224라 더 큰 해상도는 필요 없고,
       Unsplash 원본(최대 8000px, 장당 수 MB)을 그대로 두면 저장소가 커지고 학습 때 불러오기도 느리다.
    4. 투명도가 있던 사진은 .jpg로 바꿔 저장한다. 나머지는 원래 형식을 유지한다.

이미 정리된 사진은 건드리지 않으므로 여러 번 실행해도 된다.
바꾸기 전 원본은 data/raw_backup/{클래스}/에 복사해 둔다 (Git 제외).

사용법:
    python src/prepare_raw.py            # 정리
    python src/prepare_raw.py --dry-run  # 무엇을 바꿀지만 출력
"""
import argparse
import os
import shutil
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
MAX_SIDE = 1024
JPEG_QUALITY = 95


def has_alpha(img: Image.Image) -> bool:
    return img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)


def plan(path: Path):
    """이 사진에 필요한 작업 목록. 빈 리스트면 그대로 둔다."""
    with Image.open(path) as im:
        todo = []
        if im.getexif().get(0x0112, 1) != 1:
            todo.append("EXIF 회전")
        if has_alpha(im):
            todo.append("투명→흰 배경")
        elif im.mode != "RGB":
            todo.append(f"{im.mode}→RGB")
        if max(im.size) > MAX_SIDE:
            todo.append(f"축소 {im.width}x{im.height}")
    return todo


def process(path: Path, backup_dir: Path) -> Path:
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / path.name
    if not backup.exists():
        shutil.copy2(path, backup)

    with Image.open(path) as im:
        im.load()
    alpha = has_alpha(im)
    im = ImageOps.exif_transpose(im)
    if alpha:
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        im = bg
    else:
        im = im.convert("RGB")
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)

    ext = path.suffix.lower()
    out = path.with_suffix(".jpg") if alpha else path
    if out != path and out.exists():
        out = path.with_name(path.stem + "_rgb.jpg")
    # 임시 파일에 먼저 저장하고 바꿔치기한다. 저장 중에 실패해도 원본이 깨지지 않는다.
    tmp = out.with_name(f".tmp_{out.stem}{out.suffix}")
    if out.suffix.lower() in (".jpg", ".jpeg"):
        im.save(tmp, "JPEG", quality=JPEG_QUALITY)
    elif ext == ".webp":
        im.save(tmp, "WEBP", quality=JPEG_QUALITY)
    else:
        im.save(tmp)  # 확장자에 맞는 형식(png 등). EXIF는 버려져 회전이 다시 적용되지 않는다.
    try:
        os.replace(tmp, out)
    except PermissionError:
        tmp.unlink()
        raise
    if out != path:
        path.unlink()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"), help="data 폴더 경로")
    ap.add_argument("--dry-run", action="store_true", help="바꾸지 않고 목록만 출력")
    args = ap.parse_args()

    data_dir = Path(args.data)
    raw_dir = data_dir / "raw"
    total = 0
    for class_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        changed = 0
        for path in sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
            todo = plan(path)
            if not todo:
                continue
            changed += 1
            if args.dry_run:
                print(f"  [예정] {class_dir.name}/{path.name}: {', '.join(todo)}")
                continue
            try:
                out = process(path, data_dir / "raw_backup" / class_dir.name)
            except OSError as e:
                print(f"  [건너뜀] {class_dir.name}/{path.name}: 다른 프로그램이 파일을 쓰고 있습니다. 닫고 다시 실행하세요. ({e})")
                changed -= 1
                continue
            rename = f" → {out.name}" if out != path else ""
            print(f"  {class_dir.name}/{path.name}{rename}: {', '.join(todo)}")
        print(f"{class_dir.name}: {changed}장 {'정리 예정' if args.dry_run else '정리함'}")
        total += changed
    if total and not args.dry_run:
        print(f"원본은 {data_dir / 'raw_backup'}에 있습니다. 결과를 확인한 뒤 지워도 됩니다.")


if __name__ == "__main__":
    main()
