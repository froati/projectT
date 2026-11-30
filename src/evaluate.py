"""학습한 모델을 test셋들로 평가한다. 최종 모델을 val로 고른 뒤에 한 번만 돌린다.

사용법:
    python src/evaluate.py --ckpt checkpoints/convnext_tiny_finetune_augon_s42.pth
    python src/evaluate.py --ckpt <경로> --sets test test_masked test_real

결과 (results/<실행 이름>/):
    eval.json               셋별 정확도, 혼동행렬, 사진 1장 추론 시간
    predictions_<셋>.csv    사진별 정답·예측·확률 (오류 분석용)
    results/summary.csv     모든 평가를 한 줄씩 모은 표 (발표용 결과 표)
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from PIL import Image

from models import load_checkpoint
from transforms import get_eval_transform

ROOT = Path(__file__).resolve().parent.parent
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def list_set(set_dir: Path, classes):
    """(경로, 정답 번호) 목록. 비어 있는 클래스 폴더가 있어도 된다."""
    items = []
    for idx, c in enumerate(classes):
        folder = set_dir / c
        if folder.is_dir():
            items += [(p, idx) for p in sorted(folder.iterdir()) if p.suffix.lower() in IMG_EXTS]
    return items


@torch.no_grad()
def evaluate_set(model, items, classes, device, tf):
    n = len(classes)
    confusion = [[0] * n for _ in range(n)]  # [정답][예측]
    rows, times = [], []
    for path, label in items:
        x = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        prob = torch.softmax(model(x), dim=1)[0]
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        pred = int(prob.argmax())
        confusion[label][pred] += 1
        rows.append([path.name, classes[label], classes[pred], int(pred == label)]
                    + [round(float(p), 4) for p in prob])
    correct = sum(confusion[i][i] for i in range(n))
    # 첫 장은 준비 시간이 섞여 있어서 뺀다.
    ms = 1000 * sum(times[1:]) / max(len(times) - 1, 1)
    return {"n": len(items), "accuracy": correct / len(items), "confusion": confusion,
            "ms_per_image": round(ms, 1)}, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sets", nargs="+", default=["test", "test_masked", "test_real"])
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model, ckpt = load_checkpoint(args.ckpt, args.device)
    classes = ckpt["classes"]
    name = ckpt.get("run_name", Path(args.ckpt).stem)
    out_dir = Path(args.results) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    tf = get_eval_transform()

    report = {"run_name": name, "checkpoint": str(args.ckpt), "classes": classes,
              "val_acc": ckpt.get("val_acc"), "device": args.device, "sets": {}}
    print(f"[{name}] classes={classes} device={args.device}")
    for s in args.sets:
        items = list_set(Path(args.data) / s, classes)
        if not items:
            print(f"  {s:12s} 사진 없음, 건너뜀")
            continue
        res, rows = evaluate_set(model, items, classes, args.device, tf)
        report["sets"][s] = res
        with open(out_dir / f"predictions_{s}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "true", "pred", "correct"] + [f"p_{c}" for c in classes])
            w.writerows(rows)
        print(f"  {s:12s} n={res['n']:3d}  acc {res['accuracy']:.3f}  "
              f"confusion(정답×예측)={res['confusion']}  {res['ms_per_image']}ms/장")

    (out_dir / "eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = Path(args.results) / "summary.csv"
    new = not summary.exists()
    with open(summary, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run_name", "val", "test", "test_masked", "test_real", "ms_per_image", "device"])
        acc = {s: (round(r["accuracy"], 3) if r else "") for s, r in
               ((s, report["sets"].get(s)) for s in ("test", "test_masked", "test_real"))}
        ms = next((r["ms_per_image"] for r in report["sets"].values()), "")
        val = round(report["val_acc"], 3) if report["val_acc"] is not None else ""
        w.writerow([name, val, acc["test"], acc["test_masked"], acc["test_real"], ms, args.device])
    print(f"결과: {out_dir / 'eval.json'}, 요약 표: {summary}")


if __name__ == "__main__":
    main()
