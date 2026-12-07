"""모델 학습. val 정확도가 가장 높은 epoch의 가중치를 저장한다.

사용법 (프로젝트 폴더에서):
    python src/train.py --model resnet18 --mode transfer
    python src/train.py --model resnet18 --mode finetune
    python src/train.py --model convnext_tiny --mode finetune
    python src/train.py --model convnext_tiny --mode finetune --aug off   # 증강 끄고 비교

결과 (results/<실행 이름>/):
    metrics.json    설정, 최고 val 정확도, epoch별 기록
    curves.png      학습 곡선(손실, 정확도)
가중치: <--ckpt-dir>/<실행 이름>.pth  (기본 checkpoints/, Git에 올리지 않음)
실행 이름: 모델_방식_aug{on|off}_s{seed}, epoch이 10이 아니면 끝에 _e{epoch}
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

from models import MODEL_NAMES, build_model, save_checkpoint
from transforms import get_eval_transform, get_train_transform

ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    if training:
        # 전이학습: 고정한 층의 BatchNorm은 학습 중에도 평가 모드로 둔다.
        # train 모드로 두면 가중치는 고정이어도 batch 통계로 정규화하고 ImageNet 통계(running mean/var)를
        # 덮어써서, 마지막 층이 epoch마다 바뀌는 특징을 쫓게 된다 (12/7 발견, 그 전 전이학습 결과에 영향).
        # 파인튜닝은 BatchNorm도 학습하므로 해당 없음.
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
                m.eval()
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            count += x.size(0)
    return total_loss / count, correct / count


def plot_curves(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_title("loss")
    ax[1].plot(ep, [h["train_acc"] for h in history], label="train")
    ax[1].plot(ep, [h["val_acc"] for h in history], label="val")
    ax[1].set_title("accuracy")
    for a in ax:
        a.set_xlabel("epoch")
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODEL_NAMES, default="resnet18")
    ap.add_argument("--mode", choices=("transfer", "finetune"), default="finetune")
    ap.add_argument("--aug", choices=("on", "off"), default="on")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--optimizer", choices=("sgd", "adamw"), default=None,
                    help="기본: resnet18은 sgd, convnext_tiny는 adamw")
    ap.add_argument("--lr", type=float, default=None,
                    help="기본: sgd 0.001, adamw 0.0001")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints"), help="Colab에서는 Google Drive 경로 추천")
    ap.add_argument("--name", default=None, help="실행 이름 (기본: 모델_방식_aug_seed)")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    optimizer_name = args.optimizer or ("sgd" if args.model == "resnet18" else "adamw")
    lr = args.lr or (1e-3 if optimizer_name == "sgd" else 1e-4)
    # epoch을 기본값(10)에서 바꾸면 이름에 붙여서 기존 실행을 덮어쓰지 않게 한다.
    epoch_tag = "" if args.epochs == 10 else f"_e{args.epochs}"
    name = args.name or f"{args.model}_{args.mode}_aug{args.aug}_s{args.seed}{epoch_tag}"

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = Path(args.data)
    train_ds = datasets.ImageFolder(data_dir / "train", transform=get_train_transform(args.aug == "on"))
    val_ds = datasets.ImageFolder(data_dir / "val", transform=get_eval_transform())
    if train_ds.classes != val_ds.classes:
        raise SystemExit(f"train과 val의 클래스가 다릅니다: {train_ds.classes} / {val_ds.classes}")
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, generator=g)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    model = build_model(args.model, num_classes=len(train_ds.classes), mode=args.mode).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
    else:
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    criterion = nn.CrossEntropyLoss()

    out_dir = Path(args.results) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{name}.pth"

    print(f"[{name}] device={device} classes={train_ds.classes} "
          f"train={len(train_ds)} val={len(val_ds)} optimizer={optimizer_name} lr={lr}")
    history, best = [], {"val_acc": -1.0, "val_loss": float("inf"), "epoch": 0}
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        tl, ta = run_epoch(model, train_loader, criterion, device, optimizer)
        vl, va = run_epoch(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va})
        mark = ""
        # val 정확도가 가장 높은 epoch을 저장한다. 정확도가 같으면 val 손실이 더 낮은 쪽을 고른다.
        # (val이 31장이라 여러 epoch이 100%로 같아지는 경우가 많다. 손실이 낮을수록 더 확신 있게 맞힌 것이다.)
        if va > best["val_acc"] or (va == best["val_acc"] and vl < best["val_loss"]):
            best = {"val_acc": va, "val_loss": vl, "epoch": epoch}
            save_checkpoint(ckpt_path, model, args.model, args.mode, train_ds.classes,
                            extra={"epoch": epoch, "val_acc": va, "val_loss": vl, "run_name": name})
            mark = "  * 저장"
        print(f"  epoch {epoch:2d}  train loss {tl:.3f} acc {ta:.3f}  |  val loss {vl:.3f} acc {va:.3f}{mark}")

    elapsed = time.time() - start
    metrics = {
        "run_name": name, "model": args.model, "mode": args.mode, "aug": args.aug,
        "optimizer": optimizer_name, "lr": lr, "epochs": args.epochs, "batch": args.batch,
        "seed": args.seed, "classes": train_ds.classes,
        "n_train": len(train_ds), "n_val": len(val_ds),
        "best_val_acc": best["val_acc"], "best_val_loss": best["val_loss"], "best_epoch": best["epoch"],
        "train_seconds": round(elapsed, 1), "checkpoint": str(ckpt_path), "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_curves(history, out_dir / "curves.png")
    print(f"[{name}] 최고 val acc {best['val_acc']:.3f}, loss {best['val_loss']:.3f} (epoch {best['epoch']}), "
          f"{elapsed:.0f}초, 가중치 {ckpt_path}")


if __name__ == "__main__":
    main()
