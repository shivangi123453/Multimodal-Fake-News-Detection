"""Train a model.  Example:

python train.py --train data/train.csv --val data/val.csv --image_root data/images \
                --mode fusion --epochs 10 --out checkpoints/fusion.pt

Run again with --mode text_only / image_only to get the baselines.
"""
import argparse
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from app.dataset import FakeNewsDataset
from app.model import MultimodalFakeNewsModel


def run_epoch(model, loader, device, opt=None):
    train = opt is not None
    model.train(train)
    losses, preds, gold = [], [], []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        with torch.set_grad_enabled(train):
            logits, _ = model(b["input_ids"], b["attention_mask"], b["pixel_values"])
            loss = torch.nn.functional.cross_entropy(logits, b["label"])
        if train:
            opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
        preds += logits.argmax(-1).tolist()
        gold += b["label"].tolist()
    acc = sum(p == g for p, g in zip(preds, gold)) / max(1, len(gold))
    return sum(losses) / max(1, len(losses)), acc, f1_score(gold, preds, average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--image_root", default=".")
    ap.add_argument("--mode", default="fusion", choices=["fusion", "text_only", "image_only"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="checkpoints/fusion.pt")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultimodalFakeNewsModel(mode=a.mode).to(device)
    tr = DataLoader(FakeNewsDataset(a.train, a.image_root), batch_size=a.batch_size, shuffle=True)
    va = DataLoader(FakeNewsDataset(a.val, a.image_root), batch_size=a.batch_size)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-2)

    best = -1
    for ep in range(1, a.epochs + 1):
        tl, ta, tf = run_epoch(model, tr, device, opt)
        vl, vacc, vf = run_epoch(model, va, device)
        print(f"ep{ep} train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {vacc:.3f} macroF1 {vf:.3f}")
        if vf > best:
            best = vf
            torch.save({"state": model.state_dict(), "mode": a.mode}, a.out)
            print("  saved", a.out)


if __name__ == "__main__":
    main()
