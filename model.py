import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import cv2
import matplotlib.pyplot as plt


# ── Transforms ────────────────────────────────────────────────────────────────

TRAIN_TFMS = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

EVAL_TFMS = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])


# ── Dataset ───────────────────────────────────────────────────────────────────

def pretrain(cards_dir, card_classes, device, seed=42,
             epochs=30, batch_size=16, lr=1e-3,
             save_path="card_net_pretrained.pt"):
    """
    Train CardNet on individual card crops (single-label per image).
    Label comes from the filename: 'r_5_original.png' → class 'r_5'.
    Saves the full model state — load it before calling train_and_save().
    """
    from pathlib import Path
    from PIL import Image

    class_to_idx = {c: i for i, c in enumerate(card_classes)}
    cards_path   = Path(cards_dir) / "cards"

    # build sample list from filenames
    samples = []
    for p in sorted(cards_path.glob("*.png")):
        # strip _original / _0 … _9 suffix to get card name
        stem      = p.stem                        # e.g. "r_5_original" or "r_5_3"
        card_name = "_".join(stem.split("_")[:-1]) # e.g. "r_5"
        if card_name in class_to_idx:
            samples.append((p, class_to_idx[card_name]))
        else:
            print(f"[warn] unknown card name '{card_name}' from {p.name}")

    if not samples:
        print("[warn] no card crops found — run crop_cards() first."); return

    random.Random(seed).shuffle(samples)
    split    = int(0.8 * len(samples))
    train_s, val_s = samples[:split], samples[split:]
    print(f"Pretrain — Train: {len(train_s)}  Val: {len(val_s)}")

    class CardCropDataset(Dataset):
        def __init__(self, s, tfms): self.s, self.tfms = s, tfms
        def __len__(self): return len(self.s)
        def __getitem__(self, i):
            p, label = self.s[i]
            return self.tfms(Image.open(p).convert("RGB")), label

    train_dl = DataLoader(CardCropDataset(train_s, TRAIN_TFMS), batch_size=batch_size,
                          shuffle=True,  num_workers=0)
    val_dl   = DataLoader(CardCropDataset(val_s,   EVAL_TFMS),  batch_size=batch_size,
                          shuffle=False, num_workers=0)

    model = CardNet(len(card_classes)).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce    = nn.CrossEntropyLoss()
    best_acc = 0.0

    for ep in range(1, epochs + 1):
        model.train(); tr_loss = n = 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            # only use center_head for single-label pretraining
            lc, _ = model(x)
            loss  = ce(lc, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item() * x.size(0); n += x.size(0)
        sched.step()

        model.eval(); correct = total = 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                lc, _ = model(x)
                correct += (lc.argmax(1) == y).sum().item()
                total   += x.size(0)
        acc = correct / max(1, total)
        print(f"ep {ep:02d} | loss {tr_loss/n:.3f} | val_acc {acc:.3f}")

        if acc > best_acc:
            best_acc = acc
            torch.save({"model": model.state_dict(), "classes": card_classes}, save_path)

    print(f"Best pretrain acc: {best_acc:.3f} → {save_path}")
    return model

def parse_cards(cell):
    import pandas as pd
    if pd.isna(cell): return []
    s = str(cell).strip()
    return [] if s in ("", "EMPTY") else [t.strip() for t in s.split(";") if t.strip()]


def build_samples(df, crops_dir, class_to_idx, num_classes, center_col, player_cols):
    """Build flat list of (path, kind, label) across all 5 zones."""
    def multi_hot(tokens):
        v = torch.zeros(num_classes, dtype=torch.float32)
        for t in tokens:
            if t in class_to_idx: v[class_to_idx[t]] = 1.0
        return v

    samples = []
    for _, row in df.iterrows():
        iid = str(row["image_id"])

        # center — single label
        p = crops_dir / "center" / f"{iid}.png"
        tok = str(row[center_col]).strip()
        if p.exists() and tok in class_to_idx:
            samples.append((p, "center", class_to_idx[tok]))

        # players — multi label (skip empty hands)
        for i, col in enumerate(player_cols, 1):
            p = crops_dir / f"player{i}" / f"{iid}.png"
            cards = parse_cards(row[col])
            if p.exists() and cards:
                samples.append((p, "player", multi_hot(cards)))

    return samples


class ZoneDataset(Dataset):
    def __init__(self, samples, num_classes, tfms):
        self.samples     = samples
        self.num_classes = num_classes
        self.tfms        = tfms

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        path, kind, label = self.samples[i]
        img = self.tfms(Image.open(path).convert("RGB"))
        if kind == "center":
            return img, 0, torch.tensor(label, dtype=torch.long), torch.zeros(self.num_classes)
        return img, 1, torch.tensor(-1, dtype=torch.long), label


# ── Model — fill in your architecture here ────────────────────────────────────

class CardNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.center_head = nn.Linear(256, num_classes)
        self.player_head = nn.Linear(256, num_classes)

    def forward(self, x):
        v = self.features(x).flatten(1)
        return self.center_head(v), self.player_head(v)


# ── Training ──────────────────────────────────────────────────────────────────

def train(samples, num_classes, device, seed=42,
          epochs=50, batch_size=32, lr=1e-3,
          center_thr=0.7, player_thr=0.5,
          save_path="card_net.pt"):

    if not samples:
        print("[warn] no samples — run crop_data first."); return

    idx = list(range(len(samples)))
    random.Random(seed).shuffle(idx)
    split = int(0.6 * len(idx))
    train_s = [samples[i] for i in idx[:split]]
    val_s   = [samples[i] for i in idx[split:]]
    print(f"Train: {len(train_s)}  Val: {len(val_s)}")

    train_dl = DataLoader(ZoneDataset(train_s, num_classes, TRAIN_TFMS),
                          batch_size=batch_size, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(ZoneDataset(val_s,   num_classes, EVAL_TFMS),
                          batch_size=batch_size, shuffle=False, num_workers=0)

    model = CardNet(num_classes).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce    = nn.CrossEntropyLoss()
    bce   = nn.BCEWithLogitsLoss()
    best  = 0.0

    for ep in range(1, epochs + 1):
        # train
        model.train(); tr_loss = n = 0
        for x, kind, yc, yp in train_dl:
            x, kind, yc, yp = x.to(device), kind.to(device), yc.to(device), yp.to(device)
            lc, lp = model(x)
            loss = torch.zeros(1, device=device)
            if (mc := kind==0).any(): loss += ce(lc[mc], yc[mc])
            if (mp := kind==1).any(): loss += bce(lp[mp], yp[mp])
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item() * x.size(0); n += x.size(0)
        sched.step()

        # val
        model.eval(); c_ok = c_n = p_tp = p_fp = p_fn = 0
        with torch.no_grad():
            for x, kind, yc, yp in val_dl:
                x, kind, yc, yp = x.to(device), kind.to(device), yc.to(device), yp.to(device)
                lc, lp = model(x)
                if (mc := kind==0).any():
                    pred = F.softmax(lc[mc], 1).argmax(1)
                    c_ok += (pred == yc[mc]).sum().item(); c_n += mc.sum().item()
                if (mp := kind==1).any():
                    pp = (torch.sigmoid(lp[mp]) >= player_thr).float(); yt = yp[mp]
                    p_tp += ((pp==1)&(yt==1)).sum().item()
                    p_fp += ((pp==1)&(yt==0)).sum().item()
                    p_fn += ((pp==0)&(yt==1)).sum().item()

        c_acc = c_ok / max(1, c_n)
        prec  = p_tp / max(1, p_tp + p_fp)
        rec   = p_tp / max(1, p_tp + p_fn)
        f1    = 2*prec*rec / max(1e-9, prec + rec)
        score = 0.5*c_acc + 0.5*f1
        print(f"ep {ep:02d} | loss {tr_loss/n:.3f} | center_acc {c_acc:.3f} | player_F1 {f1:.3f}")

        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "classes": list(class_to_idx := {v:k for k,v in enumerate([])}),
                        "center_thr": center_thr, "player_thr": player_thr}, save_path)

    print(f"Best score {best:.3f} → {save_path}")
    return model


def train_and_save(samples, num_classes, card_classes, device, seed=42,
                   epochs=50, batch_size=32, lr=1e-3,
                   center_thr=0.7, player_thr=0.5,
                   save_path="card_net.pt",pretrained_path=None):
    """train() but also saves card_classes into the checkpoint."""
    if not samples:
        print("[warn] no samples — run crop_data first."); return
    
    model = CardNet(num_classes).to(device)
    if pretrained_path:                          # ← add this block
        ckpt = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded pretrained weights from {pretrained_path}")

    idx = list(range(len(samples)))
    random.Random(seed).shuffle(idx)
    split = int(0.6 * len(idx))
    train_s = [samples[i] for i in idx[:split]]
    val_s   = [samples[i] for i in idx[split:]]
    print(f"Train: {len(train_s)}  Val: {len(val_s)}")

    train_dl = DataLoader(ZoneDataset(train_s, num_classes, TRAIN_TFMS),
                          batch_size=batch_size, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(ZoneDataset(val_s,   num_classes, EVAL_TFMS),
                          batch_size=batch_size, shuffle=False, num_workers=0)

    model = CardNet(num_classes).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce    = nn.CrossEntropyLoss()
    bce   = nn.BCEWithLogitsLoss()
    best  = 0.0

    for ep in range(1, epochs + 1):
        model.train(); tr_loss = n = 0
        for x, kind, yc, yp in train_dl:
            x, kind, yc, yp = x.to(device), kind.to(device), yc.to(device), yp.to(device)
            lc, lp = model(x)
            loss = torch.zeros(1, device=device)
            if (mc := kind==0).any(): loss += ce(lc[mc], yc[mc])
            if (mp := kind==1).any(): loss += bce(lp[mp], yp[mp])
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item() * x.size(0); n += x.size(0)
        sched.step()

        model.eval(); c_ok = c_n = p_tp = p_fp = p_fn = 0
        with torch.no_grad():
            for x, kind, yc, yp in val_dl:
                x, kind, yc, yp = x.to(device), kind.to(device), yc.to(device), yp.to(device)
                lc, lp = model(x)
                if (mc := kind==0).any():
                    pred = F.softmax(lc[mc], 1).argmax(1)
                    c_ok += (pred == yc[mc]).sum().item(); c_n += mc.sum().item()
                if (mp := kind==1).any():
                    pp = (torch.sigmoid(lp[mp]) >= player_thr).float(); yt = yp[mp]
                    p_tp += ((pp==1)&(yt==1)).sum().item()
                    p_fp += ((pp==1)&(yt==0)).sum().item()
                    p_fn += ((pp==0)&(yt==1)).sum().item()

        c_acc = c_ok / max(1, c_n)
        prec  = p_tp / max(1, p_tp + p_fp)
        rec   = p_tp / max(1, p_tp + p_fn)
        f1    = 2*prec*rec / max(1e-9, prec + rec)
        score = 0.5*c_acc + 0.5*f1
        print(f"ep {ep:02d} | loss {tr_loss/n:.3f} | center_acc {c_acc:.3f} | player_F1 {f1:.3f}")

        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "classes": card_classes,
                        "center_thr": center_thr, "player_thr": player_thr}, save_path)

    print(f"Best score {best:.3f} → {save_path}")
    return model


# ── Predict ───────────────────────────────────────────────────────────────────

def predict(image_id, crops_dir, zones, device, checkpoint="card_net.pt"):
    ckpt      = torch.load(checkpoint, map_location=device)
    classes   = ckpt["classes"]
    center_thr = ckpt["center_thr"]
    player_thr = ckpt["player_thr"]
    model     = CardNet(len(classes)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    fig.suptitle(f"Image: {image_id}", fontsize=12)

    for ax, zone in zip(axes, zones):
        crop_path = crops_dir / zone / f"{image_id}.png"
        if not crop_path.exists():
            ax.set_title(f"{zone}\n[no crop]"); ax.axis("off"); continue

        ax.imshow(cv2.cvtColor(cv2.imread(str(crop_path)), cv2.COLOR_BGR2RGB))
        ax.axis("off")

        img = EVAL_TFMS(Image.open(crop_path).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            lc, lp = model(img)

        if zone == "center":
            probs = F.softmax(lc[0], dim=0)
            conf, idx = probs.max(0)
            flag  = "✓" if conf.item() >= center_thr else "?"
            label = f"{flag} {classes[idx]}\n({conf.item():.2f})"
        else:
            probs = torch.sigmoid(lp[0])
            hits  = [f"{classes[i]} ({probs[i]:.2f})"
                     for i in range(len(classes)) if probs[i] >= player_thr]
            label = "\n".join(hits) if hits else "EMPTY"

        ax.set_title(f"{zone}\n{label}", fontsize=9)

    plt.tight_layout(); plt.show()
