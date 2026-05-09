import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms


# ── Config ────────────────────────────────────────────────────────────────────

INPUT_H, INPUT_W = 128, 256

TFMS = transforms.Compose([
    transforms.Resize((INPUT_H, INPUT_W)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])


# ── Model (~400K params) ──────────────────────────────────────────────────────

class CardNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3,   32,  3, padding=1, bias=False), nn.BatchNorm2d(32),  nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32,  64,  3, padding=1, bias=False), nn.BatchNorm2d(64),  nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64,  128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(self.backbone(x)).flatten(1)
        return self.head(x)


def count_parameters(model):
    n = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n:,}  ({n/1e6:.2f}M)")
    return n


# ── Dataset ───────────────────────────────────────────────────────────────────

def _parse(cell):
    if pd.isna(cell): return []
    s = str(cell).strip()
    return [] if s in ("", "EMPTY") else [t.strip() for t in s.split(";") if t.strip()]


def build_real_samples(df, crops_dir, class_to_idx, num_classes, center_col, player_cols):
    """(img_path, kind_tag, multi_hot, weight) from real game frames."""
    raw       = []
    card_freq = Counter()

    for _, row in df.iterrows():
        iid = str(row["image_id"])
        noisy = iid.startswith("L10009")

        p   = Path(crops_dir) / "center" / f"{iid}.png"
        tok = str(row[center_col]).strip()
        if p.exists() and tok in class_to_idx:
            raw.append((p, iid, [tok]))
            card_freq[tok] += 1

        for i, col in enumerate(player_cols, 1):
            p     = Path(crops_dir) / f"player{i}" / f"{iid}.png"
            if not p.exists(): continue
            cards = _parse(row[col])
            raw.append((p, iid, cards))
            for c in cards: card_freq[c] += 1

    def kind_tag(iid, n):
        noisy = iid.startswith("L10009")
        if n == 0: return "EMPTY"
        if n == 1: return "SINGLE_NOISE" if noisy else "SINGLE"
        if n == 2: return "DOUBLE_NOISE" if noisy else "DOUBLE"
        if n == 3: return "TRIPLE_NOISE" if noisy else "TRIPLE"
        return "QUAD"

    samples = []
    for path, iid, cards in raw:
        mh = torch.zeros(num_classes, dtype=torch.float32)
        for c in cards:
            if c in class_to_idx: mh[class_to_idx[c]] = 1.0
        w = 1.0 / min((card_freq[c] for c in cards if c in class_to_idx), default=1) \
            if cards else 1.0
        samples.append((path, kind_tag(iid, len(cards)), mh, w))

    return samples


class ZoneDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        path, _, label, _ = self.samples[i]
        img = TFMS(Image.open(path).convert("RGB"))
        k   = 0 if label.sum().item() <= 1 else 1   # 0=center-like, 1=player-like
        return img, k, label


# ── Threshold search ──────────────────────────────────────────────────────────

def find_best_threshold(model, val_dl, device, candidates=None):
    """Sweep thresholds on val set, return the one maximising player-zone F1."""
    if candidates is None:
        candidates = [round(t, 2) for t in torch.arange(0.1, 0.9, 0.02).tolist()]

    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for x, kind, labels in val_dl:
            probs = torch.sigmoid(model(x.to(device))).cpu()
            mp    = kind == 1
            if mp.any():
                all_probs.append(probs[mp])
                all_labels.append(labels[mp])

    if not all_probs:
        return 0.4

    P = torch.cat(all_probs); L = torch.cat(all_labels)
    best_thr, best_f1 = 0.4, 0.0
    for thr in candidates:
        pp   = (P >= thr).float()
        tp   = ((pp==1)&(L==1)).sum().item()
        fp   = ((pp==1)&(L==0)).sum().item()
        fn   = ((pp==0)&(L==1)).sum().item()
        prec = tp / max(1, tp+fp)
        rec  = tp / max(1, tp+fn)
        f1   = 2*prec*rec / max(1e-9, prec+rec)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr

    print(f"Best player threshold: {best_thr:.2f}  (val F1={best_f1:.3f})")
    return best_thr


# ── Training ──────────────────────────────────────────────────────────────────

def train(samples, card_classes, device,
          kinds=None, seed=42, epochs=30, batch_size=16, lr=1e-3,
          patience=15, pretrained_path=None, save_path="card_net.pt"):

    num_classes = len(card_classes)
    subset      = [s for s in samples if kinds is None or s[1] in kinds]
    if not subset:
        print(f"[warn] no samples for kinds={kinds}"); return {}, None

    random.Random(seed).shuffle(subset)
    split    = int(0.6 * len(subset))
    train_s  = subset[:split]
    val_s    = subset[split:]

    w        = torch.tensor([s[3] for s in train_s], dtype=torch.float)
    sampler  = WeightedRandomSampler(w, len(w), replacement=True)
    train_dl = DataLoader(ZoneDataset(train_s), batch_size=batch_size,
                          sampler=sampler, num_workers=0)
    val_dl   = DataLoader(ZoneDataset(val_s),   batch_size=batch_size,
                          shuffle=False,         num_workers=0)

    print(f"  kinds={dict(Counter(s[1] for s in subset))}  "
          f"train={len(train_s)} val={len(val_s)}")

    model = CardNet(num_classes).to(device)
    if pretrained_path and Path(pretrained_path).exists():
        model.load_state_dict(torch.load(pretrained_path, map_location=device)["model"])
        print(f"  Loaded {pretrained_path}")

    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "center_acc": [], "player_f1": []}
    best    = float("inf")
    pat     = 0

    for ep in range(1, epochs + 1):
        # train
        model.train(); tr = n = 0
        for x, _, labels in train_dl:
            x, labels = x.to(device), labels.to(device)
            logits = model(x)
            p      = torch.sigmoid(logits)
            bce_   = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
            pt     = labels * p + (1-labels) * (1-p)
            loss   = ((1-pt).pow(2) * bce_).sum() / labels.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
            tr += loss.item() * x.size(0); n += x.size(0)
        sched.step()

        # val
        model.eval(); vl = vn = 0
        c_ok = c_n = p_tp = p_fp = p_fn = 0
        with torch.no_grad():
            for x, kind, labels in val_dl:
                x, kind, labels = x.to(device), kind.to(device), labels.to(device)
                logits = model(x)
                probs  = torch.sigmoid(logits)
                p_     = probs; bce_ = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
                pt_    = labels*p_ + (1-labels)*(1-p_)
                vl    += ((1-pt_).pow(2)*bce_).sum().item() / labels.sum().clamp(min=1).item()
                vn    += 1
                mc = kind == 0
                if mc.any():
                    c_ok += (probs[mc].argmax(1) == labels[mc].argmax(1)).sum().item()
                    c_n  += mc.sum().item()
                mp = kind == 1
                if mp.any():
                    pp    = (probs[mp] >= 0.4).float(); yt = labels[mp]
                    p_tp += ((pp==1)&(yt==1)).sum().item()
                    p_fp += ((pp==1)&(yt==0)).sum().item()
                    p_fn += ((pp==0)&(yt==1)).sum().item()

        val_loss = vl / max(1, vn)
        c_acc    = c_ok / max(1, c_n)
        prec     = p_tp / max(1, p_tp+p_fp)
        rec      = p_tp / max(1, p_tp+p_fn)
        f1       = 2*prec*rec / max(1e-9, prec+rec)

        history["train_loss"].append(tr/max(1,n))
        history["val_loss"].append(val_loss)
        history["center_acc"].append(c_acc)
        history["player_f1"].append(f1)

        print(f"  ep {ep:03d} | loss {val_loss:.3f} | "
              f"center_acc {c_acc:.3f} | player_F1 {f1:.3f} | pat {pat}/{patience}")

        if val_loss < best:
            best = val_loss; pat = 0
            # find best threshold before saving
            best_thr = find_best_threshold(model, val_dl, device)
            torch.save({"model": model.state_dict(), "classes": card_classes,
                        "player_thr": best_thr}, save_path)
        else:
            pat += 1
            if pat >= patience:
                print(f"  Early stopping at epoch {ep}."); break

    print(f"  Best val loss {best:.4f} → {save_path}")
    return history, model


def multitrain(real_samples, card_classes, device,
               stages, epochs_list,
               synthetic_samples=None,
               seed=42, batch_size=16, lr=1e-3,
               patience=15, save_path="card_net.pt",
               log_path="training_log.json"):
    """
    Curriculum training. Each stage: (kinds, use_synthetic, use_real).
    Saves JSON log after every stage. No return value.
    """
    assert len(stages) == len(epochs_list)
    synthetic_samples = synthetic_samples or []
    log        = {"stages": []}
    pretrained = None

    for idx, ((kinds, use_synth, use_real), n_epochs) in enumerate(zip(stages, epochs_list)):
        print(f"\n{'='*60}")
        print(f"Stage {idx+1}/{len(stages)}  kinds={kinds}  synth={use_synth}  real={use_real}")
        print(f"{'='*60}")

        pool = []
        if use_synth: pool.extend(synthetic_samples)
        if use_real:  pool.extend(real_samples)
        if not pool:
            print("[skip] empty pool"); continue

        h, _ = train(pool, card_classes, device,
                     kinds=kinds, seed=seed, epochs=n_epochs, batch_size=batch_size,
                     lr=lr, patience=patience, pretrained_path=pretrained,
                     save_path=save_path)
        pretrained = save_path

        log["stages"].append({
            "stage": idx+1, "kinds": kinds,
            "use_synthetic": use_synth, "use_real": use_real, "history": h,
        })
        with open(log_path, "w") as f:
            json.dump(log, f, indent=2)
        print(f"Log → {log_path}")


def plot_log(log_path="training_log.json"):
    """Plot training curves from JSON log. Epochs in global order, stages colored."""
    with open(log_path) as f:
        log = json.load(f)

    colors = plt.cm.tab10.colors
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    offset = 0

    for stage in log["stages"]:
        h = stage.get("history", {})
        if not h or not h.get("val_loss"): continue
        n      = len(h["val_loss"])
        color  = colors[(stage["stage"]-1) % len(colors)]
        src    = ("S" if stage["use_synthetic"] else "") + \
                 ("+" if stage["use_synthetic"] and stage["use_real"] else "") + \
                 ("R" if stage["use_real"] else "")
        kinds  = stage["kinds"]
        label  = f"S{stage['stage']} {'all' if kinds is None else str(kinds)[:20]} [{src}]"
        xs     = range(offset, offset+n)

        axes[0].plot(xs, h["val_loss"],   color=color, label=label, linewidth=2)
        axes[1].plot(xs, h["center_acc"], color=color, label=label, linewidth=2)
        axes[2].plot(xs, h["player_f1"],  color=color, label=label, linewidth=2)

        if offset > 0:
            for ax in axes: ax.axvline(offset, color="gray", linestyle="--", alpha=0.35)
        offset += n

    axes[0].set_title("Val Loss")
    axes[1].set_title("Center Accuracy"); axes[1].set_ylim(0, 1)
    axes[2].set_title("Player F1");       axes[2].set_ylim(0, 1)
    for ax in axes: ax.set_xlabel("epoch (global)"); ax.legend(fontsize=6)
    plt.tight_layout(); plt.show()


# ── Inference ─────────────────────────────────────────────────────────────────

def predict(image_id, crops_dir, zones, device, checkpoint="card_net.pt", player_thr=None):
    ckpt       = torch.load(checkpoint, map_location=device)
    classes    = ckpt["classes"]
    player_thr = player_thr or ckpt.get("player_thr", 0.4)
    model      = CardNet(len(classes)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle(f"{Path(checkpoint).stem}  |  {image_id}")

    for ax, zone in zip(axes, zones):
        crop_path = Path(crops_dir) / zone / f"{image_id}.png"
        if not crop_path.exists():
            ax.set_title(f"{zone}\n[no crop]"); ax.axis("off"); continue

        img_pil = Image.open(crop_path).convert("RGB")
        with torch.no_grad():
            probs = torch.sigmoid(model(TFMS(img_pil).unsqueeze(0).to(device)))[0].cpu()

        ax.imshow(np.array(img_pil)); ax.axis("off")

        if zone == "center":
            idx   = probs.argmax().item()
            label = f"{classes[idx]}\n({probs[idx]:.2f})"
        else:
            hits  = [f"{classes[i]} ({probs[i]:.2f})"
                     for i in range(len(classes)) if probs[i] >= player_thr]
            label = "\n".join(hits) if hits else "EMPTY"

        ax.set_title(f"{zone}\n{label}", fontsize=9)

    plt.tight_layout(); plt.show()


# ── GradCAM heatmap ───────────────────────────────────────────────────────────

def show_heatmap(image_id, zone, crops_dir, device, checkpoint="card_net.pt"):
    """
    GradCAM on the last conv activation (backbone[-1]).
    Shows: original | GradCAM | overlay.
    """
    ckpt    = torch.load(checkpoint, map_location=device)
    classes = ckpt["classes"]
    model   = CardNet(len(classes)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    crop_path = Path(crops_dir) / zone / f"{image_id}.png"
    if not crop_path.exists():
        print(f"[warn] not found: {crop_path}"); return

    img_pil = Image.open(crop_path).convert("RGB")
    img_t   = TFMS(img_pil).unsqueeze(0).to(device)

    # hook last activation (ReLU after last conv)
    saved = {}
    def fwd(m, i, o):
        saved["act"] = o
        o.retain_grad()
    handle = model.backbone[-1].register_forward_hook(fwd)

    out  = model(img_t)
    pred = out.argmax(1).item()
    model.zero_grad()
    out[0, pred].backward()
    handle.remove()

    act = saved["act"].squeeze(0)          # (C, H, W)
    grd = saved["act"].grad.squeeze(0)    # (C, H, W)
    w   = grd.mean(dim=(1,2))
    cam = F.relu((w[:,None,None] * act).sum(0)).detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    w_up = np.array(Image.fromarray(cam.astype(np.float32))
                    .resize(img_pil.size, Image.BILINEAR))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle(f"GradCAM  |  {image_id}  |  {zone}  |  pred: {classes[pred]}")
    axes[0].imshow(img_pil);                                             axes[0].set_title("original")
    axes[1].imshow(w_up, cmap="hot");                                    axes[1].set_title("GradCAM")
    axes[2].imshow(img_pil); axes[2].imshow(w_up, cmap="hot", alpha=0.5); axes[2].set_title("overlay")
    for ax in axes: ax.axis("off")
    plt.tight_layout(); plt.show()
    print(f"Predicted: {classes[pred]}")


# ── Submission ────────────────────────────────────────────────────────────────

def generate_submission(test_dir, crops_dir, zones, rotate, device,
                        checkpoint="card_net.pt", player_thr=None,
                        player_detector=None, output_path="submission.csv"):
    ckpt       = torch.load(checkpoint, map_location=device)
    classes    = ckpt["classes"]
    player_thr = player_thr or ckpt.get("player_thr", 0.4)
    model      = CardNet(len(classes)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    test_dir  = Path(test_dir)
    crops_dir = Path(crops_dir)
    for zone in zones:
        (crops_dir / zone).mkdir(parents=True, exist_ok=True)

    rows = []
    for img_path in sorted(p for p in test_dir.iterdir()
                            if p.suffix.lower() in (".jpg",".jpeg",".png")):
        image_id = img_path.stem
        img_cv   = cv2.imread(str(img_path))
        if img_cv is None: continue
        H, W = img_cv.shape[:2]

        for zone, (x, y, w, h) in zones.items():
            crop = img_cv[max(0,y):min(H,y+h), max(0,x):min(W,x+w)]
            if crop.size == 0: continue
            if zone in rotate: crop = cv2.rotate(crop, rotate[zone])
            cv2.imwrite(str(crops_dir / zone / f"{image_id}.png"), crop)

        active = (player_detector(str(img_path)) or "p1") if player_detector else "p1"

        preds = {}
        for zone in zones:
            p = crops_dir / zone / f"{image_id}.png"
            if not p.exists(): preds[zone] = None; continue
            with torch.no_grad():
                preds[zone] = torch.sigmoid(
                    model(TFMS(Image.open(p).convert("RGB")).unsqueeze(0).to(device))
                )[0].cpu()

        p = preds.get("center")
        center_card = classes[p.argmax().item()] if p is not None else "EMPTY"

        player_cards = []
        for i in range(1, 5):
            p = preds.get(f"player{i}")
            if p is None: player_cards.append("EMPTY"); continue
            hits = [classes[j] for j in range(len(classes)) if p[j] >= player_thr]
            player_cards.append(";".join(hits) if hits else "EMPTY")

        rows.append({"image_id": image_id, "center_card": center_card,
                     "active_player": active, "player_1_cards": player_cards[0],
                     "player_2_cards": player_cards[1], "player_3_cards": player_cards[2],
                     "player_4_cards": player_cards[3]})

    df_out = pd.DataFrame(rows, columns=["image_id","center_card","active_player",
                          "player_1_cards","player_2_cards","player_3_cards","player_4_cards"])
    df_out.to_csv(output_path, index=False)
    print(f"Saved {len(df_out)} rows → {output_path}")
    print(df_out.head())
    return df_out
