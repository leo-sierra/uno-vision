import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import cv2


# ── Patch grid config ─────────────────────────────────────────────────────────

PATCH_ROWS = 4
PATCH_COLS = 6
PATCH_SIZE = 40                          # each patch: 40×40 px
INPUT_H    = PATCH_ROWS * PATCH_SIZE     # 160
INPUT_W    = PATCH_COLS * PATCH_SIZE     # 240
N_PATCHES  = PATCH_ROWS * PATCH_COLS    # 24

TFMS = transforms.Compose([
    transforms.Resize((INPUT_H, INPUT_W)),   # (H, W)
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

# Sample kind tags — used for curriculum filtering
# Clean = grey background (L10007xx / L10008xx)
# Noise = floral/complex background (L10009xx)
ALL_KINDS = ["EMPTY", "SINGLE", "SINGLE_NOISE", "DOUBLE", "DOUBLE_NOISE",
             "TRIPLE", "TRIPLE_NOISE", "QUAD"]


# ── Patch CNN ─────────────────────────────────────────────────────────────────

class PatchCNN(nn.Module):
    """(3, 40, 40) patch → L-dim feature. Weights shared across all patches."""
    def __init__(self, L=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3,   32,  3, padding=1, bias=False), nn.BatchNorm2d(32),  nn.ReLU(),
            nn.MaxPool2d(2),                                                      # 20×20
            nn.Conv2d(32,  64,  3, padding=1, bias=False), nn.BatchNorm2d(64),  nn.ReLU(),
            nn.MaxPool2d(2),                                                      # 10×10
            nn.Conv2d(64,  128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),                                                      # 5×5
            nn.Conv2d(128, L,   3, padding=1, bias=False), nn.BatchNorm2d(L),   nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),                                              # 1×1
            nn.Flatten(),                                                         # L
        )

    def forward(self, x):
        return self.net(x)


# ── Gated Attention (from lab) ────────────────────────────────────────────────

class GatedAttention(nn.Module):
    """Ilse et al. 2018. (N, L) → pooled (L,) and optionally weights (N,)."""
    def __init__(self, L=256, M=128):
        super().__init__()
        self.V = nn.Linear(L, M)
        self.U = nn.Linear(L, M)
        self.W = nn.Linear(M, 1)

    def forward(self, x, return_weights=False):
        a = torch.tanh(self.V(x)) * torch.sigmoid(self.U(x))  # (N, M)
        a = F.softmax(self.W(a), dim=0)                        # (N, 1)
        pooled = (a * x).sum(dim=0)                            # (L,)
        if return_weights:
            return pooled, a.squeeze(1)
        return pooled


# ── Model ─────────────────────────────────────────────────────────────────────

class CardNet(nn.Module):
    """
    6×4 patch grid (24 patches, 40×40 each) → shared PatchCNN
    → GatedAttention → single multi-label head.

    mode='cls'  → (B, C) logits
    mode='attn' → (N,)   attention weights, B must be 1
    """
    def __init__(self, num_classes, L=256, M=128,
                 rows=PATCH_ROWS, cols=PATCH_COLS):
        super().__init__()
        self.rows = rows
        self.cols = cols
        self.N    = rows * cols
        self.L    = L

        self.patch_cnn = PatchCNN(L)
        self.attn_pool = GatedAttention(L, M)
        self.head      = nn.Linear(L, num_classes)

    def _patches(self, x):
        """(B, 3, H, W) → (B, N, 3, Ph, Pw)"""
        B, C, H, W = x.shape
        Ph = H // self.rows
        Pw = W // self.cols
        p = x.unfold(2, Ph, Ph).unfold(3, Pw, Pw)   # (B, C, rows, cols, Ph, Pw)
        p = p.permute(0, 2, 3, 1, 4, 5)             # (B, rows, cols, C, Ph, Pw)
        return p.reshape(B, self.N, C, Ph, Pw)

    def forward(self, x, mode="cls"):
        B = x.shape[0]
        patches = self._patches(x)                   # (B, N, 3, Ph, Pw)
        Ph, Pw  = patches.shape[3], patches.shape[4]
        feats   = self.patch_cnn(
            patches.reshape(B * self.N, 3, Ph, Pw)
        ).reshape(B, self.N, self.L)                 # (B, N, L)

        if mode == "attn":
            _, w = self.attn_pool(feats[0], return_weights=True)
            return w                                 # (N,)

        pooled = torch.stack(
            [self.attn_pool(feats[b]) for b in range(B)]
        )                                            # (B, L)
        return self.head(pooled)                     # (B, C)


# ── Dataset building ──────────────────────────────────────────────────────────

def _parse(cell):
    if pd.isna(cell): return []
    s = str(cell).strip()
    return [] if s in ("", "EMPTY") else [t.strip() for t in s.split(";") if t.strip()]

def _kind_tag(image_id, n_cards):
    """Assign curriculum kind tag to a sample."""
    noisy = str(image_id).startswith("L10009")
    if n_cards == 0: return "EMPTY"
    if n_cards == 1: return "SINGLE_NOISE" if noisy else "SINGLE"
    if n_cards == 2: return "DOUBLE_NOISE" if noisy else "DOUBLE"
    if n_cards == 3: return "TRIPLE_NOISE" if noisy else "TRIPLE"
    return "QUAD"


def build_samples(df, crops_dir, class_to_idx, num_classes, center_col, player_cols):
    """
    Returns (samples, card_freq).
    Each sample: (img_path, kind_tag, multi_hot, weight)
      kind_tag  — one of ALL_KINDS, for curriculum filtering
      multi_hot — float tensor of shape (num_classes,)
      weight    — 1 / freq(rarest card), for WeightedRandomSampler
    """
    raw = []
    card_freq = Counter()

    for _, row in df.iterrows():
        iid = str(row["image_id"])

        # center
        p   = Path(crops_dir) / "center" / f"{iid}.png"
        tok = str(row[center_col]).strip()
        if p.exists() and tok in class_to_idx:
            raw.append((p, iid, [tok]))
            card_freq[tok] += 1

        # players (include empty zones)
        for i, col in enumerate(player_cols, 1):
            p     = Path(crops_dir) / f"player{i}" / f"{iid}.png"
            if not p.exists(): continue
            cards = _parse(row[col])
            raw.append((p, iid, cards))
            for c in cards:
                card_freq[c] += 1

    samples = []
    for path, iid, cards in raw:
        mh = torch.zeros(num_classes, dtype=torch.float32)
        for c in cards:
            if c in class_to_idx: mh[class_to_idx[c]] = 1.0

        if cards:
            min_freq = min((card_freq[c] for c in cards if c in class_to_idx), default=1)
            w = 1.0 / min_freq
        else:
            w = 1.0

        tag = _kind_tag(iid, len(cards))
        samples.append((path, tag, mh, w))

    return samples, card_freq


class ZoneDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        path, tag, label, _ = self.samples[i]
        img = TFMS(Image.open(path).convert("RGB"))
        # 0=center-like (single card), 1=player-like (multi) — used for metrics only
        k = 0 if label.sum().item() <= 1 else 1
        return img, k, label


# ── Training ──────────────────────────────────────────────────────────────────

def train(df, crops_dir, card_classes, class_to_idx, device,
          center_col, player_cols,
          kinds=None,
          seed=42, epochs=30, batch_size=16, lr=1e-3,
          pos_weight=5.0, player_thr=0.4, center_thr=0.6,
          patience=15, pretrained_path=None,
          save_path="card_net.pt"):
    """
    Train (or fine-tune) CardNet on a subset of the dataset defined by `kinds`.

    kinds — list of kind tags to include, e.g. ['EMPTY', 'SINGLE'].
            None = use all samples.
    pretrained_path — if given, loads weights before training (for curriculum).
    """
    num_classes   = len(card_classes)
    all_samples, card_freq = build_samples(
        df, crops_dir, class_to_idx, num_classes, center_col, player_cols
    )

    # filter by kind
    if kinds is not None:
        subset = [s for s in all_samples if s[1] in kinds]
    else:
        subset = all_samples

    if not subset:
        print(f"[warn] no samples for kinds={kinds}"); return {}, None

    random.Random(seed).shuffle(subset)
    split    = int(0.6 * len(subset))
    train_s  = subset[:split]
    val_s    = subset[split:]

    w        = torch.tensor([s[3] for s in train_s], dtype=torch.float)
    sampler  = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
    train_dl = DataLoader(ZoneDataset(train_s), batch_size=batch_size,
                          sampler=sampler, num_workers=0)
    val_dl   = DataLoader(ZoneDataset(val_s),   batch_size=batch_size,
                          shuffle=False,         num_workers=0)

    kind_counts = Counter(s[1] for s in subset)
    print(f"\nKinds: {dict(kind_counts)}")
    print(f"Train: {len(train_s)}   Val: {len(val_s)}")

    model = CardNet(num_classes).to(device)
    if pretrained_path and Path(pretrained_path).exists():
        ckpt = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded weights from {pretrained_path}")

    # per-class pos_weight: rare cards get higher weight
    max_freq = max(card_freq.values()) if card_freq else 1
    pw = torch.tensor(
        [max_freq / card_freq.get(c, max_freq) * pos_weight for c in card_classes],
        dtype=torch.float32, device=device
    )
    bce   = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history        = {"train_loss": [], "val_loss": [], "center_acc": [], "player_f1": []}
    best           = float("inf")
    patience_count = 0

    for ep in range(1, epochs + 1):
        # train
        model.train(); tr_loss = n = 0
        for x, _, labels in train_dl:
            x, labels = x.to(device), labels.to(device)
            loss = bce(model(x), labels)
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item() * x.size(0); n += x.size(0)
        sched.step()

        # val
        model.eval(); vl = vn = 0
        c_ok = c_n = p_tp = p_fp = p_fn = 0
        with torch.no_grad():
            for x, kind, labels in val_dl:
                x, kind, labels = x.to(device), kind.to(device), labels.to(device)
                logits = model(x)
                vl    += bce(logits, labels).item() * x.size(0); vn += x.size(0)
                probs  = torch.sigmoid(logits)

                mc = kind == 0
                if mc.any():
                    pred  = probs[mc].argmax(1)
                    gt    = labels[mc].argmax(1)
                    c_ok += (pred == gt).sum().item(); c_n += mc.sum().item()

                mp = kind == 1
                if mp.any():
                    pp    = (probs[mp] >= player_thr).float(); yt = labels[mp]
                    p_tp += ((pp==1)&(yt==1)).sum().item()
                    p_fp += ((pp==1)&(yt==0)).sum().item()
                    p_fn += ((pp==0)&(yt==1)).sum().item()

        val_loss = vl / max(1, vn)
        c_acc    = c_ok / max(1, c_n)
        prec     = p_tp / max(1, p_tp + p_fp)
        rec      = p_tp / max(1, p_tp + p_fn)
        f1       = 2*prec*rec / max(1e-9, prec + rec)

        history["train_loss"].append(tr_loss / max(1, n))
        history["val_loss"].append(val_loss)
        history["center_acc"].append(c_acc)
        history["player_f1"].append(f1)

        print(f"ep {ep:03d} | loss {val_loss:.3f} | center_acc {c_acc:.3f} | "
              f"player_F1 {f1:.3f} | patience {patience_count}/{patience}")

        if val_loss < best:
            best = val_loss; patience_count = 0
            torch.save({"model": model.state_dict(), "classes": card_classes,
                        "player_thr": player_thr, "center_thr": center_thr}, save_path)
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"Early stopping at epoch {ep}.")
                break

    print(f"Best val loss {best:.4f} → {save_path}")
    return history, model


def multitrain(df, crops_dir, card_classes, class_to_idx, device,
               center_col, player_cols,
               stages, epochs_list,
               seed=42, batch_size=16, lr=1e-3,
               pos_weight=5.0, player_thr=0.4, center_thr=0.6,
               patience=15, save_path="card_net.pt"):
    """
    Curriculum training: run train() sequentially across stages.

    stages      — list of kind-tag lists, one per stage.
    epochs_list — list of epoch counts, one per stage.

    Example:
        stages = [
            ["EMPTY", "SINGLE"],
            ["EMPTY", "SINGLE", "SINGLE_NOISE"],
            ["EMPTY", "SINGLE", "SINGLE_NOISE", "DOUBLE"],
            ["EMPTY", "SINGLE", "SINGLE_NOISE", "DOUBLE", "DOUBLE_NOISE", "TRIPLE"],
        ]
        epochs_list = [30, 50, 30, 40]
    """
    assert len(stages) == len(epochs_list), "stages and epochs_list must have the same length"

    all_history = []
    pretrained  = None

    for stage_idx, (kinds, n_epochs) in enumerate(zip(stages, epochs_list)):
        print(f"\n{'='*60}")
        print(f"  Stage {stage_idx+1}/{len(stages)}: {kinds}")
        print(f"{'='*60}")

        h, _ = train(
            df=df, crops_dir=crops_dir,
            card_classes=card_classes, class_to_idx=class_to_idx, device=device,
            center_col=center_col, player_cols=player_cols,
            kinds=kinds, seed=seed, epochs=n_epochs, batch_size=batch_size,
            lr=lr, pos_weight=pos_weight, player_thr=player_thr,
            center_thr=center_thr, patience=patience,
            pretrained_path=pretrained, save_path=save_path,
        )
        pretrained = save_path
        all_history.append((kinds, h))

    return all_history


def plot_history(all_history):
    """
    Plot training curves. Accepts either:
      - a single history dict (from train)
      - a list of (kinds, history) tuples (from multitrain)
    """
    if isinstance(all_history, dict):
        all_history = [("all", all_history)]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    titles = ["Val Loss", "Center Accuracy", "Player F1"]
    keys   = ["val_loss", "center_acc", "player_f1"]
    offset = 0

    for kinds, h in all_history:
        label = str(kinds)
        n     = len(h["val_loss"])
        xs    = range(offset, offset + n)
        for ax, key in zip(axes, keys):
            ax.plot(xs, h[key], label=label)
        offset += n

    # mark stage boundaries
    offset = 0
    for _, h in all_history[:-1]:
        offset += len(h["val_loss"])
        for ax in axes:
            ax.axvline(offset, color="gray", linestyle="--", alpha=0.5)

    for ax, title in zip(axes, titles):
        ax.set_title(title); ax.set_xlabel("epoch"); ax.legend(fontsize=7)

    plt.tight_layout(); plt.show()


# ── Inference ─────────────────────────────────────────────────────────────────

def predict(image_id, crops_dir, zones, device, checkpoint="card_net.pt",
            player_thr=None, center_thr=None):
    ckpt       = torch.load(checkpoint, map_location=device)
    classes    = ckpt["classes"]
    center_thr = center_thr or ckpt.get("center_thr", 0.6)
    player_thr = player_thr or ckpt.get("player_thr", 0.4)
    model      = CardNet(len(classes)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle(f"{Path(checkpoint).stem}  |  {image_id}", fontsize=11)

    for ax, zone in zip(axes, zones):
        crop_path = Path(crops_dir) / zone / f"{image_id}.png"
        if not crop_path.exists():
            ax.set_title(f"{zone}\n[no crop]"); ax.axis("off"); continue

        img_pil = Image.open(crop_path).convert("RGB")
        with torch.no_grad():
            probs = torch.sigmoid(model(TFMS(img_pil).unsqueeze(0).to(device)))[0]

        ax.imshow(np.array(img_pil)); ax.axis("off")

        if zone == "center":
            idx   = probs.argmax().item()
            conf  = probs[idx].item()
            flag  = "✓" if conf >= center_thr else "?"
            label = f"{flag} {classes[idx]}\n({conf:.2f})"
        else:
            hits  = [f"{classes[i]} ({probs[i]:.2f})"
                     for i in range(len(classes)) if probs[i] >= player_thr]
            label = "\n".join(hits) if hits else "EMPTY"

        ax.set_title(f"{zone}\n{label}", fontsize=9)

    plt.tight_layout(); plt.show()


# ── Attention heatmap ─────────────────────────────────────────────────────────

def show_heatmap(image_id, zone, crops_dir, device, checkpoint="card_net.pt"):
    """
    Visualise gated attention for any zone (center, player1–4).
    Attention grid is PATCH_ROWS×PATCH_COLS (4×6), bilinear-upsampled to image size.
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
    with torch.no_grad():
        weights = model(TFMS(img_pil).unsqueeze(0).to(device), mode="attn").cpu().numpy()

    # reshape (N,) → (rows, cols) and upsample to image size
    w_grid = weights.reshape(PATCH_ROWS, PATCH_COLS).astype(np.float32)
    w_up   = np.array(
        Image.fromarray(w_grid).resize(img_pil.size, Image.BILINEAR)
    )
    w_up   = (w_up - w_up.min()) / (w_up.max() - w_up.min() + 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle(f"Attention heatmap  |  {image_id}  |  {zone}", fontsize=11)

    axes[0].imshow(img_pil);                                    axes[0].set_title("original")
    axes[1].imshow(w_up, cmap="hot");                           axes[1].set_title(f"attention ({PATCH_ROWS}×{PATCH_COLS})")
    axes[2].imshow(img_pil); axes[2].imshow(w_up, cmap="hot", alpha=0.5); axes[2].set_title("overlay")
    for ax in axes: ax.axis("off")

    plt.tight_layout(); plt.show()

    top3 = weights.argsort()[-3:][::-1]
    print("Top-3 patches (row, col):",
          [(int(i // PATCH_COLS), int(i % PATCH_COLS)) for i in top3])

def generate_submission(test_dir, crops_dir, zones, rotate, device,
                        checkpoint="card_net.pt",
                        player_thr=None, center_thr=None,
                        output_path="submission.csv"):
    """
    Run inference on all test images and write a Kaggle submission CSV.
    active_player is currently hardcoded to 'p1' — needs a separate model.
    """
    import cv2

    ckpt       = torch.load(checkpoint, map_location=device)
    classes    = ckpt["classes"]
    center_thr = center_thr or ckpt.get("center_thr", 0.6)
    player_thr = player_thr or ckpt.get("player_thr", 0.4)
    model      = CardNet(len(classes)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    test_dir  = Path(test_dir)
    crops_dir = Path(crops_dir)

    # find all test images
    exts      = (".jpg", ".jpeg", ".png")
    test_imgs = sorted(p for p in test_dir.iterdir() if p.suffix.lower() in exts)
    if not test_imgs:
        print(f"[warn] no images found in {test_dir}"); return

    # ensure crop folders exist
    for zone in zones:
        (crops_dir / zone).mkdir(parents=True, exist_ok=True)

    rows = []
    for img_path in test_imgs:
        image_id = img_path.stem
        img_cv   = cv2.imread(str(img_path))
        if img_cv is None:
            print(f"[skip] could not read {img_path}"); continue
        H, W = img_cv.shape[:2]

        # crop zones
        for zone, (x, y, w, h) in zones.items():
            crop = img_cv[max(0,y):min(H,y+h), max(0,x):min(W,x+w)]
            if crop.size == 0: continue
            if zone in rotate:
                crop = cv2.rotate(crop, rotate[zone])
            cv2.imwrite(str(crops_dir / zone / f"{image_id}.png"), crop)

        # run model on each zone
        preds = {}
        for zone in zones:
            crop_path = crops_dir / zone / f"{image_id}.png"
            if not crop_path.exists():
                preds[zone] = None; continue
            img_pil = Image.open(crop_path).convert("RGB")
            with torch.no_grad():
                probs = torch.sigmoid(
                    model(TFMS(img_pil).unsqueeze(0).to(device))
                )[0].cpu()
            preds[zone] = probs

        # format center
        p = preds.get("center")
        if p is not None:
            center_card = classes[p.argmax().item()]
        else:
            center_card = "EMPTY"

        # format players
        player_cards = []
        for i in range(1, 5):
            p = preds.get(f"player{i}")
            if p is None:
                player_cards.append("EMPTY"); continue
            hits = [classes[j] for j in range(len(classes)) if p[j] >= player_thr]
            player_cards.append(";".join(hits) if hits else "EMPTY")

        rows.append({
            "image_id":       image_id,
            "center_card":    center_card,
            "active_player":  detect_active_player(img_cv, zones),       # TODO: needs separate token detector
            "player_1_cards": player_cards[0],
            "player_2_cards": player_cards[1],
            "player_3_cards": player_cards[2],
            "player_4_cards": player_cards[3],
        })

    df_out = pd.DataFrame(rows, columns=[
        "image_id", "center_card", "active_player",
        "player_1_cards", "player_2_cards", "player_3_cards", "player_4_cards"
    ])
    df_out.to_csv(output_path, index=False)
    print(f"Saved {len(df_out)} rows → {output_path}")
    print(df_out.head())
    return df_out

def detect_active_player(img_cv, zones):
    """Heuristic: find which player zone contains the dark marker token."""
    for i, zone in enumerate(["player1","player2","player3","player4"], 1):
        x, y, w, h = zones[zone]
        H, W = img_cv.shape[:2]
        crop = img_cv[max(0,y):min(H,y+h), max(0,x):min(W,x+w)]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        dark = (gray < 50).sum()           # count very dark pixels
        if dark > 300:                     # threshold — tune this
            return f"p{i}"
    return "p1"   # fallback