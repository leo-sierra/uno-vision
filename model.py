"""
CardNet — PatchCNN + Transformer Encoder (~11.9M parameters).

Architecture:
  Input (B, 3, 160, 240)
  → 6×4 = 24 patches of (3, 40, 40)
  → Shared PatchCNN → (B, 24, 384)
  → CLS token + positional embedding → (B, 25, 384)
  → 6 × TransformerBlock(384, 6 heads)
  → CLS output → Linear(384, num_classes) → sigmoid

Interpretability: CLS→patch attention from last transformer block
gives a 24-dim heatmap reshaped to 4×6.
"""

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


# ── Grid / transform config ───────────────────────────────────────────────────

PATCH_ROWS = 4
PATCH_COLS = 6
PATCH_SIZE = 40
INPUT_H    = PATCH_ROWS * PATCH_SIZE    # 160
INPUT_W    = PATCH_COLS * PATCH_SIZE    # 240
N_PATCHES  = PATCH_ROWS * PATCH_COLS   # 24

TFMS = transforms.Compose([
    transforms.Resize((INPUT_H, INPUT_W)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

ALL_KINDS = [
    "EMPTY",
    "SINGLE", "SINGLE_NOISE",
    "DOUBLE", "DOUBLE_NOISE",
    "TRIPLE", "TRIPLE_NOISE",
    "QUAD",
]


# ── Architecture ──────────────────────────────────────────────────────────────

class PatchCNN(nn.Module):
    """Shared CNN: (3, 40, 40) → embed_dim feature."""
    def __init__(self, embed_dim=384):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3,   64,  3, padding=1, bias=False), nn.BatchNorm2d(64),  nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64,  128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(256, embed_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block, optionally returns attention weights."""
    def __init__(self, embed_dim=384, num_heads=6, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn  = nn.MultiheadAttention(embed_dim, num_heads,
                                            dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_dim    = int(embed_dim * mlp_ratio)
        self.mlp   = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim), nn.Dropout(dropout),
        )

    def forward(self, x, return_attn=False):
        normed            = self.norm1(x)
        attn_out, weights = self.attn(normed, normed, normed,
                                       need_weights=True, average_attn_weights=True)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return (x, weights) if return_attn else x


class CardNet(nn.Module):
    """
    mode='cls'  → (B, C) logits
    mode='attn' → (N,)   CLS→patch attention weights, B must be 1
    """
    def __init__(self, num_classes, embed_dim=384, num_heads=6, num_blocks=6,
                 rows=PATCH_ROWS, cols=PATCH_COLS):
        super().__init__()
        self.rows  = rows
        self.cols  = cols
        self.N     = rows * cols
        self.embed = embed_dim

        self.patch_cnn = PatchCNN(embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.N + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads) for _ in range(num_blocks)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def _patches(self, x):
        B, C, H, W = x.shape
        Ph = H // self.rows; Pw = W // self.cols
        p  = x.unfold(2, Ph, Ph).unfold(3, Pw, Pw)
        p  = p.permute(0, 2, 3, 1, 4, 5)
        return p.reshape(B, self.N, C, Ph, Pw)

    def forward(self, x, mode="cls"):
        B       = x.shape[0]
        patches = self._patches(x)
        Ph, Pw  = patches.shape[3], patches.shape[4]
        feats   = self.patch_cnn(
            patches.reshape(B * self.N, 3, Ph, Pw)
        ).reshape(B, self.N, self.embed)

        cls = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls, feats], dim=1) + self.pos_embed

        if mode == "attn":
            for block in self.blocks[:-1]:
                seq = block(seq)
            seq, attn = self.blocks[-1](seq, return_attn=True)
            return attn[0, 0, 1:].detach().cpu()   # (N,)

        for block in self.blocks:
            seq = block(seq)
        return self.head(self.norm(seq)[:, 0])      # (B, C)


def count_parameters(model):
    n = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n:,}  ({n/1e6:.2f}M)")
    return n


# ── Dataset ───────────────────────────────────────────────────────────────────

def _parse(cell):
    if pd.isna(cell): return []
    s = str(cell).strip()
    return [] if s in ("", "EMPTY") else [t.strip() for t in s.split(";") if t.strip()]


def _kind_tag(image_id, n_cards):
    noisy = str(image_id).startswith("L10009")
    if n_cards == 0: return "EMPTY"
    if n_cards == 1: return "SINGLE_NOISE" if noisy else "SINGLE"
    if n_cards == 2: return "DOUBLE_NOISE" if noisy else "DOUBLE"
    if n_cards == 3: return "TRIPLE_NOISE" if noisy else "TRIPLE"
    return "QUAD"


def build_real_samples(df, crops_dir, class_to_idx, num_classes, center_col, player_cols):
    """Build (img_path, kind_tag, multi_hot, weight) from real game frames."""
    raw       = []
    card_freq = Counter()

    for _, row in df.iterrows():
        iid = str(row["image_id"])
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
        samples.append((path, _kind_tag(iid, len(cards)), mh, w))

    return samples, card_freq


class ZoneDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        path, tag, label, _ = self.samples[i]
        img = TFMS(Image.open(path).convert("RGB"))
        k   = 0 if label.sum().item() <= 1 else 1
        return img, k, label


# ── Training ──────────────────────────────────────────────────────────────────

def train(samples, card_classes, device,
          kinds=None,
          seed=42, epochs=30, batch_size=16, lr=1e-3,
          pos_weight_scale=5.0, player_thr=0.4, center_thr=0.6,
          patience=15, pretrained_path=None, card_freq=None,
          save_path="card_net.pt"):
    """
    Train CardNet on a subset of samples defined by `kinds`.

    log_path  — CSV file to append per-epoch metrics to (written live).
    stage_idx — stage number written to the log for later filtering.
    """
    num_classes = len(card_classes)
    subset      = [s for s in samples if kinds is None or s[1] in kinds]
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

    print(f"Kinds: {dict(Counter(s[1] for s in subset))}")
    print(f"Train: {len(train_s)}   Val: {len(val_s)}")

    model = CardNet(num_classes).to(device)
    if pretrained_path and Path(pretrained_path).exists():
        ckpt = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded weights from {pretrained_path}")

    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history        = {"train_loss": [], "val_loss": [], "center_acc": [], "player_f1": []}
    best           = float("inf")
    patience_count = 0

    for ep in range(1, epochs + 1):
        # ── train ─────────────────────────────────────────────────────────────
        model.train(); tr_loss = n = 0
        for x, _, labels in train_dl:
            x, labels = x.to(device), labels.to(device)

            #new loss
            logits = model(x)
            p      = torch.sigmoid(logits)
            bce   = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
            pt     = labels * p + (1 - labels) * (1 - p)
            loss   = ((1 - pt).pow(2) * bce).sum() / labels.sum().clamp(min=1)

            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item() * x.size(0); n += x.size(0)
        sched.step()

        # ── val ───────────────────────────────────────────────────────────────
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
                    c_ok += (probs[mc].argmax(1) == labels[mc].argmax(1)).sum().item()
                    c_n  += mc.sum().item()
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

        print(f"ep {ep:03d} | loss {val_loss:.3f} | "
              f"center_acc {c_acc:.3f} | player_F1 {f1:.3f} | "
              f"patience {patience_count}/{patience}")

        # ── early stopping ────────────────────────────────────────────────────
        if val_loss < best:
            best = val_loss; patience_count = 0
            # at end of train(), replace hardcoded player_thr in torch.save:
            best_thr = find_best_threshold(model, val_dl, device, card_classes)
            torch.save({"model": model.state_dict(), "classes": card_classes,
                        "player_thr": best_thr, "center_thr": None}, save_path)
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"Early stopping at epoch {ep}."); break

    best_thr = find_best_threshold(model, val_dl, device, card_classes)
    torch.save({"model": model.state_dict(), "classes": card_classes,
                "player_thr": best_thr, "center_thr": None}, save_path)

    print(f"Best val loss {best:.4f} → {save_path}")
    return history, model


def multitrain(real_samples, card_classes, device,
               stages, epochs_list,
               synthetic_samples=None,
               seed=42, batch_size=16, lr=1e-3,
               pos_weight_scale=5.0, player_thr=0.4, center_thr=0.6,
               patience=15, save_path="card_net.pt", card_freq=None,
               log_path="training_log.json"):          # ← now JSON, not CSV
    assert len(stages) == len(epochs_list)
    synthetic_samples = synthetic_samples or []

    log        = {"stages": []}
    pretrained = None

    for idx, ((kinds, use_synth, use_real), n_epochs) in enumerate(zip(stages, epochs_list)):
        stage_num = idx + 1
        print(f"\n{'='*60}")
        print(f"  Stage {stage_num}/{len(stages)}  kinds={kinds}  "
              f"synth={use_synth}  real={use_real}")
        print(f"{'='*60}")

        pool = []
        if use_synth: pool.extend(synthetic_samples)
        if use_real:  pool.extend(real_samples)

        if not pool:
            print("[skip] empty pool"); continue

        h, _ = train(
            samples=pool, card_classes=card_classes, device=device,
            kinds=kinds, seed=seed, epochs=n_epochs, batch_size=batch_size,
            lr=lr, pos_weight_scale=pos_weight_scale,
            player_thr=player_thr, center_thr=center_thr,
            patience=patience, pretrained_path=pretrained,
            card_freq=card_freq, save_path=save_path,
        )
        pretrained = save_path

        log["stages"].append({
            "stage":         stage_num,
            "kinds":         kinds,
            "use_synthetic": use_synth,
            "use_real":      use_real,
            "history":       h,
        })

        # write after every stage so progress is never lost
        with open(log_path, "w") as f:
            json.dump(log, f, indent=2)
        print(f"Log saved → {log_path}")

    # no return


# ── History logging helpers ───────────────────────────────────────────────────

def _save_history(all_history, path):
    serialisable = []
    for kinds, use_synth, use_real, h in all_history:
        serialisable.append({
            "kinds": kinds, "use_synthetic": use_synth, "use_real": use_real,
            "history": h,
        })
    with open(path, "w") as f:
        json.dump(serialisable, f, indent=2)

def plot_log(log_path="training_log.json"):
    """
    Plot training curves from the JSON log written by multitrain().
    Each stage gets its own colour. Epochs are shown in global order.
    Works any time after training starts — just re-run this cell.
    """
    with open(log_path) as f:
        log = json.load(f)

    stages = log["stages"]
    colors = plt.cm.tab10.colors

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    titles = ["Val Loss", "Center Accuracy", "Player F1"]
    keys   = ["val_loss", "center_acc", "player_f1"]

    global_ep = 0
    for stage in stages:
        h      = stage["history"]
        if not h or not h.get("val_loss"):   # ← add this line
            continue
        n      = len(h["val_loss"])
        color  = colors[(stage["stage"] - 1) % len(colors)]
        kinds  = stage["kinds"]
        src    = ("S" if stage["use_synthetic"] else "") + \
                 ("+" if stage["use_synthetic"] and stage["use_real"] else "") + \
                 ("R" if stage["use_real"] else "")
        label  = f"S{stage['stage']} {'all' if kinds is None else str(kinds)[:18]} [{src}]"
        xs     = range(global_ep, global_ep + n)

        for ax, key in zip(axes, keys):
            ax.plot(xs, h[key], color=color, label=label)
            if global_ep > 0:
                ax.axvline(global_ep, color="gray", linestyle="--", alpha=0.35)

        global_ep += n

    for ax, title in zip(axes, titles):
        ax.set_title(title)
        ax.set_xlabel("epoch (global)")
        ax.legend(fontsize=6)
    axes[1].set_ylim(0, 1)
    axes[2].set_ylim(0, 1)

    plt.tight_layout()
    plt.show()
    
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
            probs = torch.sigmoid(
                model(TFMS(img_pil).unsqueeze(0).to(device))
            )[0].cpu()

        ax.imshow(np.array(img_pil)); ax.axis("off")

        if zone == "center":
            idx   = probs.argmax().item(); conf = probs[idx].item()
            label = f"{'✓' if conf >= center_thr else '?'} {classes[idx]}\n({conf:.2f})"
        else:
            hits  = [f"{classes[i]} ({probs[i]:.2f})"
                     for i in range(len(classes)) if probs[i] >= player_thr]
            label = "\n".join(hits) if hits else "EMPTY"

        ax.set_title(f"{zone}\n{label}", fontsize=9)

    plt.tight_layout(); plt.show()


# ── Attention heatmap ─────────────────────────────────────────────────────────

def show_heatmap(image_id, zone, crops_dir, device, checkpoint="card_net.pt"):
    """
    Display CLS→patch attention from the last transformer block as a heatmap.
    Reshape 24 weights → 4×6 grid → bilinear upsample to image size.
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
        weights = model(
            TFMS(img_pil).unsqueeze(0).to(device), mode="attn"
        ).numpy()

    w_grid = weights.reshape(PATCH_ROWS, PATCH_COLS).astype(np.float32)
    w_up   = np.array(Image.fromarray(w_grid).resize(img_pil.size, Image.BILINEAR))
    w_up   = (w_up - w_up.min()) / (w_up.max() - w_up.min() + 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle(f"Attention heatmap  |  {image_id}  |  {zone}", fontsize=11)
    axes[0].imshow(img_pil);                                            axes[0].set_title("original")
    axes[1].imshow(w_up, cmap="hot");                                   axes[1].set_title(f"CLS→patch ({PATCH_ROWS}×{PATCH_COLS})")
    axes[2].imshow(img_pil); axes[2].imshow(w_up, cmap="hot", alpha=0.5); axes[2].set_title("overlay")
    for ax in axes: ax.axis("off")
    plt.tight_layout(); plt.show()

    top3 = weights.argsort()[-3:][::-1]
    print("Top-3 patches (row, col):",
          [(int(i // PATCH_COLS), int(i % PATCH_COLS)) for i in top3])


# ── Submission ────────────────────────────────────────────────────────────────

def generate_submission(test_dir, crops_dir, zones, rotate, device,
                        checkpoint="card_net.pt",
                        player_thr=None, center_thr=None,
                        player_detector=None,
                        output_path="submission.csv"):
    """
    Crop test images on the fly, run card model + player detector, write CSV.

    player_detector — callable(image_path_str) → 'p1'|'p2'|'p3'|'p4'|None
                      e.g. token_searching from player.py
    """
    ckpt       = torch.load(checkpoint, map_location=device)
    classes    = ckpt["classes"]
    center_thr = center_thr or ckpt.get("center_thr", 0.6)
    player_thr = player_thr or ckpt.get("player_thr", 0.4)
    model      = CardNet(len(classes)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    test_dir  = Path(test_dir)
    crops_dir = Path(crops_dir)
    for zone in zones:
        (crops_dir / zone).mkdir(parents=True, exist_ok=True)

    test_imgs = sorted(
        p for p in test_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not test_imgs:
        print(f"[warn] no images in {test_dir}"); return

    rows = []
    for img_path in test_imgs:
        image_id = img_path.stem
        img_cv   = cv2.imread(str(img_path))
        if img_cv is None: print(f"[skip] {img_path}"); continue
        H, W = img_cv.shape[:2]

        for zone, (x, y, w, h) in zones.items():
            crop = img_cv[max(0,y):min(H,y+h), max(0,x):min(W,x+w)]
            if crop.size == 0: continue
            if zone in rotate: crop = cv2.rotate(crop, rotate[zone])
            cv2.imwrite(str(crops_dir / zone / f"{image_id}.png"), crop)

        active = player_detector(str(img_path)) or "p1" \
                 if player_detector else "p1"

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

        rows.append({
            "image_id":       image_id,
            "center_card":    center_card,
            "active_player":  active,
            "player_1_cards": player_cards[0],
            "player_2_cards": player_cards[1],
            "player_3_cards": player_cards[2],
            "player_4_cards": player_cards[3],
        })

    df_out = pd.DataFrame(rows, columns=[
        "image_id","center_card","active_player",
        "player_1_cards","player_2_cards","player_3_cards","player_4_cards",
    ])
    df_out.to_csv(output_path, index=False)
    print(f"Saved {len(df_out)} rows → {output_path}")
    print(df_out.head())
    return df_out


def find_best_threshold(model, val_dl, device, card_classes, candidates=None):
    """
    Sweep threshold values on the validation set and return the one
    that maximises multi-label F1 for player zones.
    """
    if candidates is None:
        candidates = [round(t, 2) for t in torch.arange(0.1, 0.9, 0.02).tolist()]

    model.eval()
    all_probs  = []
    all_labels = []

    with torch.no_grad():
        for x, kind, labels in val_dl:
            x, kind, labels = x.to(device), kind.to(device), labels.to(device)
            probs = torch.sigmoid(model(x))
            mp    = kind == 1          # player zones only
            if mp.any():
                all_probs.append(probs[mp].cpu())
                all_labels.append(labels[mp].cpu())

    if not all_probs:
        return 0.5

    probs_cat  = torch.cat(all_probs)
    labels_cat = torch.cat(all_labels)

    best_thr, best_f1 = 0.5, 0.0
    for thr in candidates:
        pp   = (probs_cat >= thr).float()
        tp   = ((pp==1) & (labels_cat==1)).sum().item()
        fp   = ((pp==1) & (labels_cat==0)).sum().item()
        fn   = ((pp==0) & (labels_cat==1)).sum().item()
        prec = tp / max(1, tp + fp)
        rec  = tp / max(1, tp + fn)
        f1   = 2*prec*rec / max(1e-9, prec + rec)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr

    print(f"Best player threshold: {best_thr:.2f}  (val F1={best_f1:.3f})")
    return best_thr