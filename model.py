"""
CardNet — Option C: Shared PatchCNN + Transformer Encoder
~11.9M parameters (within the 12M limit).

Architecture per forward pass:
  Input (B, 3, 160, 240)
  → 6×4 = 24 patches of (3, 40, 40)
  → Shared PatchCNN → (B, 24, 384)     local features per patch
  → Prepend CLS token → (B, 25, 384)
  → Add positional embedding
  → 6 × TransformerBlock(384, 6 heads)
  → CLS output (B, 384)
  → Linear(384, num_classes) → sigmoid

Interpretability:
  The last transformer block returns attention weights.
  CLS→patch attention (averaged over heads) gives a 24-dim vector,
  reshaped to (4, 6) and upsampled for a spatial heatmap.
"""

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
    """
    Shared CNN: (3, 40, 40) patch → embed_dim feature.
    3→64→128→256→embed_dim, each block: Conv+BN+ReLU+MaxPool, final AdaptiveAvgPool.
    """
    def __init__(self, embed_dim=384):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3,   64,  3, padding=1, bias=False), nn.BatchNorm2d(64),  nn.ReLU(),
            nn.MaxPool2d(2),                                                      # 20×20
            nn.Conv2d(64,  128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),                                                      # 10×10
            nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2),                                                      # 5×5
            nn.Conv2d(256, embed_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),                                              # 1×1
            nn.Flatten(),                                                         # embed_dim
        )

    def forward(self, x):   # (B*N, 3, 40, 40) → (B*N, embed_dim)
        return self.net(x)


class TransformerBlock(nn.Module):
    """Standard pre-norm transformer block with optional attention weight return."""
    def __init__(self, embed_dim=384, num_heads=6, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn  = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_dim    = int(embed_dim * mlp_ratio)
        self.mlp   = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim), nn.Dropout(dropout),
        )

    def forward(self, x, return_attn=False):
        normed = self.norm1(x)
        attn_out, attn_weights = self.attn(normed, normed, normed,
                                            need_weights=True,
                                            average_attn_weights=True)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        if return_attn:
            return x, attn_weights   # attn_weights: (B, N+1, N+1)
        return x


class CardNet(nn.Module):
    """
    PatchCNN + Transformer encoder.
    mode='cls'  → (B, C) logits
    mode='attn' → (N,)   CLS→patch attention weights from last block (B must be 1)
    """
    def __init__(self, num_classes, embed_dim=384, num_heads=6, num_blocks=6,
                 rows=PATCH_ROWS, cols=PATCH_COLS):
        super().__init__()
        self.rows   = rows
        self.cols   = cols
        self.N      = rows * cols       # 24
        self.embed  = embed_dim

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
        """(B, 3, H, W) → (B, N, 3, Ph, Pw)"""
        B, C, H, W = x.shape
        Ph = H // self.rows
        Pw = W // self.cols
        p  = x.unfold(2, Ph, Ph).unfold(3, Pw, Pw)  # (B, C, rows, cols, Ph, Pw)
        p  = p.permute(0, 2, 3, 1, 4, 5)            # (B, rows, cols, C, Ph, Pw)
        return p.reshape(B, self.N, C, Ph, Pw)

    def forward(self, x, mode="cls"):
        B = x.shape[0]
        patches = self._patches(x)
        Ph, Pw  = patches.shape[3], patches.shape[4]

        # CNN features per patch
        feats = self.patch_cnn(
            patches.reshape(B * self.N, 3, Ph, Pw)
        ).reshape(B, self.N, self.embed)             # (B, N, D)

        # Prepend CLS + positional embedding
        cls  = self.cls_token.expand(B, -1, -1)     # (B, 1, D)
        seq  = torch.cat([cls, feats], dim=1)        # (B, N+1, D)
        seq  = seq + self.pos_embed

        if mode == "attn":
            for block in self.blocks[:-1]:
                seq = block(seq)
            seq, attn = self.blocks[-1](seq, return_attn=True)
            # attn: (B, N+1, N+1) — CLS row = attn[0, 0, 1:]
            return attn[0, 0, 1:].detach().cpu()    # (N,)

        for block in self.blocks:
            seq = block(seq)
        cls_out = self.norm(seq)[:, 0]               # (B, D)
        return self.head(cls_out)                    # (B, C)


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
    """
    Build (img_path, kind_tag, multi_hot, weight) from real game frames.
    Includes empty player zones (all-zero target).
    """
    raw      = []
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
    """
    Unified dataset for real and synthetic samples.
    Each sample: (img_path, kind_tag, multi_hot, weight)
    """
    def __init__(self, samples):
        self.samples = samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        path, tag, label, _ = self.samples[i]
        img = TFMS(Image.open(path).convert("RGB"))
        # k=0 → single-card zone (center metric), k=1 → multi-card zone
        k = 0 if label.sum().item() <= 1 else 1
        return img, k, label


# ── Training ──────────────────────────────────────────────────────────────────

def train(samples, card_classes, device,
          kinds=None,
          seed=42, epochs=30, batch_size=16, lr=1e-3,
          pos_weight_scale=5.0, player_thr=0.4, center_thr=0.6,
          patience=15, pretrained_path=None, card_freq=None,
          save_path="card_net.pt"):
    """
    Train (or fine-tune) CardNet on a curriculum subset.

    samples         — list of (img_path, kind_tag, multi_hot, weight)
    kinds           — filter to these kind tags; None = use all
    card_freq       — Counter of card frequencies for pos_weight (optional)
    pretrained_path — checkpoint to start from
    """
    num_classes = len(card_classes)
    subset = [s for s in samples if kinds is None or s[1] in kinds]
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

    # per-class pos_weight
    if card_freq:
        max_freq = max(card_freq.values())
        pw = torch.tensor(
            [max_freq / card_freq.get(c, max_freq) * pos_weight_scale
             for c in card_classes],
            dtype=torch.float32, device=device,
        )
    else:
        pw = torch.full((num_classes,), pos_weight_scale, device=device)
    bce   = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history        = {"train_loss": [], "val_loss": [], "center_acc": [], "player_f1": []}
    best           = float("inf")
    patience_count = 0

    for ep in range(1, epochs + 1):
        model.train(); tr_loss = n = 0
        for x, _, labels in train_dl:
            x, labels = x.to(device), labels.to(device)
            loss = bce(model(x), labels)
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item() * x.size(0); n += x.size(0)
        sched.step()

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

        if val_loss < best:
            best = val_loss; patience_count = 0
            torch.save({"model": model.state_dict(), "classes": card_classes,
                        "player_thr": player_thr, "center_thr": center_thr}, save_path)
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"Early stopping at epoch {ep}."); break

    print(f"Best val loss {best:.4f} → {save_path}")
    return history, model


def multitrain(real_samples, synthetic_samples, card_classes, device,
               stages, epochs_list,
               seed=42, batch_size=16, lr=1e-3,
               pos_weight_scale=5.0, player_thr=0.4, center_thr=0.6,
               patience=15, save_path="card_net.pt", card_freq=None):
    """
    Curriculum training across stages.

    Each stage is a tuple: (kinds, use_synthetic, use_real)
      kinds         — kind tags to include (None = all)
      use_synthetic — include synthetic samples
      use_real      — include real training samples

    stages = [
        (["SINGLE"],                               True,  False),  # synthetic single
        (["SINGLE", "SINGLE_NOISE"],               True,  False),  # add noise
        (["SINGLE","SINGLE_NOISE","DOUBLE"],       True,  False),  # add doubles
        (["SINGLE","SINGLE_NOISE","DOUBLE",
          "DOUBLE_NOISE","TRIPLE","QUAD"],          True,  False),  # full synthetic
        (None,                                     False, True),   # real fine-tune
    ]
    epochs_list = [40, 30, 30, 30, 50]
    """
    assert len(stages) == len(epochs_list)

    all_history = []
    pretrained  = None

    for idx, ((kinds, use_synth, use_real), n_epochs) in enumerate(zip(stages, epochs_list)):
        print(f"\n{'='*60}")
        print(f"  Stage {idx+1}/{len(stages)}: kinds={kinds}  "
              f"synth={use_synth}  real={use_real}")
        print(f"{'='*60}")

        pool = []
        if use_synth: pool.extend(synthetic_samples)
        if use_real:  pool.extend(real_samples)

        h, _ = train(
            samples=pool, card_classes=card_classes, device=device,
            kinds=kinds, seed=seed, epochs=n_epochs, batch_size=batch_size,
            lr=lr, pos_weight_scale=pos_weight_scale,
            player_thr=player_thr, center_thr=center_thr,
            patience=patience, pretrained_path=pretrained,
            card_freq=card_freq, save_path=save_path,
        )
        pretrained = save_path
        all_history.append((kinds, use_synth, use_real, h))

    return all_history


def plot_history(all_history):
    """
    Plot loss, center accuracy, player F1 across all training stages.
    Accepts a single history dict or a list of (kinds, use_synth, use_real, h) tuples.
    """
    if isinstance(all_history, dict):
        all_history = [("all", False, True, all_history)]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    offset = 0

    for kinds, use_synth, use_real, h in all_history:
        src   = ("synth" if use_synth else "") + ("+" if use_synth and use_real else "") + \
                ("real" if use_real else "")
        label = f"{kinds}\n[{src}]" if kinds else f"all [{src}]"
        n     = len(h["val_loss"])
        xs    = range(offset, offset + n)
        axes[0].plot(xs, h["val_loss"],   label=label)
        axes[1].plot(xs, h["center_acc"], label=label)
        axes[2].plot(xs, h["player_f1"],  label=label)
        offset += n

    o2 = 0
    for *_, h in all_history[:-1]:
        o2 += len(h["val_loss"])
        for ax in axes: ax.axvline(o2, color="gray", linestyle="--", alpha=0.4)

    axes[0].set_title("Val Loss")
    axes[1].set_title("Center Accuracy"); axes[1].set_ylim(0, 1)
    axes[2].set_title("Player F1");       axes[2].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("epoch"); ax.legend(fontsize=6)
    plt.tight_layout(); plt.show()


# ── Active player detection ───────────────────────────────────────────────────

def detect_active_player(img_cv, zones):
    """
    Classical CV heuristic: counts very dark pixels (< 50) in each
    player zone crop. The zone with the highest count contains the
    dark marker token → that player is active.
    Falls back to 'p1' if nothing found.
    """
    best_zone  = "player1"
    best_count = 0
    H, W = img_cv.shape[:2]

    for i in range(1, 5):
        zone = f"player{i}"
        if zone not in zones: continue
        x, y, w, h = zones[zone]
        crop  = img_cv[max(0,y):min(H,y+h), max(0,x):min(W,x+w)]
        gray  = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        count = int((gray < 50).sum())
        if count > best_count:
            best_count = count
            best_zone  = zone

    return f"p{best_zone[-1]}"


# ── Inference ─────────────────────────────────────────────────────────────────

def predict(image_id, crops_dir, zones, device, checkpoint="card_net.pt",
            player_thr=None, center_thr=None):
    """Run model on all 5 zone crops and display predictions."""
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
            idx   = probs.argmax().item()
            conf  = probs[idx].item()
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
    Visualise CLS→patch attention from the last transformer block.
    The 24 attention weights are reshaped to a 4×6 grid and
    bilinear-upsampled to full image size.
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
        weights = model(                             # (24,)
            TFMS(img_pil).unsqueeze(0).to(device), mode="attn"
        ).numpy()

    w_grid = weights.reshape(PATCH_ROWS, PATCH_COLS).astype(np.float32)
    w_up   = np.array(
        Image.fromarray(w_grid).resize(img_pil.size, Image.BILINEAR)
    )
    w_up   = (w_up - w_up.min()) / (w_up.max() - w_up.min() + 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle(f"Attention heatmap  |  {image_id}  |  {zone}", fontsize=11)
    axes[0].imshow(img_pil);                                            axes[0].set_title("original")
    axes[1].imshow(w_up, cmap="hot");                                   axes[1].set_title(f"CLS→patch attn ({PATCH_ROWS}×{PATCH_COLS})")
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
    Crop test images, run card model + active player detector, write CSV.

    player_detector — callable(image_path_str) → 'p1'|'p2'|'p3'|'p4'|None
                      e.g. token_searching from player.py
                      Falls back to dark-pixel heuristic if None.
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

        # active player — use provided detector or fall back to heuristic
        if player_detector is not None:
            active = player_detector(str(img_path)) or "p1"
        else:
            active = detect_active_player(img_cv, zones)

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
        "image_id", "center_card", "active_player",
        "player_1_cards", "player_2_cards", "player_3_cards", "player_4_cards",
    ])
    df_out.to_csv(output_path, index=False)
    print(f"Saved {len(df_out)} rows → {output_path}")
    print(df_out.head())
    return df_out
