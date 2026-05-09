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


# ── Model ─────────────────────────────────────────────────────────────────────

class CardNet(nn.Module):
    """
    Shared backbone → two heads:

      center_head — trained with CrossEntropy on single-card zones.
                    Outputs a single winning class (softmax / argmax).

      player_head — trained with Focal BCE on multi-card and empty zones.
                    Outputs independent per-class probabilities (sigmoid).

    Inference routing (per zone):
      center zone          → center_head argmax  (always single card)
      player zone, n=0     → EMPTY               (player_head fired nothing)
      player zone, n=1     → center_head argmax  (sharper single-card id)
      player zone, n>1     → player_head labels  (multi-label)
    """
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
        self.pool        = nn.AdaptiveAvgPool2d(1)
        self.center_head = nn.Linear(256, num_classes)   # CE  — single card
        self.player_head = nn.Linear(256, num_classes)   # focal BCE — multi-label

    def forward(self, x):
        feat = self.pool(self.backbone(x)).flatten(1)    # (B, 256)
        return self.center_head(feat), self.player_head(feat)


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
        iid   = str(row["image_id"])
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
        # k=0 → single card  → routed to center_head (CE)
        # k=1 → empty or multi → routed to player_head (focal BCE)
        k = 0 if label.sum().item() == 1 else 1
        return img, k, label


# ── Threshold search (player_head only) ──────────────────────────────────────

def find_best_threshold(model, val_dl, device, candidates=None):
    """Sweep thresholds on player_head outputs for multi-card val zones."""
    if candidates is None:
        candidates = [round(t, 2) for t in torch.arange(0.1, 0.9, 0.02).tolist()]

    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for x, kind, labels in val_dl:
            _, logits_p = model(x.to(device))
            probs = torch.sigmoid(logits_p).cpu()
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

    print(f"  Best player threshold: {best_thr:.2f}  (val F1={best_f1:.3f})")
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

    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "center_acc": [], "player_f1": []}
    best    = float("inf")
    pat     = 0

    for ep in range(1, epochs + 1):
        # ── train ─────────────────────────────────────────────────────────────
        model.train(); tr = n = 0
        for x, kind, labels in train_dl:
            x, kind, labels = x.to(device), kind.to(device), labels.to(device)
            logits_c, logits_p = model(x)

            loss = torch.zeros(1, device=device)

            # single-card zones → CrossEntropy on center_head
            mc = kind == 0
            if mc.any():
                loss = loss + F.cross_entropy(logits_c[mc], labels[mc].argmax(1), label_smoothing=0.1)

            # multi-card / empty zones → Focal BCE on player_head
            mp = kind == 1

            if mp.any():
                logits = logits_p[mp]
                targets = labels[mp]

                # ASL parameters
                gamma_neg = 4
                gamma_pos = 0
                margin    = 0.05

                p   = torch.sigmoid(logits)
                # shift the negative probability — discards easy negatives entirely
                p_neg = (p - margin).clamp(min=0)
                
                # asymmetric focusing
                pt_pos = targets * p
                pt_neg = (1 - targets) * (1 - p_neg)
                
                loss_pos = targets * torch.log(p.clamp(min=1e-8))
                loss_neg = (1 - targets) * torch.log((1 - p_neg).clamp(min=1e-8))
                
                # asymmetric weighting
                w_pos = (1 - p).pow(gamma_pos)        # gamma_pos=0 → no down-weighting of positives
                w_neg = p_neg.pow(gamma_neg)           # gamma_neg=4 → strong suppression of easy negatives
                
                loss_asl = -(w_pos * loss_pos + w_neg * loss_neg).sum() / targets.sum().clamp(min=1)
                loss     = loss + loss_asl

            opt.zero_grad(); loss.backward(); opt.step()
            tr += loss.item() * x.size(0); n += x.size(0)
        sched.step()

        # ── val ───────────────────────────────────────────────────────────────
        model.eval(); vl = vn = 0
        c_ok = c_n = p_tp = p_fp = p_fn = 0
        with torch.no_grad():
            for x, kind, labels in val_dl:
                x, kind, labels = x.to(device), kind.to(device), labels.to(device)
                logits_c, logits_p = model(x)

                # val loss (same structure as train)
                batch_loss = torch.zeros(1, device=device)
                mc = kind == 0
                if mc.any():
                    batch_loss = batch_loss + F.cross_entropy(
                        logits_c[mc], labels[mc].argmax(1))
                mp = kind == 1
                if mp.any():
                    p    = torch.sigmoid(logits_p[mp])
                    bce_ = F.binary_cross_entropy_with_logits(
                        logits_p[mp], labels[mp], reduction="none")
                    pt   = labels[mp]*p + (1-labels[mp])*(1-p)
                    batch_loss = batch_loss + \
                        ((1-pt).pow(2)*bce_).sum() / labels[mp].sum().clamp(min=1)
                vl += batch_loss.item(); vn += 1

                # center accuracy (center_head argmax on single-card zones)
                if mc.any():
                    c_ok += (logits_c[mc].argmax(1) == labels[mc].argmax(1)).sum().item()
                    c_n  += mc.sum().item()

                # player F1 (player_head at fixed 0.4 during training)
                if mp.any():
                    pp    = (torch.sigmoid(logits_p[mp]) >= 0.4).float()
                    yt    = labels[mp]
                    p_tp += ((pp==1)&(yt==1)).sum().item()
                    p_fp += ((pp==1)&(yt==0)).sum().item()
                    p_fn += ((pp==0)&(yt==1)).sum().item()

        val_loss = vl / max(1, vn)
        c_acc    = c_ok / max(1, c_n)
        prec     = p_tp / max(1, p_tp+p_fp)
        rec      = p_tp / max(1, p_tp+p_fn)
        f1       = 2*prec*rec / max(1e-9, prec+rec)

        history["train_loss"].append(tr / max(1, n))
        history["val_loss"].append(val_loss)
        history["center_acc"].append(c_acc)
        history["player_f1"].append(f1)

        print(f"  ep {ep:03d} | loss {val_loss:.3f} | "
              f"center_acc {c_acc:.3f} | player_F1 {f1:.3f} | pat {pat}/{patience}")

        if val_loss < best:
            best = val_loss; pat = 0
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
        print(f"Stage {idx+1}/{len(stages)}  kinds={kinds}  "
              f"synth={use_synth}  real={use_real}")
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
        print(f"  Log → {log_path}")


# ── Plotting ──────────────────────────────────────────────────────────────────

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
        n     = len(h["val_loss"])
        color = colors[(stage["stage"]-1) % len(colors)]
        src   = ("S" if stage["use_synthetic"] else "") + \
                ("+" if stage["use_synthetic"] and stage["use_real"] else "") + \
                ("R" if stage["use_real"] else "")
        kinds = stage["kinds"]
        label = f"S{stage['stage']} {'all' if kinds is None else str(kinds)[:20]} [{src}]"
        xs    = range(offset, offset+n)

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

def _predict_zone(logits_c, logits_p, zone, classes, player_thr):
    """
    Apply head-routing logic for a single zone.
    Returns a label string: a card name, semicolon-separated names, or 'EMPTY'.
    """
    if zone == "center":
        # center always uses center_head argmax
        return classes[logits_c.argmax().item()]

    # player zones: use player_head to count detections
    probs_p = torch.sigmoid(logits_p)
    n       = (probs_p >= player_thr).sum().item()

    if n == 0:
        return "EMPTY"
    elif n == 1:
        # single detection → center_head gives sharper identity
        return classes[logits_c.argmax().item()]
    else:
        # multiple cards → player_head multi-label
        return ";".join(classes[i] for i in range(len(classes))
                        if probs_p[i] >= player_thr)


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
            lc, lp = model(TFMS(img_pil).unsqueeze(0).to(device))

        label = _predict_zone(lc[0].cpu(), lp[0].cpu(), zone, classes, player_thr)
        ax.imshow(np.array(img_pil)); ax.axis("off")
        ax.set_title(f"{zone}\n{label}", fontsize=9)

    plt.tight_layout(); plt.show()


# ── GradCAM ───────────────────────────────────────────────────────────────────

def show_heatmap(image_id, zone, crops_dir, device, checkpoint="card_net.pt",
                 head="auto"):
    """
    GradCAM on the last conv activation.

    head — 'center' : backprop through center_head argmax
           'player' : backprop through player_head max activation
           'auto'   : center_head for center zone, player_head otherwise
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

    saved = {}
    def fwd(m, i, o):
        saved["act"] = o; o.retain_grad()
    handle = model.backbone[-1].register_forward_hook(fwd)

    lc, lp = model(img_t)

    use_center = (head == "center") or (head == "auto" and zone == "center")
    if use_center:
        pred_idx = lc[0].argmax().item()
        model.zero_grad(); lc[0, pred_idx].backward()
        pred_name = f"center_head: {classes[pred_idx]}"
    else:
        pred_idx = lp[0].argmax().item()
        model.zero_grad(); lp[0, pred_idx].backward()
        pred_name = f"player_head: {classes[pred_idx]}"

    handle.remove()

    act = saved["act"].squeeze(0)
    grd = saved["act"].grad.squeeze(0)
    w   = grd.mean(dim=(1,2))
    cam = F.relu((w[:,None,None] * act).sum(0)).detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    w_up = np.array(Image.fromarray(cam.astype(np.float32))
                    .resize(img_pil.size, Image.BILINEAR))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle(f"GradCAM  |  {image_id}  |  {zone}  |  {pred_name}")
    axes[0].imshow(img_pil);                                             axes[0].set_title("original")
    axes[1].imshow(w_up, cmap="hot");                                    axes[1].set_title("GradCAM")
    axes[2].imshow(img_pil); axes[2].imshow(w_up, cmap="hot", alpha=0.5); axes[2].set_title("overlay")
    for ax in axes: ax.axis("off")
    plt.tight_layout(); plt.show()
    print(f"Predicted: {pred_name}")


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

        preds_c, preds_p = {}, {}
        for zone in zones:
            p = crops_dir / zone / f"{image_id}.png"
            if not p.exists(): continue
            with torch.no_grad():
                lc, lp = model(TFMS(Image.open(p).convert("RGB")).unsqueeze(0).to(device))
                preds_c[zone] = lc[0].cpu()
                preds_p[zone] = lp[0].cpu()

        center_card = _predict_zone(
            preds_c.get("center", torch.zeros(len(classes))),
            preds_p.get("center", torch.zeros(len(classes))),
            "center", classes, player_thr,
        )

        player_cards = []
        for i in range(1, 5):
            z = f"player{i}"
            if z not in preds_c:
                player_cards.append("EMPTY"); continue
            player_cards.append(
                _predict_zone(preds_c[z], preds_p[z], z, classes, player_thr)
            )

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
