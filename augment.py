import math
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter


CARD_W, CARD_H = 350, 540

CSV_COLUMNS = [
    "image_id", "center_card", "active_player",
    "player_1_cards", "player_2_cards", "player_3_cards", "player_4_cards",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse(cell):
    if pd.isna(cell): return []
    s = str(cell).strip()
    return [] if s in ("", "EMPTY") else [t.strip() for t in s.split(";") if t.strip()]


def build_background_pools(df, crops_dir, player_cols):
    """Collect EMPTY player zone crops as backgrounds. Returns (clean, noisy) path lists."""
    clean, noisy = [], []
    crops_dir = Path(crops_dir)
    for _, row in df.iterrows():
        iid = str(row["image_id"])
        for i, col in enumerate(player_cols, 1):
            if not _parse(row[col]):
                p = crops_dir / f"player{i}" / f"{iid}.png"
                if p.exists():
                    (noisy if iid.startswith("L10009") else clean).append(p)
    print(f"Backgrounds — clean: {len(clean)}  noisy: {len(noisy)}")
    return clean, noisy


# ── Card augmentation (applied per card before pasting) ───────────────────────

def _persp_warp(card_pil, strength, rng):
    """Random perspective distortion. Works on RGBA."""
    img    = np.array(card_pil)
    h, w   = img.shape[:2]
    d      = max(1, int(min(w, h) * strength))
    src    = np.float32([[0,0],[w,0],[w,h],[0,h]])
    dst    = np.float32([
        [rng.randint(0,d),   rng.randint(0,d)],
        [w-rng.randint(0,d), rng.randint(0,d)],
        [w-rng.randint(0,d), h-rng.randint(0,d)],
        [rng.randint(0,d),   h-rng.randint(0,d)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return Image.fromarray(cv2.warpPerspective(img, M, (w, h)))


def _color_jitter(card_pil, rng):
    """Brightness/contrast/saturation jitter. Preserves alpha channel."""
    rgb = card_pil.convert("RGB")
    rgb = ImageEnhance.Brightness(rgb).enhance(rng.uniform(0.7, 1.3))
    rgb = ImageEnhance.Contrast(rgb).enhance(rng.uniform(0.8, 1.2))
    rgb = ImageEnhance.Color(rgb).enhance(rng.uniform(0.7, 1.3))
    out = rgb.convert("RGBA")
    out.putalpha(card_pil.split()[3])
    return out


# ── Overlap check ─────────────────────────────────────────────────────────────

def _overlap(b1, b2):
    """intersection / min(area1, area2). Boxes: (x1,y1,x2,y2)."""
    ix1 = max(b1[0],b2[0]); iy1 = max(b1[1],b2[1])
    ix2 = min(b1[2],b2[2]); iy2 = min(b1[3],b2[3])
    if ix2 <= ix1 or iy2 <= iy1: return 0.0
    inter = (ix2-ix1)*(iy2-iy1)
    a1 = (b1[2]-b1[0])*(b1[3]-b1[1]); a2 = (b2[2]-b2[0])*(b2[3]-b2[1])
    return inter / max(1, min(a1, a2))


def _rotated_size(w, h, deg):
    a = abs(math.radians(deg))
    return int(w*abs(math.cos(a)) + h*abs(math.sin(a))) + 2, \
           int(w*abs(math.sin(a)) + h*abs(math.cos(a))) + 2


def _find_pos(bW, bH, cW, cH, placed, max_overlap, max_tries, rng):
    for _ in range(max_tries):
        px = rng.randint(0, max(0, bW-cW))
        py = rng.randint(0, max(0, bH-cH))
        box = (px, py, px+cW, py+cH)
        if all(_overlap(box, b) <= max_overlap for b in placed):
            return px, py, box
    return px, py, (px, py, px+cW, py+cH)


# ── Paste ─────────────────────────────────────────────────────────────────────

def _paste(bg_pil, card_pil, px, py, angle):
    card = card_pil.copy()
    if angle != 0:
        card = card.rotate(angle, expand=True, fillcolor=(0,0,0,0))
    mask   = card.split()[3].filter(ImageFilter.GaussianBlur(1))
    bW, bH = bg_pil.size
    cW, cH = card.size
    px = max(-cW//3, min(px, bW - 2*cW//3))
    py = max(-cH//3, min(py, bH - 2*cH//3))
    result = bg_pil.copy()
    result.paste(card.convert("RGB"), (px, py), mask)
    return result


# ── Generate ──────────────────────────────────────────────────────────────────

def generate_synthetic(cards_dir, output_dir, class_to_idx, card_classes,
                        clean_bg_paths=None, noisy_bg_paths=None,
                        n_per_kind=None, max_angle=10, max_overlap=0.8,
                        max_tries=30, persp_strength=0.07, seed=42):
    """
    Generate synthetic zone images. Card augmentation (perspective warp +
    colour jitter) is applied per card before pasting.
    Writes output_dir/synthetic.csv and output_dir/<kind>/<id>.png
    """
    if n_per_kind is None:
        n_per_kind = {
            "SINGLE": 600, "SINGLE_NOISE": 600,
            "DOUBLE": 400, "DOUBLE_NOISE": 400,
            "TRIPLE": 250, "TRIPLE_NOISE": 250,
            "QUAD":   150,
        }

    clean_bg_paths = list(clean_bg_paths or [])
    noisy_bg_paths = list(noisy_bg_paths or [])
    output_dir     = Path(output_dir)
    cards_dir      = Path(cards_dir)

    # load card images once
    cache = {}
    for p in sorted(cards_dir.glob("*.png")):
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None: continue
        arr = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA if img.shape[2]==4
                           else cv2.COLOR_BGR2RGBA)
        cache[p.stem] = Image.fromarray(arr)

    if not cache:
        print("[warn] no card crops — add cards to crops/cards/"); return

    kind_spec = {
        "SINGLE":       (1, clean_bg_paths),
        "SINGLE_NOISE": (1, noisy_bg_paths),
        "DOUBLE":       (2, clean_bg_paths),
        "DOUBLE_NOISE": (2, noisy_bg_paths),
        "TRIPLE":       (3, clean_bg_paths),
        "TRIPLE_NOISE": (3, noisy_bg_paths),
        "QUAD":         (4, clean_bg_paths),
    }

    rng  = random.Random(seed)
    rows = []

    for kind, (n_cards, bg_pool) in kind_spec.items():
        n = n_per_kind.get(kind, 0)
        if n == 0: continue
        if not bg_pool:
            print(f"  [skip] {kind} — no backgrounds"); continue

        (output_dir / kind).mkdir(parents=True, exist_ok=True)

        for i in range(n):
            bg_cv  = cv2.imread(str(rng.choice(bg_pool)))
            if bg_cv is None: continue
            bg_pil = Image.fromarray(cv2.cvtColor(bg_cv, cv2.COLOR_BGR2RGB))
            bW, bH = bg_pil.size

            chosen    = rng.sample(list(cache), min(n_cards, len(cache)))
            composite = bg_pil
            placed    = []

            for name in chosen:
                # augment card: perspective warp + colour jitter
                card  = _persp_warp(cache[name], persp_strength, rng)
                card  = _color_jitter(card, rng)
                angle = rng.uniform(-max_angle, max_angle) if max_angle else 0
                cW, cH = _rotated_size(CARD_W, CARD_H, angle)
                px, py, box = _find_pos(bW, bH, cW, cH, placed, max_overlap, max_tries, rng)
                placed.append(box)
                composite = _paste(composite, card, px, py, angle)

            img_id = f"{i:05d}"
            composite.save(str(output_dir / kind / f"{img_id}.png"))
            cards_str = ";".join(chosen) if chosen else "EMPTY"
            rows.append({
                "image_id":       f"{kind}/{img_id}",
                "center_card":    "EMPTY",
                "active_player":  "p1",
                "player_1_cards": cards_str,
                "player_2_cards": "EMPTY",
                "player_3_cards": "EMPTY",
                "player_4_cards": "EMPTY",
            })

        print(f"  {kind}: {n} images")

    csv_path = output_dir / "synthetic.csv"
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(csv_path, index=False)
    print(f"\nWrote {len(rows)} rows → {csv_path}")


# ── Load ─────────────────────────────────────────────────────────────────────

def load_synthetic_samples(synthetic_dir, class_to_idx, num_classes, size=None):
    """
    Read synthetic.csv and return (img_path, kind_tag, multi_hot, weight).
    size — if given, randomly sample this many rows from the CSV.
    """
    synthetic_dir = Path(synthetic_dir)
    csv_path      = synthetic_dir / "synthetic.csv"
    if not csv_path.exists():
        print(f"[warn] {csv_path} not found"); return []

    df        = pd.read_csv(csv_path)
    if size is not None and size < len(df):
        df = df.sample(size, random_state=42).reset_index(drop=True)

    card_freq = Counter()
    raw       = []
    for _, row in df.iterrows():
        img_id   = str(row["image_id"])
        kind_tag = img_id.split("/")[0]
        img_path = synthetic_dir / f"{img_id}.png"
        if not img_path.exists(): continue
        cards = _parse(row["player_1_cards"])
        raw.append((img_path, kind_tag, cards))
        for c in cards: card_freq[c] += 1

    samples = []
    for img_path, kind_tag, cards in raw:
        mh = torch.zeros(num_classes, dtype=torch.float32)
        for c in cards:
            if c in class_to_idx: mh[class_to_idx[c]] = 1.0
        w = 1.0 / min((card_freq[c] for c in cards if c in class_to_idx), default=1) \
            if cards else 1.0
        samples.append((img_path, kind_tag, mh, w))

    print(f"Loaded {len(samples)} synthetic samples")
    return samples


# ── Preview ───────────────────────────────────────────────────────────────────

def synthetic_preview(synthetic_dir, n=6):
    """Show n random synthetic images with labels from synthetic.csv."""
    synthetic_dir = Path(synthetic_dir)
    csv_path      = synthetic_dir / "synthetic.csv"
    if not csv_path.exists():
        print("[warn] synthetic.csv not found"); return

    df      = pd.read_csv(csv_path).sample(min(n, len(pd.read_csv(csv_path))), random_state=0)
    fig, axes = plt.subplots(1, len(df), figsize=(4*len(df), 4))
    if len(df) == 1: axes = [axes]

    for ax, (_, row) in zip(axes, df.iterrows()):
        img_p = synthetic_dir / f"{row['image_id']}.png"
        if img_p.exists(): ax.imshow(Image.open(img_p).convert("RGB"))
        ax.set_title(f"{row['image_id'].split('/')[0]}\n{row['player_1_cards']}", fontsize=8)
        ax.axis("off")

    plt.suptitle("Synthetic samples"); plt.tight_layout(); plt.show()
