"""
Data pipeline for UNO card detection via binary HSV masks.

Pipeline
--------
1. save_zone_crops   raw BGR zone crops (used as backgrounds for synth data).
2. generate_data     raw images -> 20 binary masks per image + m_labels.csv.
3. generate_synthetic BGR card paste on BGR crops -> HSV mask -> binary PNGs.

Naming convention for backgrounds
---------------------------------
The training set contains two visual regimes:
    * "clean"  — uniform white tablecloth
    * "noisy"  — patterned tablecloth (red leaves, green palms, etc.)
The patterned frames have image_ids starting with "0009" by default;
override via the `noisy_prefixes` argument to switch.

n_per_kind keys
---------------
SINGLE / DOUBLE / TRIPLE              -> clean backgrounds
SINGLE_NOISE / DOUBLE_NOISE / TRIPLE_NOISE -> noisy backgrounds

Public API
----------
crop_image           one frame -> 20 binary masks (5 zones x 4 colours)
save_zone_crops      raw BGR zone crops for the training set
generate_data        full training set -> labelled binary masks + m_labels.csv
generate_synthetic   paste real cards on real BGR crops, mask the composite
preview_masking      side-by-side colour composite + original crop
preview_data         random real binary masks with labels
preview_synthetic    random synthetic binary masks with labels
"""

import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Constants ─────────────────────────────────────────────────────────────────

COLOR_RANGES = {
    "r": [((0, 160, 230), (5, 255, 255)),
          ((175, 175, 210), (180, 255, 255))],
    "b": [((95, 80, 80),  (120, 255, 255))],
    "g": [((45, 80, 140), (70,  255, 255))],
    "y": [((20, 135, 220), (30, 255, 255))],
}

# BGR colours used to visualise each channel in the colour composite.
COLOR_BGR = {
    "r": (0,   0,   255),
    "b": (255, 0,   0),
    "g": (0,   255, 0),
    "y": (0,   255, 255),
}

ZONES = {
    "player1": (1000, 1774, 2000, 888),
    "player2": (3112,  331,  888, 2000),
    "player3": (1000,    0, 2000,  888),
    "player4": (   0,  331,  888, 2000),
    "center":  (1000,  887, 2000,  888),
}

ROTATE = {
    "player2": cv2.ROTATE_90_CLOCKWISE,
    "player4": cv2.ROTATE_90_COUNTERCLOCKWISE,
}

COLORS = list(COLOR_RANGES.keys())   # ["r", "b", "g", "y"]

# Image-ID prefixes that correspond to noisy (patterned) backgrounds.
DEFAULT_NOISY_PREFIXES = ("0009",)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _hsv_mask(bgr_crop, color):
    """Return a 0/255 binary mask isolating `color` on a BGR crop."""
    hsv  = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in COLOR_RANGES[color]:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def _color_composite(masks_by_color):
    """
    Build a colour BGR image from a dict {color: binary_mask}.
    Each channel is rendered in its own BGR colour on a black background.
    """
    h, w = next(iter(masks_by_color.values())).shape
    out  = np.zeros((h, w, 3), dtype=np.uint8)
    for color, mask in masks_by_color.items():
        out[mask > 0] = COLOR_BGR[color]
    return out


def _parse_labels(cell):
    """Parse a CSV cell of card labels: '5;wild' -> ['5', 'wild']."""
    if pd.isna(cell):
        return []
    s = str(cell).strip()
    return [] if s in ("", "EMPTY") else [t.strip() for t in s.split(";") if t.strip()]


def _zone_crop(bgr_img, zone):
    """Crop and optionally rotate one zone from the full BGR frame."""
    x, y, w, h = ZONES[zone]
    H, W       = bgr_img.shape[:2]
    crop       = bgr_img[max(0, y):min(H, y + h), max(0, x):min(W, x + w)]
    if zone in ROTATE and crop.size:
        crop = cv2.rotate(crop, ROTATE[zone])
    return crop


def _is_noisy(image_id, noisy_prefixes):
    """True if the given image_id matches any noisy prefix."""
    s = str(image_id)
    return any(s.startswith(p) for p in noisy_prefixes)


def _strip_color_prefix(card_name):
    """'r_5' -> '5', 'wild' -> 'wild', 'draw_4' -> 'draw_4'."""
    if card_name in ("wild", "draw_4"):
        return card_name
    parts = card_name.split("_", 1)
    return parts[1] if len(parts) == 2 else card_name


# ── crop_image: one frame -> 20 binary masks ─────────────────────────────────

def crop_image(img_path):
    """
    Crop a single game frame into 5 zones x 4 colour binary masks = 20 masks.

    Returns
    -------
    dict {"{color}_{zone}": np.ndarray (H, W) uint8 binary mask}
         e.g. "g_player1", "y_center".  {} if the image cannot be read.
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return {}

    masks = {}
    for zone in ZONES:
        crop = _zone_crop(img, zone)
        if crop.size == 0:
            continue
        for color in COLORS:
            masks[f"{color}_{zone}"] = _hsv_mask(crop, color)
    return masks


# ── save_zone_crops: raw BGR zone crops -------------------------------------

def save_zone_crops(train_folder, out_folder, train_csv_path,
                    noisy_prefixes=DEFAULT_NOISY_PREFIXES):
    """
    Save BGR zone crops (NO masking) for every training image.

    Used as backgrounds for synthetic data generation: real cards are pasted
    on these BGR crops, then the result is HSV-masked. This way the
    synthetic distribution inherits the same masking artefacts (background
    leakage, morphology closure on borders, ...) as the real data.

    Writes:
        <out_folder>/<image_id>_<zone>.png       (BGR PNG)
        <out_folder>/crops.csv                   filename | image_id | zone | cards | noisy
    """
    train_folder = Path(train_folder)
    out_folder   = Path(out_folder)
    out_folder.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(train_csv_path)
    zone_col = {
        "center":  "center_card",
        "player1": "player_1_cards",
        "player2": "player_2_cards",
        "player3": "player_3_cards",
        "player4": "player_4_cards",
    }

    records = []
    for _, row in df.iterrows():
        iid      = str(row["image_id"])
        img_path = train_folder / f"{iid}.jpg"
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        noisy = _is_noisy(iid, noisy_prefixes)
        for zone, col in zone_col.items():
            crop = _zone_crop(img, zone)
            if crop.size == 0:
                continue
            fname = f"{iid}_{zone}.png"
            cv2.imwrite(str(out_folder / fname), crop)
            records.append({
                "filename": fname,
                "image_id": iid,
                "zone":     zone,
                "cards":    str(row[col]) if not pd.isna(row[col]) else "EMPTY",
                "noisy":    int(noisy),
            })

    pd.DataFrame(records).to_csv(out_folder / "crops.csv", index=False)
    n_noisy = sum(r["noisy"] for r in records)
    print(f"Saved {len(records)} BGR zone crops -> {out_folder} "
          f"({n_noisy} noisy, {len(records) - n_noisy} clean)")

# ── generate_synthetic: BGR paste then mask ──────────────────────────────────

def generate_synthetic(cards_folder, crops_folder, crops_df, out_folder,
                       n_per_kind, balance=True):
    """
    Build synthetic samples by pasting BGR card images onto BGR zone crops,
    THEN applying HSV masking on the composite.

    Each generated sample produces 4 binary masks (one per colour channel)
    saved as `synth_{kind}_{i}_{color}.png`. The labelling is the same as
    real data: per-channel `m_label` with coloured-card types on their own
    channel, wild / draw_4 on every channel.

    Parameters
    ----------
    cards_folder : folder of BGR card images (r_5.png, wild.png, ...).
    crops_folder : folder of BGR zone crops (from save_zone_crops).
    crops_df     : DataFrame loaded from crops.csv (must have 'noisy' column).
    out_folder   : where masks + synthetic.csv are written.
    n_per_kind   : dict, e.g.
                   {"SINGLE": 1000, "SINGLE_NOISE": 500,
                    "DOUBLE": 600, "DOUBLE_NOISE": 300,
                    "TRIPLE": 300, "TRIPLE_NOISE": 150}
                   Plain keys use clean backgrounds, _NOISE keys use noisy ones.
    balance      : sample card types inversely proportional to real frequency.
    """
    cards_folder = Path(cards_folder)
    crops_folder = Path(crops_folder)
    out_folder   = Path(out_folder)
    out_folder.mkdir(parents=True, exist_ok=True)

    # 1. Load BGR card images ------------------------------------------------
    cards = {}                          # name -> BGR image
    for p in sorted(cards_folder.glob("*.*")):
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        img = cv2.imread(str(p))
        if img is not None:
            cards[p.stem] = img         # "r_5", "wild", ...
    if not cards:
        print("[Warning] No card images found - aborting.")
        return
    print(f"Loaded {len(cards)} card images")

    # 2. Background pools by (count, noisy) ---------------------------------
    # Keys are tuples (n_existing_cards, is_noisy).
    bg_pools = {(c, n): [] for c in (0, 1, 2) for n in (False, True)}
    for _, row in crops_df.iterrows():
        lbl      = str(row["cards"])
        existing = [] if lbl == "EMPTY" else lbl.split(";")
        c        = len(existing)
        noisy    = bool(int(row["noisy"]))
        if c in (0, 1, 2):
            bg_pools[(c, noisy)].append((crops_folder / row["filename"], existing))

    for key, pool in bg_pools.items():
        if not pool:
            print(f"[Warning] Background pool {key} is empty.")

    # 3. Inverse-frequency sampling weights ---------------------------------
    if balance:
        type_counts = Counter()
        for _, row in crops_df.iterrows():
            lbl = str(row["cards"])
            if lbl == "EMPTY":
                continue
            for full in lbl.split(";"):
                type_counts[_strip_color_prefix(full)] += 1

        max_c   = max(type_counts.values()) if type_counts else 1
        weights = {t: max_c / (type_counts[t] + 1) for t in type_counts}

        card_names, card_weights = [], []
        for cn in cards:
            t = _strip_color_prefix(cn)
            card_names.append(cn)
            card_weights.append(weights.get(t, 1.0))
        total = sum(card_weights)
        card_weights = [w / total for w in card_weights]
    else:
        card_names, card_weights = list(cards.keys()), None

    # 4. Generation loop ----------------------------------------------------
    TARGET = {
        "SINGLE":       (1, False), "SINGLE_NOISE": (1, True),
        "DOUBLE":       (2, False), "DOUBLE_NOISE": (2, True),
        "TRIPLE":       (3, False), "TRIPLE_NOISE": (3, True),
    }

    records, card_counts, kind_counts = [], Counter(), Counter()

    for kind, n in n_per_kind.items():
        if kind.upper() not in TARGET:
            print(f"[Warning] Unknown kind '{kind}' - skipping.")
            continue
        target, noisy = TARGET[kind.upper()]
        source        = target - 1                  # existing-card count

        pool = bg_pools[(source, noisy)]
        if not pool:
            # Fallback to the other noise regime if the requested pool is empty.
            alt = bg_pools[(source, not noisy)]
            if not alt:
                print(f"[Warning] No backgrounds available for {kind} - skipping.")
                continue
            print(f"[Info] {kind}: falling back to "
                  f"{'noisy' if not noisy else 'clean'} backgrounds.")
            pool = alt

        kind_counts[kind] += n

        for i in range(n):
            bg_path, existing = random.choice(pool)
            bg     = cv2.imread(str(bg_path)).copy()
            chosen = existing.copy()

            # Pick & paste a real BGR card onto the BGR background.
            cn = (random.choices(card_names, weights=card_weights, k=1)[0]
                  if card_weights else random.choice(card_names))
            card    = cards[cn]
            cH, cW  = card.shape[:2]
            if cH >= bg.shape[0] or cW >= bg.shape[1]:
                scale = min(bg.shape[0] / cH, bg.shape[1] / cW) * 0.9
                card  = cv2.resize(card, (int(cW * scale), int(cH * scale)))
                cH, cW = card.shape[:2]
            px = random.randint(0, bg.shape[1] - cW)
            py = random.randint(0, bg.shape[0] - cH)
            bg[py:py + cH, px:px + cW] = card

            chosen.append(cn)          # store full card name with colour prefix
            card_counts[cn] += 1

            # Mask the composite with the same pipeline as real data.
            stem = f"synth_{kind}_{i}"
            for color in COLORS:
                mask = _hsv_mask(bg, color)
                cv2.imwrite(str(out_folder / f"{stem}_{color}.png"), mask)

                # Per-channel label
                color_labels = []
                for full in chosen:
                    if full.startswith(f"{color}_"):
                        color_labels.append(full.split("_", 1)[1])
                    elif full in ("wild", "draw_4"):
                        color_labels.append(full)
                records.append({
                    "filename": f"{stem}_{color}.png",
                    "kind":     kind,
                    "color":    color,
                    "m_label":  ";".join(color_labels) if color_labels else "EMPTY",
                })

    pd.DataFrame(records).to_csv(out_folder / "synthetic.csv", index=False)
    print(f"Generated {len(records)} synthetic masks -> {out_folder}")


# ── Preview helpers ───────────────────────────────────────────────────────────

def preview_masking(img_path, zones=None):
    """
    Show, for each zone of a single full game frame:
        left  -> colour composite of the 4 channel masks
        right -> the original (cropped) BGR zone
    """
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[Warning] Cannot read {img_path}")
        return

    if zones is None:
        zones = list(ZONES.keys())

    fig, axes = plt.subplots(len(zones), 2, figsize=(10, 3 * len(zones)))
    if len(zones) == 1:
        axes = [axes]

    for row, zone in zip(axes, zones):
        crop = _zone_crop(img, zone)
        if crop.size == 0:
            continue
        masks     = {c: _hsv_mask(crop, c) for c in COLORS}
        composite = _color_composite(masks)

        row[0].imshow(cv2.cvtColor(composite, cv2.COLOR_BGR2RGB))
        row[0].set_title(f"masked: {zone}")
        row[0].axis("off")

        row[1].imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        row[1].set_title(f"original: {zone}")
        row[1].axis("off")

    plt.suptitle(f"HSV colour masking - {Path(img_path).name}")
    plt.tight_layout()
    plt.show()


def preview_data(csv_path, img_dir, n=4):
    """Show `n` random real binary masks with their label."""
    df = pd.read_csv(csv_path)
    df = df.sample(min(n, len(df)))
    img_dir = Path(img_dir)

    fig, axes = plt.subplots(1, len(df), figsize=(4 * len(df), 4))
    if len(df) == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, df.iterrows()):
        img = cv2.imread(str(img_dir / row["filename"]), cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray")
        ax.set_title(f"{row.get('color','?')}_{row.get('zone','?')}\n{row['m_label']}",
                     fontsize=8)
        ax.axis("off")
    plt.suptitle("Real binary masks")
    plt.tight_layout()
    plt.show()


def preview_synthetic(csv_path, img_dir, n=4):
    """Show `n` random synthetic masks with their labels."""
    df = pd.read_csv(csv_path)
    df = df.sample(min(n, len(df)))
    img_dir = Path(img_dir)

    fig, axes = plt.subplots(1, len(df), figsize=(4 * len(df), 4))
    if len(df) == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, df.iterrows()):
        img = cv2.imread(str(img_dir / row["filename"]), cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray")
        title = f"{row.get('kind','?')} / {row.get('color','?')}\n{row['m_label']}"
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    plt.suptitle("Synthetic binary masks")
    plt.tight_layout()
    plt.show()