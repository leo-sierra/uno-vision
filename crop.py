import random
from collections import Counter
from pathlib import Path
import numpy as np

import cv2
import matplotlib.pyplot as plt

import random as _random
from PIL import Image as _Image, ImageEnhance as _ImageEnhance, ImageOps as _ImageOps

# ── Card locations: {filename_stem: [(card_name, x, y, w, h), ...]} ──────────
CARD_LOCATIONS = {
    "L1000765": [
        # row 1: 3s
        ("y_3", 1262, 659,  370, 505), ("r_3", 1694, 662,  367, 528),
        ("b_3", 2128, 657,  361, 535), ("g_3", 2551, 646,  364, 563),
        # row 2: 2s
        ("y_2", 1288, 1304, 360, 502), ("r_2", 1713, 1305, 363, 503),
        ("b_2", 2136, 1290, 359, 516), ("g_2", 2554, 1274, 364, 508),
        # row 3: 1s
        ("y_1", 1303, 1903, 362, 490), ("r_1", 1732, 1900, 364, 503),
        ("b_1", 2176, 1887, 358, 511), ("g_1", 2587, 1879, 358, 498),
    ],
    "L1000766": [
        # row 1: 6s
        ("y_6", 1510, 658,  391, 505), ("r_6", 1974, 651,  376, 569),
        ("b_6", 2464, 630,  375, 520), ("g_6", 2931, 577,  366, 552),
        # row 2: 5s
        ("y_5", 1560, 1280, 384, 586), ("r_5", 2013, 1294, 368, 514),
        ("b_5", 2487, 1293, 364, 538), ("g_5", 2959, 1280, 406, 576),
        # row 3: 4s
        ("y_4", 1622, 1880, 427, 551), ("r_4", 2036, 1892, 378, 554),
        ("b_4", 2524, 1883, 383, 576), ("g_4", 3009, 1909, 360, 513),
    ],
    "L1000767": [
        # row 1: 9s
        ("y_9", 1732, 694,  381, 518), ("r_9", 2233, 639,  368, 503),
        ("b_9", 2750, 691,  401, 541), ("g_9", 3267, 632,  379, 505),
        # left column
        ("draw_4", 1139, 911, 359, 517),
        # row 2: 8s
        ("y_8", 1801, 1352, 362, 418), ("r_8", 2252, 1333, 360, 518),
        ("b_8", 2714, 1344, 371, 558), ("g_8", 3226, 1324, 363, 521),
        # left column
        ("wild",   1209, 1777, 389, 559),
        # row 3: 7s
        ("y_7", 1868, 1986, 357, 500), ("r_7", 2323, 1953, 382, 524),
        ("b_7", 2747, 1951, 395, 564), ("g_7", 3253, 1927, 365, 503),
    ],
    "L1000768": [
        # row 1: reverse  ← APPROXIMATE, adjust if off
        ("y_reverse", 1250, 600,  370, 530), ("r_reverse", 1720, 560,  370, 530),
        ("b_reverse", 2190, 560,  370, 530), ("g_reverse", 2660, 560,  370, 530),
        # row 2: skip
        ("y_skip",    1250, 1200, 370, 530), ("r_skip",    1720, 1200, 370, 530),
        ("b_skip",    2190, 1200, 370, 530), ("g_skip",    2660, 1200, 370, 530),
        # bottom left: draw_2
        ("y_draw_2",  400,  1820, 370, 530), ("b_draw_2",  870,  1820, 370, 530),
        ("r_draw_2",  1340, 1820, 370, 530), ("g_draw_2",  1810, 1820, 370, 530),
        # bottom right: 0s
        ("y_0",       2280, 1820, 370, 530), ("r_0",       2750, 1820, 370, 530),
        ("b_0",       3220, 1820, 370, 530), ("g_0",       3690, 1820, 370, 530),
    ],
}


def _augment(img):
    """Return 10 augmented PIL images from one input."""
    variants = []

    def jitter(im, bright=1.0, contrast=1.0, sat=1.0):
        im = _ImageEnhance.Brightness(im).enhance(bright)
        im = _ImageEnhance.Contrast(im).enhance(contrast)
        im = _ImageEnhance.Color(im).enhance(sat)
        return im

    variants.append(img.transpose(_Image.FLIP_LEFT_RIGHT))            # 0 hflip
    variants.append(img.transpose(_Image.FLIP_TOP_BOTTOM))            # 1 vflip
    variants.append(img.rotate(15,  expand=True))                     # 2 +15°
    variants.append(img.rotate(-15, expand=True))                     # 3 -15°
    variants.append(img.rotate(90,  expand=True))                     # 4 90°
    variants.append(_ImageOps.grayscale(img).convert("RGB"))          # 5 grey
    variants.append(jitter(img, bright=1.4))                          # 6 bright
    variants.append(jitter(img, bright=0.6))                          # 7 dark
    variants.append(jitter(img, contrast=1.5))                        # 8 high contrast
    variants.append(jitter(img, sat=0.0))                             # 9 desaturate

    return variants


def crop_cards(raw_cards_dir, crops_dir, card_locations=CARD_LOCATIONS, augment_count=10):
    """
    Crop individual cards from reference images and save:
      crops/cards/<card_name>_original.png
      crops/cards/<card_name>_0.png ... _9.png
    """
    out = Path(crops_dir) / "cards"
    out.mkdir(parents=True, exist_ok=True)

    for filename, cards in card_locations.items():
        for ext in (".jpg", ".png"):
            p = Path(raw_cards_dir) / f"{filename}{ext}"
            if p.exists(): break
        else:
            print(f"[skip] {filename} not found in {raw_cards_dir}"); continue

        img_cv = cv2.imread(str(p))
        H, W   = img_cv.shape[:2]

        for card_name, x, y, w, h in cards:
            crop_cv = img_cv[max(0,y):min(H,y+h), max(0,x):min(W,x+w)]
            if crop_cv.size == 0:
                print(f"[warn] empty crop for {card_name}"); continue

            # save original
            cv2.imwrite(str(out / f"{card_name}_original.png"), crop_cv)

            # augment in PIL
            crop_pil = _Image.fromarray(cv2.cvtColor(crop_cv, cv2.COLOR_BGR2RGB))
            for i, aug in enumerate(_augment(crop_pil)):
                aug_bgr = cv2.cvtColor(np.array(aug), cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out / f"{card_name}_{i}.png"), aug_bgr)

    total = len(list(out.glob("*.png")))
    print(f"Done — {total} images saved to {out}")


def crop_data(df, raw_dir, crops_dir, zones, rotate):
    """Crop all 5 zones from every frame and save to crops_dir/<zone>/<image_id>.png"""
    for zone in zones:
        (crops_dir / zone).mkdir(parents=True, exist_ok=True)

    counts = Counter()
    for image_id in df["image_id"].astype(str):
        for ext in (".jpg", ".png", ".jpeg"):
            p = raw_dir / f"{image_id}{ext}"
            if p.exists(): break
        else:
            print(f"[skip] {image_id}"); continue

        img = cv2.imread(str(p))
        if img is None: continue
        H, W = img.shape[:2]

        for zone, (x, y, w, h) in zones.items():
            crop = img[max(0,y):min(H,y+h), max(0,x):min(W,x+w)]
            if crop.size == 0: continue
            if zone in rotate:
                crop = cv2.rotate(crop, rotate[zone])
            cv2.imwrite(str(crops_dir / zone / f"{image_id}.png"), crop)
            counts[zone] += 1

    print("Crops per zone:", dict(counts))
    return counts


def crop_preview(df, raw_dir, crops_dir, zones, rotate, image_id=None):
    """Show zone boxes on a full frame + the 5 resulting crops side by side."""
    if image_id is None:
        image_id = str(random.choice(df["image_id"].tolist()))

    for ext in (".jpg", ".png"):
        p = raw_dir / f"{image_id}{ext}"
        if p.exists(): break

    img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 6, figsize=(20, 4))
    fig.suptitle(f"Preview: {image_id}", fontsize=12)

    # full frame with boxes
    vis = img.copy()
    colors = dict(player1=(0,255,0), player2=(255,0,0), player3=(0,0,255),
                  player4=(0,255,255), center=(255,0,255))
    for name, (x, y, w, h) in zones.items():
        c = colors[name]
        cv2.rectangle(vis, (x,y), (x+w,y+h), c, 6)
        cv2.putText(vis, name, (x+10,y+50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, c, 3)
    axes[0].imshow(vis); axes[0].set_title("full frame"); axes[0].axis("off")

    for ax, zone in zip(axes[1:], zones):
        crop_p = crops_dir / zone / f"{image_id}.png"
        if crop_p.exists():
            ax.imshow(cv2.cvtColor(cv2.imread(str(crop_p)), cv2.COLOR_BGR2RGB))
        rot = " (rotated)" if zone in rotate else ""
        ax.set_title(f"{zone}{rot}"); ax.axis("off")

    plt.tight_layout(); plt.show()
