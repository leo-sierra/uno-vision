import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from PIL import Image


def crop_data(df, raw_dir, crops_dir, zones, rotate):
    """Crop 5 fixed zones from every game frame. Saves to crops_dir/<zone>/<id>.png"""
    for zone in zones:
        (crops_dir / zone).mkdir(parents=True, exist_ok=True)

    counts = Counter()
    for image_id in df["image_id"].astype(str):
        for ext in (".jpg", ".png", ".jpeg"):
            p = raw_dir / f"{image_id}{ext}"
            if p.exists(): break
        else:
            continue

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


def crop_preview(df, raw_dir, crops_dir, zones, rotate, image_id=None):
    """Show zone boxes on a full frame + 5 crops."""
    if image_id is None:
        image_id = str(random.choice(df["image_id"].tolist()))

    for ext in (".jpg", ".png"):
        p = raw_dir / f"{image_id}{ext}"
        if p.exists(): break

    img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 6, figsize=(22, 4))
    fig.suptitle(f"Zone preview: {image_id}")

    vis    = img.copy()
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
        ax.set_title(zone + (" (rot)" if zone in rotate else ""))
        ax.axis("off")

    plt.tight_layout(); plt.show()


def cards_preview(crops_dir, n=8):
    """Show n random card crops from crops_dir/cards/."""
    cards_dir  = Path(crops_dir) / "cards"
    candidates = sorted(cards_dir.glob("*.png"))
    if not candidates:
        print(f"[warn] no card crops in {cards_dir}"); return

    chosen = random.sample(candidates, min(n, len(candidates)))
    fig, axes = plt.subplots(1, len(chosen), figsize=(2.5 * len(chosen), 4))
    if len(chosen) == 1: axes = [axes]

    for ax, p in zip(axes, chosen):
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img.shape[2] == 4: img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        else:                  img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img); ax.set_title(p.stem, fontsize=7); ax.axis("off")

    plt.suptitle(f"Card crops — {len(candidates)} total")
    plt.tight_layout(); plt.show()
