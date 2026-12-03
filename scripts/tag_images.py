"""Read off what each downloaded image shows, using CLIP zero-shot classification.

For every image, CLIP compares it with the eight theme descriptions in
src/simulate.py (a romantic couple, an action scene, ...). The softmax over those
similarities becomes the image's trait profile, which sums to 1. Only these numbers
leave this script; they are saved to data/derived/image_traits.csv, which is small
and committed, so the analysis reruns without the copyrighted images.

    python scripts/tag_images.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.simulate import THEMES  # noqa: E402

MANIFEST = ROOT / "data" / "raw" / "images" / "manifest.csv"
OUT = ROOT / "data" / "derived" / "image_traits.csv"
MODEL, WEIGHTS = "ViT-B-32", "laion2b_s34b_b79k"


@torch.no_grad()
def main():
    man = pd.read_csv(MANIFEST)
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=WEIGHTS)
    tok = open_clip.get_tokenizer(MODEL)
    model.eval()

    text = model.encode_text(tok([p for p, _ in THEMES.values()]))
    text = text / text.norm(dim=-1, keepdim=True)

    sims = []
    for start in range(0, len(man), 64):
        batch = man.iloc[start:start + 64]
        imgs = torch.stack([preprocess(Image.open(ROOT / p).convert("RGB")) for p in batch.path])
        f = model.encode_image(imgs)
        f = f / f.norm(dim=-1, keepdim=True)
        sims.append((f @ text.T).numpy())
        print(f"{min(start + 64, len(man))}/{len(man)}")
    sims = np.vstack(sims)

    # CLIP's own temperature (x100) gives near one-hot profiles; images usually mix themes.
    logits = 100.0 * sims
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)

    out = man.drop(columns=["path"]).copy()
    for j, name in enumerate(THEMES):
        out[name] = probs[:, j].round(4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"saved {OUT}")
    print(out[list(THEMES)].idxmax(axis=1).value_counts())


if __name__ == "__main__":
    main()
