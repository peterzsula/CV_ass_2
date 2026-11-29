"""Grid of test images under every evaluation condition (rows) - one image per class (columns). Saves conditions_grid.jpg.
Uses the same deterministic noise as the evaluation (CIFAR dataset class) and the same occlude_center as eval_occlusion.py.
"""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import train_vit_tiny as T
from eval_occlusion import occlude_center

X, y = T.SPLITS["test"]
idx = [int(np.where(y == c)[0][0]) for c in range(10)]          # first test image of each class
rows = [(f"{v}\nσ={s}" if s else ("color\n(clean)" if v == "color" else "gray"), T.CIFAR(X, y, variant=v, sigma=s), False)
        for v, s in T.EVAL_CONDITIONS]
rows.append(("black box\n10x10 (9.8%)", T.CIFAR(X, y), True))

fig, ax = plt.subplots(len(rows), 10, figsize=(15, 1.6 * len(rows)))
for r, (label, ds, occ) in enumerate(rows):
    for c, i in enumerate(idx):
        x, _ = ds[i]
        if occ: x = occlude_center(x, 0.1)
        ax[r, c].imshow(x.permute(1, 2, 0).numpy(), interpolation="nearest"); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        if r == 0: ax[r, c].set_title(T.CLASSES[c], fontsize=11)
    ax[r, 0].set_ylabel(label, fontsize=10, rotation=0, ha="right", va="center", labelpad=10)
plt.tight_layout()
plt.savefig("conditions_grid.jpg", dpi=150, pil_kwargs={"quality": 95})
print("saved conditions_grid.jpg")
