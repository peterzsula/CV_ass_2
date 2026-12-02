"""Per-model ViT-Ti/16 (5 ep) figures. Usage: python make_vit_figures_5ep.py <results_dir>"""
import sys, os, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Circle
R = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]
occ = json.load(open(f"{R}/occlusion_vit_ti16_gpu-laptop.json"))["models"]
COND = [("color_sigma0.0","clean"),("gray_sigma0.0","gray"),("color_sigma0.02","noise σ=.02"),("color_sigma0.05","noise σ=.05"),
        ("color_sigma0.1","noise σ=.1"),("color_sigma0.2","noise σ=.2"),("occluded","occluded 10%")]
BLUE, ORANGE = "#257de0", "#f47230"
res = {}
for mode, okey in [("linear","linear_probe"),("full","full_finetune")]:
    d = json.load(open(f"{R}/vit_ti16_in21k_{mode}_224_gpu-laptop.json")); d["eval"]["occluded"] = occ[okey]["occluded"]; res[mode] = d
# robustness: both modes side by side
x, w = np.arange(len(COND)), 0.38
fig, ax = plt.subplots(figsize=(10, 5))
for i, (mode, col, lab) in enumerate([("linear", ORANGE, "linear probe"), ("full", BLUE, "full fine-tune")]):
    b = ax.bar(x + (i - .5) * w, [100 * res[mode]["eval"][k]["accuracy"] for k, _ in COND], w, color=col, label=lab)
    ax.bar_label(b, fmt="%.1f", fontsize=7)
ax.set_xticks(x, [n for _, n in COND], fontsize=9); ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(0, 115)
ax.set_title("ViT-Ti/16 (IN-21k, 5 epochs): robustness"); ax.legend(loc="upper right", ncol=2, frameon=False)
ax.grid(axis="y", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{HERE}/vit_ti16_5ep_robustness.png", dpi=200); plt.close()
# per-class clean vs occluded, per mode
for mode in res:
    fig, ax = plt.subplots(figsize=(10, 5)); x = np.arange(10)
    for i, (k, col, lab) in enumerate([("color_sigma0.0", BLUE, "clean"), ("occluded", ORANGE, "occluded 10%")]):
        b = ax.bar(x + (i - .5) * w, 100 * np.array(res[mode]["eval"][k]["per_class_acc"]), w, color=col, label=lab)
        ax.bar_label(b, fmt="%.0f", fontsize=7)
    ax.set_xticks(x, CLASSES, rotation=30, ha="right"); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 115)
    ax.set_title(f"ViT-Ti/16 {mode} ({'linear probe' if mode=='linear' else 'full fine-tune'}), 5 ep: per-class accuracy")
    ax.legend(loc="upper right", ncol=2, frameon=False); ax.grid(axis="y", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(f"{HERE}/vit_ti16_5ep_{mode}_per_class.png", dpi=200); plt.close()
    # confusion (clean + occluded), red circle on largest off-diagonal
    for k, tag in [("color_sigma0.0", "clean"), ("occluded", "occluded")]:
        cm = np.array(res[mode]["eval"][k]["confusion"]); off = cm.copy(); np.fill_diagonal(off, -1)
        r, c = np.unravel_index(off.argmax(), off.shape)
        fig, ax = plt.subplots(figsize=(8, 7)); ax.imshow(cm, cmap="Blues")
        for i in range(10):
            for j in range(10): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.add_patch(Circle((c, r), 0.48, fill=False, ec="red", lw=2))
        ax.set_xticks(range(10), CLASSES, rotation=45, ha="right"); ax.set_yticks(range(10), CLASSES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"ViT-Ti/16 {mode}, 5 ep, {tag}: largest confusion {CLASSES[r]}→{CLASSES[c]} ({cm[r, c]})")
        plt.tight_layout(); plt.savefig(f"{HERE}/vit_ti16_5ep_{mode}_confusion_{tag}.png", dpi=200); plt.close()
# training curves: accuracy and loss, separate, 8x5
for metric, keys, yl in [("accuracy", ["train_acc", "val_acc"], "Accuracy (%)"), ("loss", ["train_loss"], "Train loss")]:
    fig, ax = plt.subplots(figsize=(8, 5))
    for mode, col in [("linear", ORANGE), ("full", BLUE)]:
        h = res[mode]["train_history"]; ep = [e["epoch"] for e in h]
        for k in keys:
            v = [e[k] * (100 if metric == "accuracy" else 1) for e in h]
            ax.plot(ep, v, marker="o", color=col, ls="-" if k != "train_acc" else "--", label=f"{mode} {k.replace('_', ' ')}")
    ax.set_xlabel("Epoch"); ax.set_ylabel(yl); ax.set_xticks(range(1, 6)); ax.legend(frameon=False)
    ax.set_title(f"ViT-Ti/16 (5 epochs): {metric}"); ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(f"{HERE}/vit_ti16_5ep_training_{metric}.png", dpi=200); plt.close()
print("done")
