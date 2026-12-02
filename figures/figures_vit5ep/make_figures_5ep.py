"""Rebuild sec-14 comparison figures with the 5-epoch ViT-Ti/16 runs. Usage: python make_figures_5ep.py <occl_linear%> <occl_full%>"""
import sys, os, pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
occ_lin, occ_full = float(sys.argv[1]), float(sys.argv[2])
rows = [  # approach, variant, arch, clean, occluded, trainable params, train min, epochs, hardware
 ("ResNet-18","scratch (5 ep, 32px)","resnet18_cifar",72.51,51.69,11_173_962,69.12,5,"Mac CPU (8 thr)"),
 ("ResNet-18","external pretrained ckpt (224px)","resnet18_224",93.11,62.13,11_181_642,None,142,"n/a (not trained by us)"),
 ("EfficientNet-B0","ImageNet-1k, linear probe","effnet_b0",80.65,62.50,12_810,3.11,5,"Colab T4"),
 ("EfficientNet-B0","ImageNet-1k, full fine-tune","effnet_b0",96.97,83.20,4_020_358,15.52,8,"Colab T4"),
 ("ViT-Ti/16","IN-21k, linear probe","vit_ti16",92.12,occ_lin,2_314,235.79/60,5,"RTX 3050 laptop"),
 ("ViT-Ti/16","IN-21k, full fine-tune","vit_ti16",97.56,occ_full,5_526_346,625.63/60,5,"RTX 3050 laptop"),
]
df = pd.DataFrame(rows, columns=["Approach","Variant","arch","Clean acc (%)","Occluded acc (%)","Trainable params","Train time (min)","Epochs","Train hardware"])
# params / GFLOPs: hardware-independent, unchanged by epochs -> values computed in notebook sec 14 (FlopCounterMode, 1 MAC = 2 FLOPs)
cost = pd.DataFrame({"Params (M)": {"resnet18_cifar":11.173962,"resnet18_224":11.181642,"effnet_b0":4.020358,"vit_ti16":5.526346},
                     "GFLOPs / img": {"resnet18_cifar":1.11084544,"resnet18_224":3.627132928,"effnet_b0":0.769095104,"vit_ti16":2.50698624},
                     "Input px": {"resnet18_cifar":32,"resnet18_224":224,"effnet_b0":224,"vit_ti16":224}})
df = df.join(cost, on="arch")
df["Drop (pts)"] = df["Occluded acc (%)"] - df["Clean acc (%)"]
df["Retained (%)"] = 100 * df["Occluded acc (%)"] / df["Clean acc (%)"]
cols = ["Approach","Variant","Clean acc (%)","Occluded acc (%)","Drop (pts)","Retained (%)","Params (M)","Trainable params",
        "GFLOPs / img","Input px","Train time (min)","Epochs","Train hardware"]
df[cols].round(2).to_csv(f"{HERE}/comparison_table.csv", index=False)

BLUE, ORANGE = "#257de0", "#f47230"
labels = [f"{a}\n{v}" for a, v in zip(df["Approach"], df["Variant"])]
x, w = np.arange(len(df)), 0.38
fig, ax = plt.subplots(figsize=(12, 5))
b1 = ax.bar(x - w/2, df["Clean acc (%)"], w, color=BLUE, label="Clean")
b2 = ax.bar(x + w/2, df["Occluded acc (%)"], w, color=ORANGE, label="10% centre occlusion")
ax.bar_label(b1, fmt="%.1f", fontsize=8); ax.bar_label(b2, fmt="%.1f", fontsize=8)
ax.set_xticks(x, labels, fontsize=8); ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(0, 105)
ax.set_title("CIFAR-10 test accuracy: clean vs occluded (ViT-Ti/16: 5 epochs)"); ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{HERE}/comparison_accuracy.png", dpi=200); plt.close()

names = {"resnet18_cifar":"ResNet-18\n(32px)","resnet18_224":"ResNet-18\n(224px)","effnet_b0":"EfficientNet-B0\n(224px)","vit_ti16":"ViT-Ti/16\n(224px)"}
cd = cost.rename(index=names)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, col in zip(axs, ["Params (M)", "GFLOPs / img"]):
    bars = ax.bar(cd.index, cd[col].astype(float), color=BLUE, width=0.55)
    ax.bar_label(bars, fmt="%.2f", fontsize=9); ax.set_title(col)
    ax.grid(axis="y", alpha=0.3); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="x", labelsize=9)
plt.suptitle("Model size and inference cost (forward pass, 1 image)")
plt.tight_layout(); plt.savefig(f"{HERE}/comparison_model_size.png", dpi=200); plt.close()
print(df[cols].round(2).to_string())
