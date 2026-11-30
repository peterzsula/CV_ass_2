"""Occlusion test (eval only): a black square in the centre covering ~10% of the image area, applied to the 32x32
CIFAR-10 test images in [0,1] before upscaling/normalisation. Evaluates the saved best checkpoints of the ViT-Ti/16
linear probe and full fine-tune.
Run: python eval_occlusion.py --machine gpu-laptop
"""
import argparse, json, math
import numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import train_vit_tiny as T

def occlude_center(x, frac=0.1):
    # x: (N,3,H,W) or (3,H,W) in [0,1]. Sets a centred square of ~frac of the area to 0 (black) on all channels.
    H, W = x.shape[-2:]; side = round(H * math.sqrt(frac))
    r, c = (H - side) // 2, (W - side) // 2
    x = x.clone(); x[..., r:r + side, c:c + side] = 0.0
    return x

@torch.no_grad()
def predict_tf(model, loader, tf=None):
    model.eval(); ys, ps = [], []
    for x, y in loader:
        if tf is not None: x = tf(x)
        ps.append(model(x.to(T.dev)).argmax(1).cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.10)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--machine", default="gpu-laptop")
    a = ap.parse_args(); T.MACHINE = a.machine
    MODELS = {"linear_probe": "vit_ti16_in21k_linear_224", "full_finetune": "vit_ti16_in21k_full_224"}
    side = round(32 * math.sqrt(a.frac))
    print(f"occluder: {side}x{side} px centred on 32x32 = {side*side/1024:.1%} of the area")

    loader = T.get_loader("test", batch_size=a.bs, shuffle=False)
    occ = lambda x: occlude_center(x, a.frac)
    out = {"occluder_px": side, "occluded_area_frac": side * side / 1024, "hardware": T.hardware_info(), "models": {}}
    preds = {}
    for key, name in MODELS.items():
        model = nn.Sequential(T.vit_preprocess(a.img), T.vit_tiny_16(img_size=a.img))
        model.load_state_dict(torch.load(f"{T.CKPT_DIR}/{name}_best.pt", map_location=T.dev)); model.to(T.dev)
        y, p_clean = predict_tf(model, loader)
        _, p_occ = predict_tf(model, loader, occ)
        mc, mo = T.classification_metrics(y, p_clean), T.classification_metrics(y, p_occ)
        drop = np.array(mc["per_class_acc"]) - np.array(mo["per_class_acc"])
        top3 = [{"class": T.CLASSES[i], "clean": mc["per_class_acc"][i], "occluded": mo["per_class_acc"][i], "drop": round(float(drop[i]), 4)}
                for i in np.argsort(-drop)[:3]]
        out["models"][key] = {"checkpoint": f"{name}_best.pt", "clean": mc, "occluded": mo,
                              "per_class_drop": dict(zip(T.CLASSES, drop.round(4).tolist())), "top3_drop": top3}
        preds[key] = p_occ
        print(f"{key:14s} clean acc={mc['accuracy']:.4f} f1={mc['macro_f1']:.4f} | occluded acc={mo['accuracy']:.4f} f1={mo['macro_f1']:.4f}")
        print("   per-class drop:", {c: round(float(d), 3) for c, d in zip(T.CLASSES, drop)})
        print("   top-3 drop:", [(t["class"], t["clean"], t["occluded"]) for t in top3])

    path = f"{T.RESULTS_DIR}/occlusion_vit_ti16_{a.machine}.json"
    with open(path, "w") as f: json.dump(out, f, indent=1)
    print("saved", path)

    X, yte = T.SPLITS["test"]
    imgs = occlude_center(torch.from_numpy(X[:8]).float() / 255., a.frac)
    fig, ax = plt.subplots(1, 8, figsize=(14, 2.6))
    for c in range(8):
        ax[c].imshow(imgs[c].permute(1, 2, 0).numpy()); ax[c].axis("off")
        ax[c].set_title(f"true: {T.CLASSES[yte[c]]}\nlinear: {T.CLASSES[preds['linear_probe'][c]]}\nfull: {T.CLASSES[preds['full_finetune'][c]]}", fontsize=8)
    plt.tight_layout(); plt.savefig("occlusion_examples.png", dpi=130); print("saved occlusion_examples.png")
