"""ViT-Ti/16 (ImageNet-21k pretrained) fine-tuning on CIFAR-10. Code copied from CV_assignment_2.ipynb sections 1-8 + 12.
Run: python train_vit_tiny.py --img 224 --mode full --epochs 3 --bs 64 --machine gpu-laptop
"""

# Standard library + numpy/torch/matplotlib only (no torchvision needed for the data part).
import os, sys, json, time, pickle, platform, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

# Path to the extracted CIFAR-10 dataset
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cifar-10-batches-py")

SEED = 0
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

CKPT_DIR = "checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)

MACHINE = "cpu-laptop"  # "cpu-laptop" | "gpu-laptop" | "colab-t4" ...

def seed_everything(s=SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

seed_everything()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Windows + Jupyter: use 0 workers
NUM_WORKERS = 0 

print("Dataset exists:", os.path.isdir(DATA_DIR))
print("device:", dev, "| torch", torch.__version__, "| workers", NUM_WORKERS)


def _unpickle(f):
    with open(f, "rb") as fh:
        return pickle.load(fh, encoding="bytes")

def load_cifar(d=DATA_DIR):
    # Returns official train/test as uint8 (N,3,32,32) + int64 labels, and the class names.
    tr = [_unpickle(f"{d}/data_batch_{i}") for i in range(1, 6)]
    te = _unpickle(f"{d}/test_batch")
    Xtr = np.concatenate([b[b"data"] for b in tr]).reshape(-1, 3, 32, 32)
    ytr = np.concatenate([b[b"labels"] for b in tr]).astype(np.int64)
    Xte = te[b"data"].reshape(-1, 3, 32, 32)
    yte = np.array(te[b"labels"], dtype=np.int64)
    classes = [c.decode() for c in _unpickle(f"{d}/batches.meta")[b"label_names"]]
    return Xtr, ytr, Xte, yte, classes

Xtrain_full, ytrain_full, Xtest, ytest, CLASSES = load_cifar()

def make_split(y, n_val_per_class=500, seed=SEED, path="splits.npz"):
    # Stratified train/val split of the official training set. Saved to disk so every fork uses identical indices.
    if os.path.exists(path):
        s = np.load(path); return s["train"], s["val"]
    rng = np.random.default_rng(seed)
    val = np.concatenate([rng.permutation(np.where(y == c)[0])[:n_val_per_class] for c in range(10)])
    val = np.sort(val); train = np.setdiff1d(np.arange(len(y)), val)
    np.savez(path, train=train, val=val)
    return train, val

idx_tr, idx_va = make_split(ytrain_full)
Xtr, ytr = Xtrain_full[idx_tr], ytrain_full[idx_tr]
Xva, yva = Xtrain_full[idx_va], ytrain_full[idx_va]
assert len(np.intersect1d(idx_tr, idx_va)) == 0          # no leakage train <-> val
print("train", Xtr.shape, "val", Xva.shape, "test", Xtest.shape)
print("per-class counts train/val/test:", np.bincount(ytr), np.bincount(yva), np.bincount(ytest))
print(CLASSES)

GRAY_W = torch.tensor([0.299, 0.587, 0.114]).view(3, 1, 1)

def to_gray(x):                       # x: (3,H,W) or (N,3,H,W) in [0,1]
    g = (x * GRAY_W).sum(dim=-3, keepdim=True)
    return g.expand_as(x).contiguous()

def add_noise(x, sigma, gen=None):
    if sigma <= 0: return x
    n = torch.randn(x.shape, generator=gen) * sigma
    return (x + n).clamp_(0, 1)

NOISE_SEED = 1234

class CIFAR(Dataset):
    # variant: "color" | "gray";  sigma: Gaussian noise std (0 = off);  augment: random crop(pad 4) + h-flip (train only)
    def __init__(self, X, y, variant="color", sigma=0.0, augment=False, deterministic_noise=True):
        self.X = torch.from_numpy(X)             # uint8, kept in memory (~150 MB for train)
        self.y = torch.from_numpy(y)
        self.variant, self.sigma, self.augment = variant, sigma, augment
        self.det = deterministic_noise          # eval: same noise every run; train: fresh noise each time
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        x = self.X[i].float() / 255.
        if self.augment:
            x = F.pad(x, (4, 4, 4, 4), mode="reflect")
            r, c = np.random.randint(0, 9, 2)
            x = x[:, r:r + 32, c:c + 32]
            if np.random.rand() < 0.5: x = x.flip(-1)
        if self.variant == "gray": x = to_gray(x)
        if self.sigma > 0:
            g = torch.Generator().manual_seed(NOISE_SEED * 100_003 + int(i)) if self.det else None
            x = add_noise(x, self.sigma, g)
        return x, self.y[i]

SPLITS = {"train": (Xtr, ytr), "val": (Xva, yva), "test": (Xtest, ytest)}

def _seed_worker(w):
    # torch gives each worker a fresh base seed every epoch -> different numpy augmentations per epoch, still reproducible
    np.random.seed(torch.initial_seed() % 2**32)

def get_loader(split, variant="color", sigma=0.0, batch_size=128, augment=None, shuffle=None):
    X, y = SPLITS[split]
    is_train = split == "train"
    augment = is_train if augment is None else augment
    shuffle = is_train if shuffle is None else shuffle
    ds = CIFAR(X, y, variant, sigma, augment, deterministic_noise=not is_train)
    g = torch.Generator().manual_seed(SEED)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, num_workers=NUM_WORKERS,
                      pin_memory=dev.type == "cuda", drop_last=False,
                      worker_init_fn=_seed_worker)

CIFAR_MEAN = (Xtr / 255.).mean(axis=(0, 2, 3)).tolist()   # from OUR train split only (no val/test leakage)
CIFAR_STD  = (Xtr / 255.).std(axis=(0, 2, 3)).tolist()
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
print("CIFAR mean/std:", np.round(CIFAR_MEAN, 4), np.round(CIFAR_STD, 4))

class Preprocess(nn.Module):
    def __init__(self, stats="cifar", size=32):
        super().__init__()
        m, s = (CIFAR_MEAN, CIFAR_STD) if stats == "cifar" else (IMAGENET_MEAN, IMAGENET_STD)
        self.register_buffer("mean", torch.tensor(m).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(s).view(1, 3, 1, 1))
        self.size = size
    def forward(self, x):                       # x: (N,3,32,32) in [0,1]
        if x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False, antialias=False)
        return (x - self.mean) / self.std

EVAL_CONDITIONS = [("color", 0.0), ("gray", 0.0), ("color", 0.02), ("color", 0.05), ("color", 0.1), ("color", 0.2)]

def show_conditions(n=6, split="test"):
    fig, ax = plt.subplots(len(EVAL_CONDITIONS), n, figsize=(1.6 * n, 1.7 * len(EVAL_CONDITIONS)))
    for r, (v, s) in enumerate(EVAL_CONDITIONS):
        ds = CIFAR(*SPLITS[split], variant=v, sigma=s)
        for c in range(n):
            x, y = ds[c]
            ax[r, c].imshow(x.permute(1, 2, 0).numpy()); ax[r, c].axis("off")
            if r == 0: ax[r, c].set_title(CLASSES[y], fontsize=8)
        ax[r, 0].text(-4, 16, f"{v}\nσ={s}", ha="right", va="center", fontsize=8)
    plt.tight_layout(); plt.show()

# determinism check: eval noise identical across two dataset instances
a = CIFAR(Xtest, ytest, sigma=0.1)[7][0]; b = CIFAR(Xtest, ytest, sigma=0.1)[7][0]
assert torch.equal(a, b)

import psutil
_proc = psutil.Process()

def hardware_info():
    info = {"machine": MACHINE, "platform": platform.platform(), "cpu": platform.processor() or platform.machine(),
            "cpu_threads": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "ram_total_gb": round(psutil.virtual_memory().total / 1e9, 1), "torch": torch.__version__, "device": str(dev)}
    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        info |= {"gpu": p.name, "vram_total_gb": round(p.total_memory / 1e9, 1)}
    return info

def count_params(model):
    return {"params_total": sum(p.numel() for p in model.parameters()),
            "params_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}

class ResourceMeter:
    # Wall time + peak process RAM (sampled at checkpoints via .tick()) + peak VRAM (exact, from CUDA allocator).
    def __enter__(self):
        if dev.type == "cuda": torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        self.peak_ram = _proc.memory_info().rss; self.t0 = time.perf_counter(); return self
    def tick(self): self.peak_ram = max(self.peak_ram, _proc.memory_info().rss)
    def __exit__(self, *a):
        if dev.type == "cuda": torch.cuda.synchronize()
        self.tick(); self.seconds = time.perf_counter() - self.t0
        self.peak_ram_gb = self.peak_ram / 1e9
        self.peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0

def classification_metrics(y_true, y_pred, k=10):
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm); prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return {"accuracy": float(tp.sum() / cm.sum()), "macro_f1": float(f1.mean()),
            "per_class_acc": rec.round(4).tolist(), "confusion": cm.tolist()}

@torch.no_grad()
def predict(model, loader):
    model.eval(); ys, ps = [], []
    with ResourceMeter() as m:
        for x, y in loader:
            ps.append(model(x.to(dev, non_blocking=True)).argmax(1).cpu()); ys.append(y); m.tick()
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return y, p, {"seconds": m.seconds, "img_per_s": len(y) / m.seconds, "peak_ram_gb": m.peak_ram_gb, "peak_vram_gb": m.peak_vram_gb}

def fit(model, opt, epochs, train_loader, val_loader, sched=None, name="model", amp=True):
    # Generic supervised loop. Logs time/epoch, throughput, peak RAM/VRAM, val acc; keeps best-val checkpoint.
    model.to(dev); crit = nn.CrossEntropyLoss()
    use_amp = amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    hist, best = [], -1
    for ep in range(epochs):
        model.train(); tot, correct, loss_sum = 0, 0, 0.0
        with ResourceMeter() as m:
            for x, y in train_loader:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                    out = model(x); loss = crit(out, y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                if sched is not None and getattr(sched, "_per_step", False): sched.step()
                loss_sum += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); tot += len(y); m.tick()
        if sched is not None and not getattr(sched, "_per_step", False): sched.step()
        yv, pv, _ = predict(model, val_loader); va = float((yv == pv).mean())
        rec = {"epoch": ep + 1, "train_loss": loss_sum / tot, "train_acc": correct / tot, "val_acc": va,
               "epoch_seconds": m.seconds, "train_img_per_s": tot / m.seconds,
               "peak_ram_gb": m.peak_ram_gb, "peak_vram_gb": m.peak_vram_gb}
        hist.append(rec); print({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()})
        if va > best: best = va; torch.save(model.state_dict(), f"{CKPT_DIR}/{name}_best.pt")
    return hist

def cpu_latency(model, batch_sizes=(1, 64), reps=20):
    # Inference must run on CPU (assignment) -> report CPU latency for every model, whatever it was trained on.
    m = model.to("cpu").eval(); out = {}
    with torch.no_grad():
        for bs in batch_sizes:
            x = torch.rand(bs, 3, 32, 32); m(x)                       # warm-up
            t = time.perf_counter()
            for _ in range(reps): m(x)
            out[f"cpu_ms_per_batch_bs{bs}"] = (time.perf_counter() - t) / reps * 1e3
    model.to(dev); return out

def run_eval_suite(model, name, train_history=None, batch_size=256, conditions=EVAL_CONDITIONS, split="test"):
    # Evaluates on every test condition and writes one JSON per (model, machine). Same format for everyone -> easy merge.
    model.to(dev)
    res = {"model": name, "hardware": hardware_info(), **count_params(model), "train_history": train_history or [],
           "train_seconds_total": sum(h["epoch_seconds"] for h in (train_history or [])), "eval": {}}
    for v, s in conditions:
        y, p, perf = predict(model, get_loader(split, v, s, batch_size))
        res["eval"][f"{v}_sigma{s}"] = {**classification_metrics(y, p), **perf}
        print(f"{v:5s} σ={s:<4}  acc={res['eval'][f'{v}_sigma{s}']['accuracy']:.4f}")
    res |= cpu_latency(model)
    path = f"{RESULTS_DIR}/{name}_{MACHINE}.json"
    with open(path, "w") as f: json.dump(res, f, indent=1)
    print("saved", path); return res

# ---- ViT building blocks (names match timm's VisionTransformer -> pretrained weights load directly) ----
class PatchEmbed(nn.Module):
    # Paper: flatten each PxP patch, multiply by E (P²·C x D). A Conv2d with kernel = stride = P is exactly that.
    def __init__(self, img_size=32, patch=4, in_ch=3, dim=192):
        super().__init__()
        self.grid = img_size // patch
        self.num_patches = self.grid ** 2
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
    def forward(self, x):                              # (B,C,H,W) -> (B,N,D)
        return self.proj(x).flatten(2).transpose(1, 2)

class Attention(nn.Module):
    # Multi-head self-attention: one Linear produces q,k,v for all heads; softmax(qkᵀ/√d_h)v; output projection.
    def __init__(self, dim, heads, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.heads, self.scale = heads, (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop, self.proj_drop = nn.Dropout(attn_drop), nn.Dropout(proj_drop)
        self.last_attn = None                         # kept for attention-map visualisation (rollout / registers comparison)
    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(-1)
        self.last_attn = attn.detach()
        x = (self.attn_drop(attn) @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj_drop(self.proj(x))

class Mlp(nn.Module):
    # Paper: two layers, GELU, hidden = 4·D.
    def __init__(self, dim, hidden, drop=0.0):
        super().__init__()
        self.fc1, self.act, self.fc2, self.drop = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim), nn.Dropout(drop)
    def forward(self, x): return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))

class DropPath(nn.Module):
    # Stochastic depth (not in the original paper; DeiT recipe). Needed to train ViT from scratch on small data.
    def __init__(self, p=0.0): super().__init__(); self.p = p
    def forward(self, x):
        if not self.training or self.p == 0: return x
        keep = torch.rand(x.shape[0], 1, 1, device=x.device) >= self.p
        return x * keep / (1 - self.p)

class Block(nn.Module):
    # Pre-norm transformer encoder layer: LN before MSA and MLP, residual after each (eq. 2-3).
    def __init__(self, dim, heads, mlp_ratio=4.0, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim, eps=1e-6), Attention(dim, heads, attn_drop, drop)
        self.norm2, self.mlp = nn.LayerNorm(dim, eps=1e-6), Mlp(dim, int(dim * mlp_ratio), drop)
        self.drop_path = DropPath(drop_path)
    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))

class ViT(nn.Module):
    def __init__(self, img_size=32, patch=4, num_classes=10, dim=192, depth=9, heads=3, mlp_ratio=4.0,
                 drop=0.0, attn_drop=0.0, drop_path=0.0, num_registers=0, pool="cls"):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch, 3, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))                      # learnable [class] token
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.patch_embed.num_patches, dim))  # learned 1D pos. emb.
        self.num_registers = num_registers
        # Registers (Darcet et al.): extra learnable tokens, NO positional embedding, discarded at the output.
        self.reg_token = nn.Parameter(torch.zeros(1, num_registers, dim)) if num_registers else None
        self.pos_drop = nn.Dropout(drop)
        dpr = torch.linspace(0, drop_path, depth).tolist()                          # stochastic depth grows with depth
        self.blocks = nn.Sequential(*[Block(dim, heads, mlp_ratio, drop, attn_drop, dpr[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pool = pool
        self.head = nn.Linear(dim, num_classes)
        self._init()

    def _init(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02); nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.reg_token is not None: nn.init.trunc_normal_(self.reg_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
        nn.init.zeros_(self.head.weight)                                            # paper: zero-init head

    def forward_features(self, x):
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1) + self.pos_embed
        if self.reg_token is not None:                                              # [CLS, reg_1..reg_R, patches]
            x = torch.cat([x[:, :1], self.reg_token.expand(len(x), -1, -1), x[:, 1:]], 1)
        return self.norm(self.blocks(self.pos_drop(x)))

    def forward(self, x):
        x = self.forward_features(x)
        x = x[:, 0] if self.pool == "cls" else x[:, 1 + self.num_registers:].mean(1)   # CLS token or GAP over patches
        return self.head(x)

def vit_cifar_scratch(**kw):   # 32x32 input, 4x4 patches -> 8x8 = 64 tokens
    return ViT(img_size=32, patch=4, dim=192, depth=9, heads=3, mlp_ratio=2.0, drop_path=0.1, **kw)

def vit_small_16(img_size=224, **kw):   # ViT-S/16 (DeiT/AugReg "small"): same shapes as timm's vit_small_patch16_224
    return ViT(img_size=img_size, patch=16, dim=384, depth=12, heads=6, mlp_ratio=4.0, **kw)



def vit_preprocess(size=224):
    # Google's AugReg ViT weights expect pixels scaled to [-1, 1] (mean = std = 0.5), not ImageNet mean/std.
    pre = Preprocess("imagenet", size)
    pre.mean.fill_(0.5); pre.std.fill_(0.5)
    return pre

def resize_pos_embed(pe, new_grid, n_prefix=1):
    # pe: (1, n_prefix + g*g, D). Bicubic interpolation of the patch part to new_grid x new_grid (paper sec. 3.2).
    prefix, grid = pe[:, :n_prefix], pe[:, n_prefix:]
    g = int(grid.shape[1] ** 0.5)
    if g == new_grid: return pe
    grid = grid.reshape(1, g, g, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(new_grid, new_grid), mode="bicubic", align_corners=False)
    return torch.cat([prefix, grid.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, -1)], 1)

def load_pretrained_vit(model, timm_name="vit_small_patch16_224.augreg_in21k_ft_in1k", state_dict=None):
    if state_dict is None:
        import timm
        state_dict = timm.create_model(timm_name, pretrained=True).state_dict()
    sd = {k: v for k, v in state_dict.items() if not k.startswith("head.")}     # drop 1000-class head
    sd["pos_embed"] = resize_pos_embed(sd["pos_embed"], model.patch_embed.grid)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # expected missing: head.* (new 10-class head) and reg_token (registers are new if the checkpoint had none)
    assert all(k.startswith("head.") or k == "reg_token" for k in missing), missing
    assert not unexpected, unexpected
    print(f"loaded {timm_name}: new params = {missing}")
    return model

def set_finetune_mode(model, mode="full", last_k=2):
    # "linear": only the head (linear probe) | "last_k": head + final norm + last k blocks | "full": everything
    vit = model[-1] if isinstance(model, nn.Sequential) else model
    for p in vit.parameters(): p.requires_grad = mode == "full"
    if mode != "full":
        for p in list(vit.head.parameters()) + list(vit.norm.parameters()): p.requires_grad = True
        if vit.reg_token is not None: vit.reg_token.requires_grad = True
    if mode == "last_k":
        for b in vit.blocks[-last_k:]:
            for p in b.parameters(): p.requires_grad = True
    print(mode, count_params(model))
    return model

class WarmupCosine(torch.optim.lr_scheduler.LambdaLR):
    _per_step = True                                   # fit() steps it every batch
    def __init__(self, opt, total_steps, warmup_steps):
        f = lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.5 * (1 + np.cos(np.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))
        super().__init__(opt, f)

def vit_optimizer(model, mode="scratch", steps_per_epoch=352, epochs=30, batch_size=128):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    if mode == "scratch":
        # no weight decay on biases, LayerNorm and the learned tokens / position embeddings
        skip = lambda n, p: p.ndim <= 1 or any(t in n for t in ("cls_token", "pos_embed", "reg_token"))
        decay = [p for n, p in named if not skip(n, p)]; no_decay = [p for n, p in named if skip(n, p)]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0.0}], lr=1e-3)
        warm = 5 * steps_per_epoch
    else:
        opt = torch.optim.SGD(params, lr=0.01 * batch_size / 512, momentum=0.9, weight_decay=0.0)
        warm = min(500, steps_per_epoch)
    return opt, WarmupCosine(opt, epochs * steps_per_epoch, warm)


def vit_tiny_16(img_size=224, **kw):   # ViT-Ti/16: same shapes as timm's vit_tiny_patch16_224
    return ViT(img_size=img_size, patch=16, dim=192, depth=12, heads=3, mlp_ratio=4.0, **kw)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--mode", default="full", choices=["linear", "last_k", "full"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--machine", default=MACHINE)
    ap.add_argument("--max_train", type=int, default=0, help="use only N training images (0 = all), for quick timing runs")
    ap.add_argument("--weights", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    ap.add_argument("--lr", type=float, default=None, help="override the SGD fine-tune base lr (default: 0.01*bs/512)")
    a = ap.parse_args()
    MACHINE = a.machine
    print(hardware_info())
    name = f"vit_ti16_in21k_{a.mode}_{a.img}" + (f"_lr{a.lr:g}" if a.lr is not None else "") + (f"_sub{a.max_train}" if a.max_train else "")
    train_loader, val_loader = get_loader("train", batch_size=a.bs), get_loader("val", batch_size=a.bs)
    if a.max_train:
        from torch.utils.data import Subset
        train_loader = DataLoader(Subset(train_loader.dataset, range(a.max_train)), batch_size=a.bs, shuffle=True, num_workers=NUM_WORKERS)
    model = nn.Sequential(vit_preprocess(a.img), load_pretrained_vit(vit_tiny_16(img_size=a.img), a.weights))
    set_finetune_mode(model, a.mode)
    opt, sched = vit_optimizer(model, "finetune", len(train_loader), a.epochs, a.bs)
    if a.lr is not None:   # set base lr on every group, then rebuild the scheduler so it uses the new base
        for g in opt.param_groups: g["lr"] = g["initial_lr"] = a.lr
        sched = WarmupCosine(opt, a.epochs * len(train_loader), min(500, len(train_loader)))
        print("lr override:", a.lr)
    hist = fit(model, opt, a.epochs, train_loader, val_loader, sched=sched, name=name)
    model.load_state_dict(torch.load(f"{CKPT_DIR}/{name}_best.pt", map_location=dev))
    run_eval_suite(model, name, hist, batch_size=a.bs)
