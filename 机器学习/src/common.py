"""公共模块：数据读取、GPU 数据增强、模型定义、TTA 推理。"""
import os
import math
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("NUCLEUS_DATA_DIR", os.path.join(ROOT, "data"))
OUT_DIR = os.environ.get("NUCLEUS_OUT_DIR", os.path.join(ROOT, "outputs"))
CACHE = os.environ.get("NUCLEUS_CACHE", os.path.join(OUT_DIR, "cache.npz"))
os.environ.setdefault("TORCH_HOME", os.path.join(OUT_DIR, "torch_home"))  # 预训练权重放在项目里
os.environ.setdefault("HF_HOME", os.path.join(OUT_DIR, "hf_home"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
CLASSES = ["class_1", "class_2", "class_3", "class_4"]
IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


# ----------------------------------------------------------------------------- 数据
def read_image(path, size=32):
    im = Image.open(path).convert("RGB")
    if im.size != (size, size):
        im = im.resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def load_dataset(data_dir=DATA_DIR, cache=CACHE):
    """返回 X (N,32,32,3) uint8, y (N,) int64, names (N,) str。第一次运行会缓存成 npz。"""
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=False)
        return d["X"], d["y"], d["names"]
    X, y, names = [], [], []
    for ci, c in enumerate(CLASSES):
        folder = os.path.join(data_dir, c)
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith(IMG_EXTS):
                X.append(read_image(os.path.join(folder, f)))
                y.append(ci)
                names.append(f"{c}/{f}")
    X, y, names = np.stack(X), np.array(y, dtype=np.int64), np.array(names)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, X=X, y=y, names=names)
    return X, y, names


def get_folds(y, n_folds=5, seed=42):
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


# 数据集 RGB 均值/方差（在全量数据上统计）
MEAN = torch.tensor([0.6045, 0.4417, 0.6180]).view(1, 3, 1, 1)
STD = torch.tensor([0.2145, 0.2146, 0.1830]).view(1, 3, 1, 1)


def to_input(xb_uint8):
    """(B,H,W,3) uint8 GPU tensor -> (B,3,H,W) float [0,1]"""
    return xb_uint8.permute(0, 3, 1, 2).float().div_(255.0)


def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


# ----------------------------------------------------------------------------- 增强（全部在 GPU 上做，很快）
def d4_random(x):
    """随机翻转 + 随机 90° 旋转（二面体群 D4 的 8 种变换）。"""
    B = x.shape[0]
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    k = torch.randint(0, 4, (B,), device=x.device)
    out = x.clone()
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            out[m] = torch.rot90(x[m], r, (2, 3))
    return out


def affine_random(x, max_deg=30.0, scale=(0.9, 1.1), max_shift=0.08):
    B = x.shape[0]
    dev = x.device
    ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(max_deg)
    s = torch.empty(B, device=dev).uniform_(*scale)
    tx = (torch.rand(B, device=dev) * 2 - 1) * max_shift * 2
    ty = (torch.rand(B, device=dev) * 2 - 1) * max_shift * 2
    cos, sin = torch.cos(ang) / s, torch.sin(ang) / s
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def color_random(x, bright=0.1, contrast=0.1, sat=0.1, gain=0.05):
    """模拟 H&E 染色深浅差异：亮度/对比度/饱和度/通道增益。"""
    B = x.shape[0]
    dev = x.device
    def u(a, shape=(B, 1, 1, 1)):
        return 1 + (torch.rand(shape, device=dev) * 2 - 1) * a
    x = x * u(bright)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * u(contrast) + m
    g = x.mean(dim=1, keepdim=True)
    x = (x - g) * u(sat) + g
    x = x * u(gain, (B, 3, 1, 1))
    return x.clamp_(0, 1)


# Ruifrok & Johnston (2001) 标准 H&E 染色光密度矩阵（每行 L2 单位化）
_HE_M = np.array([[0.650, 0.704, 0.286],
                  [0.072, 0.990, 0.105],
                  [0.268, 0.570, 0.776]], dtype=np.float32)
_HE_M = _HE_M / np.linalg.norm(_HE_M, axis=1, keepdims=True)
_HE_INV = np.linalg.inv(_HE_M).astype(np.float32)
HE_M = torch.from_numpy(_HE_M)
HE_INV = torch.from_numpy(_HE_INV)


def he_stain_random(x, alpha_jit=0.18, beta_jit=0.05):
    """Beer-Lambert 光学密度空间的 H&E 专业染色扰动：分别扰动苏木精(H)/伊红(E)/残差通道浓度。"""
    B, _, H, W = x.shape
    dev = x.device
    M = HE_M.to(dev)       # (3, 3) rows = H, E, D
    Minv = HE_INV.to(dev)  # (3, 3)
    od = -torch.log10(x.clamp_min(1.0 / 255.0))                      # (B, 3, H, W)
    # 投影到 [H, E, D] 浓度空间: C = OD @ M^{-1}
    c = torch.einsum("bchw,ck->bkhw", od, Minv)
    alpha = 1.0 + (torch.rand(B, 3, 1, 1, device=dev) * 2 - 1) * alpha_jit
    beta = (torch.rand(B, 3, 1, 1, device=dev) * 2 - 1) * beta_jit
    c = c * alpha + beta
    od_new = torch.einsum("bkhw,kc->bchw", c, M).clamp_min(0.0)
    return torch.pow(10.0, -od_new).clamp_(0.0, 1.0)


def augment(x, level):
    """level: 0=无增强, 1=翻转+旋转90°, 2=再加仿射+颜色扰动, 3=更强RGB扰动+轻模糊, 4=H&E光密度染色增强+仿射+轻模糊"""
    if level >= 1:
        x = d4_random(x)
    if level == 2:
        x = affine_random(x)
        x = color_random(x)
    elif level == 3:
        x = affine_random(x, max_deg=35.0, scale=(0.9, 1.1), max_shift=0.07)
        x = color_random(x, bright=0.14, contrast=0.14, sat=0.14, gain=0.08)
        m = (torch.rand(x.shape[0], device=x.device) < 0.15)[:, None, None, None]
        if m.any():
            blur = F.avg_pool2d(x, 3, stride=1, padding=1)
            x = torch.where(m, 0.5 * x + 0.5 * blur, x)
    elif level >= 4:
        x = affine_random(x, max_deg=35.0, scale=(0.9, 1.1), max_shift=0.07)
        x = he_stain_random(x, alpha_jit=0.18, beta_jit=0.05)
        x = color_random(x, bright=0.06, contrast=0.06, sat=0.06, gain=0.02)
        m = (torch.rand(x.shape[0], device=x.device) < 0.15)[:, None, None, None]
        if m.any():
            blur = F.avg_pool2d(x, 3, stride=1, padding=1)
            x = torch.where(m, 0.5 * x + 0.5 * blur, x)
    return x


# ----------------------------------------------------------------------------- 模型
class SimpleCNN(nn.Module):
    """Baseline：4 个卷积块的简单 CNN。"""
    def __init__(self, nc=4):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.features = nn.Sequential(block(3, 32), nn.MaxPool2d(2), block(32, 64), nn.MaxPool2d(2),
                                      block(64, 128), nn.MaxPool2d(2), block(128, 256),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, nc))

    def forward(self, x):
        return self.fc(self.features(x))


def resnet18_small(nc=4):
    """ResNet18 适配 32x32：首层 3x3 stride1，去掉 maxpool。"""
    m = torchvision.models.resnet18(num_classes=nc)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m


class _WBlock(nn.Module):
    def __init__(self, i, o, stride, drop):
        super().__init__()
        self.bn1, self.conv1 = nn.BatchNorm2d(i), nn.Conv2d(i, o, 3, stride, 1, bias=False)
        self.bn2, self.conv2 = nn.BatchNorm2d(o), nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.drop = drop
        self.short = None if (i == o and stride == 1) else nn.Conv2d(i, o, 1, stride, bias=False)

    def forward(self, x):
        o = F.relu(self.bn1(x))
        y = self.conv1(o)
        y = F.relu(self.bn2(y))
        if self.drop > 0:
            y = F.dropout(y, self.drop, self.training)
        y = self.conv2(y)
        return y + (x if self.short is None else self.short(o))


class WideResNet(nn.Module):
    """WRN-depth-width，32x32 小图分类的经典强模型。"""
    def __init__(self, depth=16, width=8, nc=4, drop=0.1):
        super().__init__()
        n = (depth - 4) // 6
        ch = [16, 16 * width, 32 * width, 64 * width]
        self.conv = nn.Conv2d(3, ch[0], 3, 1, 1, bias=False)
        layers, i = [], ch[0]
        for g, stride in zip(range(3), (1, 2, 2)):
            for b in range(n):
                layers.append(_WBlock(i, ch[g + 1], stride if b == 0 else 1, drop))
                i = ch[g + 1]
        self.blocks = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(i)
        self.fc = nn.Linear(i, nc)

    def forward(self, x):
        x = self.blocks(self.conv(x))
        x = F.adaptive_avg_pool2d(F.relu(self.bn(x)), 1).flatten(1)
        return self.fc(x)


HF_REPOS = {
    "phikon": "owkin/phikon",
    "phikon_v2": "owkin/phikon-v2",
    "convnextv2_base": "facebook/convnextv2-base-22k-224",
    "convnextv2_large": "facebook/convnextv2-large-22k-224",
}

TIMM_SPECS = {
    "kaiko_vitb8": ("hf-hub:1aurent/vit_base_patch8_224.kaiko_ai_towards_large_pathology_fms", [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], True),
    "kaiko_vitl14": ("hf-hub:1aurent/vit_large_patch14_reg4_224.kaiko_ai_towards_large_pathology_fms", [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], True),
    "lunit_vits8": ("hf-hub:1aurent/vit_small_patch8_224.lunit_dino", [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], True),
    "caformer_s36": ("caformer_s36.sail_in22k_ft_in1k", [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], False),
    "caformer_b36": ("caformer_b36.sail_in22k_ft_in1k", [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], False),
    "eva02_large": ("eva02_large_patch14_448.mim_m38m_ft_in22k_in1k", [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711], True),
}

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class TimmClassifier(nn.Module):
    """timm 预训练模型（Kaiko ViT-B/8 & ViT-L/14、Lunit ViT-S/8、CAFormer-S36），推理时全离线可加载。"""
    def __init__(self, spec, nc=4, img_size=128, pretrained=True, drop_path=0.0):
        super().__init__()
        import timm
        repo, mean, std, is_vit = spec
        self.img_size, self.is_vit = img_size, is_vit
        kw = {"pretrained": pretrained, "num_classes": 0, "drop_path_rate": drop_path}
        if is_vit:
            kw["dynamic_img_size"] = True
        prev_off = os.environ.get("HF_HUB_OFFLINE")
        try:
            if not pretrained:
                os.environ["HF_HUB_OFFLINE"] = "1"
            self.backbone = timm.create_model(repo, **kw)
        except Exception:
            if prev_off is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_off
            self.backbone = timm.create_model(repo, **kw)
        finally:
            if prev_off is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_off
        dim = self.backbone.num_features * (2 if is_vit else 1)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, nc))
        self.register_buffer("ds_mean", MEAN.clone(), persistent=False)
        self.register_buffer("ds_std", STD.clone(), persistent=False)
        self.register_buffer("tm_mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("tm_std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        x = (x * self.ds_std + self.ds_mean - self.tm_mean) / self.tm_std
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bicubic", align_corners=False)
        if self.is_vit:
            h = self.backbone.forward_features(x)
            n_pre = getattr(self.backbone, "num_prefix_tokens", 1)
            feat = torch.cat([h[:, 0], h[:, n_pre:].mean(dim=1)], dim=-1)
        else:
            feat = self.backbone(x)
        return self.head(feat)


class HFClassifier(nn.Module):
    """HuggingFace 预训练模型（Phikon / Phikon-v2 / ConvNeXtV2-22K），全离线可加载。"""
    def __init__(self, repo, nc=4, img_size=224, pretrained=True, drop_path=0.0):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        self.repo, self.img_size = repo, img_size
        try:
            cfg = AutoConfig.from_pretrained(repo, local_files_only=True)
        except Exception:
            cfg = AutoConfig.from_pretrained(repo)
        if drop_path > 0 and hasattr(cfg, "drop_path_rate"):
            cfg.drop_path_rate = drop_path
        if pretrained:
            try:
                self.backbone = AutoModel.from_pretrained(repo, config=cfg, local_files_only=True)
            except Exception:
                self.backbone = AutoModel.from_pretrained(repo, config=cfg)
        else:
            self.backbone = AutoModel.from_config(cfg)
        mtype = getattr(cfg, "model_type", "")
        self.is_vit = mtype in ("vit", "dinov2", "dinov2_with_registers")
        if self.is_vit:
            dim = cfg.hidden_size * 2  # 拼接 [CLS] 与 patch token 均值
        else:
            dim = cfg.hidden_sizes[-1] if hasattr(cfg, "hidden_sizes") else cfg.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, nc))
        self.register_buffer("ds_mean", MEAN.clone(), persistent=False)
        self.register_buffer("ds_std", STD.clone(), persistent=False)
        self.register_buffer("im_mean", IMNET_MEAN.clone(), persistent=False)
        self.register_buffer("im_std", IMNET_STD.clone(), persistent=False)

    def forward(self, x):
        # x 已做数据集归一化，转回 ImageNet 归一化以匹配病理/IN22K 预训练分布
        x = (x * self.ds_std + self.ds_mean - self.im_mean) / self.im_std
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bicubic", align_corners=False)
        if self.is_vit:
            out = self.backbone(pixel_values=x, interpolate_pos_encoding=True)
            h = out.last_hidden_state
            feat = torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=-1)
        else:
            out = self.backbone(pixel_values=x)
            feat = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state.mean((2, 3))
        return self.head(feat)


class Upsampled(nn.Module):
    """ImageNet 预训练模型：先把 32x32 放大到 img_size 再送进网络。"""
    def __init__(self, backbone, img_size):
        super().__init__()
        self.backbone, self.img_size = backbone, img_size

    def forward(self, x):
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        return self.backbone(x)


def pretrained_backbone(name, nc, pretrained=True):
    tv = torchvision.models
    if name == "resnet50":
        m = tv.resnet50(weights=tv.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, nc)
    elif name == "convnext_tiny":
        m = tv.convnext_tiny(weights=tv.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, nc)
    elif name == "convnext_small":
        m = tv.convnext_small(weights=tv.ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, nc)
    elif name == "efficientnet_v2_s":
        m = tv.efficientnet_v2_s(weights=tv.EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, nc)
    elif name == "efficientnet_b0":
        m = tv.efficientnet_b0(weights=tv.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, nc)
    elif name == "regnet_y_3_2gf":
        m = tv.regnet_y_3_2gf(weights=tv.RegNet_Y_3_2GF_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, nc)
    elif name == "swin_v2_s":
        m = tv.swin_v2_s(weights=tv.Swin_V2_S_Weights.IMAGENET1K_V1 if pretrained else None)
        m.head = nn.Linear(m.head.in_features, nc)
    elif name == "maxvit_t":
        m = tv.maxvit_t(weights=tv.MaxVit_T_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[5] = nn.Linear(m.classifier[5].in_features, nc)
    else:
        raise ValueError(name)
    return m


def build_model(name, nc=4, img_size=32, pretrained=True, drop_path=0.0):
    if name == "simplecnn":
        return SimpleCNN(nc)
    if name == "resnet18":
        return resnet18_small(nc)
    if name.startswith("wrn"):  # e.g. wrn16_8, wrn28_10
        d, w = name[3:].split("_")
        return WideResNet(int(d), int(w), nc)
    if name in HF_REPOS:
        return HFClassifier(HF_REPOS[name], nc=nc, img_size=img_size, pretrained=pretrained, drop_path=drop_path)
    if name in TIMM_SPECS:
        return TimmClassifier(TIMM_SPECS[name], nc=nc, img_size=img_size, pretrained=pretrained, drop_path=drop_path)
    return Upsampled(pretrained_backbone(name, nc, pretrained), img_size)


def last_linear(model):
    lin = None
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            lin = mod
    return lin


# ----------------------------------------------------------------------------- 推理（含 TTA）
def d4_views(x):
    views = []
    for flip in (False, True):
        xf = x.flip(3) if flip else x
        for k in range(4):
            views.append(torch.rot90(xf, k, (2, 3)))
    return views


_TTA_SPECS = {
    "d4":  [(False, fl, k) for fl in (False, True) for k in range(4)],
    "ms8": [(False, False, 0), (False, False, 2), (False, True, 1), (False, True, 3),
            (True,  False, 1), (True,  False, 3), (True,  True, 0), (True,  True, 2)],
    "ms4": [(False, False, 0), (False, True, 1), (True, False, 2), (True, True, 3)],
    "ms2": [(False, False, 0), (True, True, 1)],
    "none": [(False, False, 0)],
}


@torch.inference_mode()
def predict_logits(model, X_uint8, tta=True, bs=None, return_features=False, tta_mode="d4"):
    """X_uint8: (N,32,32,3) numpy 或 GPU tensor。支持单尺度 d4 与多尺度 ms2/ms4/ms8/auto/full TTA。"""
    dev = next(model.parameters()).device
    model.eval()
    sz = getattr(model, "img_size", 32)
    if bs is None:
        bs = 64 if sz >= 200 else (128 if sz >= 144 else (256 if sz >= 96 else 512))
    if not tta:
        mode = "none"
    elif tta_mode == "auto":
        is_giant = sz >= 192
        mode = "ms2" if is_giant else "ms4"
    elif tta_mode == "full":
        is_giant = sz >= 192
        mode = "ms4" if is_giant else "ms8"
    else:
        mode = tta_mode
    specs = _TTA_SPECS[mode]
    need_crop = any(u for u, _, _ in specs)
    feats_store = []
    hook = None
    if return_features:
        hook = last_linear(model).register_forward_hook(lambda m, i, o: feats_store.append(i[0].float()))
    X = torch.as_tensor(X_uint8).to(dev)
    outs, feats = [], []
    for s in range(0, len(X), bs):
        x32 = normalize(to_input(X[s:s + bs]))
        if need_crop:
            x30_raw = F.interpolate(to_input(X[s:s + bs, 1:31, 1:31, :]), size=(32, 32), mode="bilinear", align_corners=False)
            x30 = normalize(x30_raw)
        p = 0
        f = 0
        for use30, fl, kr in specs:
            v = x30 if use30 else x32
            if fl:
                v = v.flip(3)
            if kr:
                v = torch.rot90(v, kr, (2, 3))
            feats_store.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(v.contiguous(memory_format=torch.channels_last))
            p = p + F.softmax(o.float(), 1)
            if return_features:
                f = f + feats_store[-1]
        p = p / len(specs)
        outs.append(torch.log(p.clamp_min(1e-8)).cpu())
        if return_features:
            feats.append((f / len(specs)).cpu())
    if hook:
        hook.remove()
    logits = torch.cat(outs).numpy()
    if return_features:
        return logits, torch.cat(feats).numpy()
    return logits


def load_checkpoint(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    m = build_model(cfg["model"], 4, cfg.get("img_size", 32), pretrained=False, drop_path=0.0)
    m.load_state_dict(ck["state_dict"])
    return m.to(device).to(memory_format=torch.channels_last).eval(), cfg


def extract_morph_features(X_uint8):
    """提取 35 维病理细胞核形态与 H&E 光密度物理特征（D4 旋转翻转不变，3.6万张约 0.6s）。"""
    x = X_uint8.astype(np.float32) / 255.0  # (N, 32, 32, 3)
    od = -np.log10(np.clip(x, 1.0 / 255.0, 1.0))
    hed = np.einsum("nhwc,ck->nhwk", od, _HE_INV)  # (N, 32, 32, 3) -> H, E, D

    c_rgb = x[:, 10:22, 10:22, :]
    b_mask = np.ones((32, 32), dtype=bool)
    b_mask[6:26, 6:26] = False
    b_rgb = x[:, b_mask, :]

    c_mean = c_rgb.mean(axis=(1, 2))             # (N, 3)
    c_std = c_rgb.std(axis=(1, 2))               # (N, 3)
    b_mean = b_rgb.mean(axis=1)                  # (N, 3)
    contrast = c_mean - b_mean                   # (N, 3) 相对亮度对比

    c_h = hed[:, 10:22, 10:22, 0].reshape(len(x), -1)
    c_e = hed[:, 10:22, 10:22, 1].reshape(len(x), -1)
    h_stats = np.stack([c_h.mean(1), c_h.std(1), np.percentile(c_h, 90, axis=1)], axis=1)
    e_stats = np.stack([c_e.mean(1), c_e.std(1), np.percentile(c_e, 90, axis=1)], axis=1)
    he_ratio = ((c_h.mean(1) + 0.05) / (np.clip(c_e.mean(1), 0, None) + 0.05))[:, None]

    inner_h = hed[:, 6:26, 6:26, 0].reshape(len(x), -1)
    area = np.stack([(inner_h > th).mean(1) for th in (0.35, 0.55, 0.75)], axis=1)

    gray = x.mean(axis=3)
    gx = np.abs(gray[:, :, 1:] - gray[:, :, :-1])
    gy = np.abs(gray[:, 1:, :] - gray[:, :-1, :])
    sharp_full = 0.5 * (gx.mean(axis=(1, 2)) + gy.mean(axis=(1, 2)))
    sharp_c = 0.5 * (gx[:, 10:22, 10:21].mean(axis=(1, 2)) + gy[:, 10:21, 10:22].mean(axis=(1, 2)))
    sharp = np.stack([sharp_full, sharp_c], axis=1)

    # 11 维切片染色无关的径向 H/E 分布 + 惯量偏心率(区分圆形上皮核 vs 细长梭形核) + 核半径 + 偏心距
    H_ch, E_ch = hed[:, :, :, 0], hed[:, :, :, 1]
    Hn = (H_ch - H_ch.mean((1, 2), keepdims=True)) / (H_ch.std((1, 2), keepdims=True) + 1e-5)
    En = (E_ch - E_ch.mean((1, 2), keepdims=True)) / (E_ch.std((1, 2), keepdims=True) + 1e-5)
    yy, xx = np.mgrid[0:32, 0:32]
    rr = np.sqrt((yy - 15.5) ** 2 + (xx - 15.5) ** 2)
    r_feats = []
    for lo, hi in ((0, 5), (5, 9), (9, 13), (13, 18)):
        mk = (rr >= lo) & (rr < hi)
        r_feats.append(Hn[:, mk].mean(1, keepdims=True))
        r_feats.append(En[:, mk].mean(1, keepdims=True))
    w = np.clip(Hn, 0.0, None) * (rr < 12)[None]
    wsum = w.sum((1, 2)) + 1e-5
    cy = (w * yy[None]).sum((1, 2)) / wsum
    cx = (w * xx[None]).sum((1, 2)) / wsum
    dy, dx = yy[None] - cy[:, None, None], xx[None] - cx[:, None, None]
    mu20 = (w * dx * dx).sum((1, 2)) / wsum
    mu02 = (w * dy * dy).sum((1, 2)) / wsum
    mu11 = (w * dx * dy).sum((1, 2)) / wsum
    tr = mu20 + mu02
    det = np.sqrt(np.clip((mu20 - mu02) ** 2 + 4.0 * mu11 ** 2, 0.0, None))
    lam1 = 0.5 * (tr + det) + 1e-5
    lam2 = np.clip(0.5 * (tr - det), 0.0, None)
    ecc = np.sqrt(np.clip(1.0 - lam2 / lam1, 0.0, 1.0))[:, None]
    rad_size = np.sqrt(np.clip(tr, 0.0, None))[:, None]
    offset = np.sqrt((cy - 15.5) ** 2 + (cx - 15.5) ** 2)[:, None]

    return np.hstack([c_mean, c_std, b_mean, contrast, h_stats, e_stats, he_ratio, area, sharp,
                      *r_feats, ecc, rad_size, offset]).astype(np.float32)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
