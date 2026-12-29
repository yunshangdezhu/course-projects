"""训练脚本。

示例：
  python train.py --name baseline --model simplecnn --aug 0 --loss ce --fold 0
  python train.py --name r18 --model resnet18 --aug 2 --loss wce --fold 0
  python train.py --name cnx --model convnext_tiny --img_size 128 --lr 4e-4 --fold all
--fold all 表示把 5 折都跑一遍（用于集成和 OOF 调参）。
"""
import os
import time
import argparse
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

from common import (load_dataset, get_folds, to_input, normalize, augment, build_model,
                    predict_logits, save_json, OUT_DIR)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model", default="resnet18")
    p.add_argument("--img_size", type=int, default=32)
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--aug", type=int, default=2)
    p.add_argument("--loss", default="wce", choices=["ce", "wce", "focal", "logit_adj"])
    p.add_argument("--wpow", type=float, default=0.5, help="类别权重 = (1/频率)^wpow")
    p.add_argument("--tau", type=float, default=0.5, help="logit_adj 的先验调整强度")
    p.add_argument("--ls", type=float, default=0.1, help="label smoothing")
    p.add_argument("--mix", type=float, default=0.0, help="每个 batch 使用 mixup/cutmix 的概率")
    p.add_argument("--mix_mode", default="mixup", choices=["mixup", "both"])
    p.add_argument("--mix_off_last", type=int, default=0, help="最后 N 轮关闭 Mixup，做干净样本决策边界锐化")
    p.add_argument("--distill_oof", default="", help="OOF 教师概率 .npy 路径（严格无泄漏自蒸馏）")
    p.add_argument("--distill_alpha", type=float, default=0.35, help="蒸馏损失权重")
    p.add_argument("--distill_temp", type=float, default=2.0, help="蒸馏温度")
    p.add_argument("--drop_path", type=float, default=0.0)
    p.add_argument("--bb_lr_mult", type=float, default=1.0, help="backbone 相对 head 的学习率倍率")
    p.add_argument("--llrd", type=float, default=1.0, help="层级学习率衰减 (<1 开启)")
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--fold", default="0", help="0..4 或 all")
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--select", default="combo", choices=["combo", "f1", "auc"])
    p.add_argument("--save_fp16", action="store_true", help="将二维及以上权重按 fp16 存盘（Norm/Bias 保持 fp32），体积减半且近零精度损失")
    p.add_argument("--skip_done", action="store_true")
    p.add_argument("--resume", action="store_true", help="每轮原子保存 ckpt_last.pt，支持容器超时/断线后按轮续跑，完折后自动清理")
    return p.parse_args()


def focal_loss(logits, target, weight=None, gamma=2.0, ls=0.0):
    nc = logits.shape[1]
    if target.dim() == 1:
        target = F.one_hot(target, nc).float()
    target = target * (1 - ls) + ls / nc
    logp = F.log_softmax(logits.float(), 1)
    p = logp.exp()
    loss = -(target * (1 - p) ** gamma * logp)
    if weight is not None:
        loss = loss * weight[None]
    return loss.sum(1).mean()


class EMA:
    """权重指数滑动平均（带 warmup：前期衰减系数小，避免被随机初始化拖累）。"""
    def __init__(self, model, decay):
        self.module = copy.deepcopy(model).eval()
        for p_ in self.module.parameters():
            p_.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update_parameters(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def mix_batch(x, y, nc, mode="mixup", teacher_p=None):
    """返回软标签（若有 teacher_p 也同步混合，保证蒸馏目标一致）。"""
    yo = F.one_hot(y, nc).float()
    alpha = 0.4 if mode == "mixup" else 1.0
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.shape[0], device=x.device)
    if mode == "mixup" or np.random.rand() < 0.5:
        x = lam * x + (1 - lam) * x[perm]
    else:
        H, W = x.shape[2:]
        rh, rw = int(H * np.sqrt(1 - lam)), int(W * np.sqrt(1 - lam))
        cy, cx = np.random.randint(H), np.random.randint(W)
        y1, y2 = max(cy - rh // 2, 0), min(cy + rh // 2, H)
        x1, x2 = max(cx - rw // 2, 0), min(cx + rw // 2, W)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1 - (y2 - y1) * (x2 - x1) / (H * W)
    yt = lam * yo + (1 - lam) * yo[perm]
    if teacher_p is not None:
        return x, yt, lam * teacher_p + (1 - lam) * teacher_p[perm]
    return x, yt, None


def build_param_groups(model, lr, wd, bb_lr_mult=1.0, llrd=1.0):
    """支持 head/backbone 差异学习率与 ViT/ConvNeXt 层级学习率衰减（LLRD）。"""
    import re
    layer_ids = []
    for n, _ in model.named_parameters():
        m = re.search(r"(?:encoder\.layer|encoder\.stages|backbone\.layers|backbone\.blocks|backbone\.stages|features)\.(\d+)\.", n)
        if m:
            layer_ids.append(int(m.group(1)))
    max_layer = max(layer_ids) if layer_ids else 0

    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = any(k in n for k in (".head.", ".fc.", ".classifier.", "head.", "fc.", "classifier."))
        if is_head:
            scale = 1.0
        else:
            scale = bb_lr_mult
            if llrd < 1.0 and max_layer > 0:
                m = re.search(r"(?:encoder\.layer|encoder\.stages|backbone\.layers|backbone\.blocks|backbone\.stages|features)\.(\d+)\.", n)
                if m:
                    lid = int(m.group(1))
                    scale *= llrd ** (max_layer - lid)
                elif "embeddings" in n or "patch_embed" in n or "pos_embed" in n or "cls_token" in n:
                    scale *= llrd ** (max_layer + 1)
        w = 0.0 if (p.ndim <= 1 or n.endswith(".bias") or "pos_embed" in n or "position_embeddings" in n) else wd
        key = (round(scale, 6), w)
        groups.setdefault(key, []).append(p)
    return [{"params": ps, "lr": lr * sc, "weight_decay": w} for (sc, w), ps in groups.items()]


def run_fold(args, X, y, tr_idx, va_idx, fold, out_dir):
    if args.skip_done and os.path.exists(os.path.join(out_dir, "result.json")):
        print(f"[{args.name} f{fold}] already done, skipping.", flush=True)
        import json
        with open(os.path.join(out_dir, "result.json"), encoding="utf-8") as f:
            return json.load(f)
    torch.manual_seed(args.seed * 100 + fold)
    np.random.seed(args.seed * 100 + fold)
    dev = "cuda"
    nc = 4
    Xg = torch.from_numpy(X).to(dev)
    yg = torch.from_numpy(y).to(dev)
    tr_idx_g = torch.from_numpy(tr_idx).to(dev)
    oof_g = None
    if args.distill_oof:
        tp = np.load(args.distill_oof).astype(np.float32)
        if tp.min() < 0 or not np.allclose(tp.sum(1), 1.0, atol=1e-2):
            tp = np.exp(tp - tp.max(1, keepdims=True))
            tp = tp / tp.sum(1, keepdims=True)
        oof_g = torch.from_numpy(tp).to(dev)

    model = build_model(args.model, nc, args.img_size, pretrained=not args.no_pretrained, drop_path=args.drop_path)
    if args.grad_ckpt and hasattr(model, "backbone"):
        if hasattr(model.backbone, "gradient_checkpointing_enable"):
            model.backbone.gradient_checkpointing_enable()
        elif hasattr(model.backbone, "set_grad_checkpointing"):
            model.backbone.set_grad_checkpointing(True)
    model = model.to(dev).to(memory_format=torch.channels_last)
    ema = EMA(model, args.ema)

    freq = np.bincount(y[tr_idx], minlength=nc) / len(tr_idx)
    log_prior = torch.tensor(np.log(freq + 1e-12), dtype=torch.float32, device=dev)
    weight = None
    if args.loss in ("wce", "focal"):
        w = (1.0 / freq) ** args.wpow
        weight = torch.tensor(w / (w * freq).sum(), dtype=torch.float32, device=dev)

    param_groups = build_param_groups(model, args.lr, args.wd, args.bb_lr_mult, args.llrd)
    try:
        opt = torch.optim.AdamW(param_groups, fused=True)
    except TypeError:
        opt = torch.optim.AdamW(param_groups)
    micro_steps = len(tr_idx) // args.bs
    opt_steps_per_epoch = max(1, micro_steps // args.grad_accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in param_groups], total_steps=args.epochs * opt_steps_per_epoch,
        pct_start=0.1, anneal_strategy="cos", div_factor=20, final_div_factor=200)

    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "val_f1", "val_auc"]}
    best_score, best_f1, best_state = -1, -1, None
    start_ep, prev_time = 0, 0.0
    ckpt_path = os.path.join(out_dir, "ckpt_last.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.module.load_state_dict(ck["ema"])
        ema.n = ck.get("ema_n", 0)
        opt.load_state_dict(ck["opt"])
        for st in opt.state.values():
            for sk, sv in st.items():
                if torch.is_tensor(sv):
                    st[sk] = sv.to(dev)
        sched.load_state_dict(ck["sched"])
        hist = ck["hist"]
        best_score, best_f1, best_state = ck["best_score"], ck["best_f1"], ck["best_state"]
        start_ep = ck["ep"] + 1
        prev_time = ck.get("elapsed_s", 0.0)
        print(f"[{args.name} f{fold}] resumed from epoch {start_ep}/{args.epochs} (best_f1={best_f1:.4f})", flush=True)
    t0 = time.time() - prev_time
    for ep in range(start_ep, args.epochs):
        model.train()
        perm = tr_idx_g[torch.randperm(len(tr_idx_g), device=dev)]
        tl, tc, tn = 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        usable = opt_steps_per_epoch * args.grad_accum
        for s in range(usable):
            idx = perm[s * args.bs:(s + 1) * args.bs]
            xb = augment(to_input(Xg[idx]), args.aug)
            xb = normalize(xb)
            yb = yg[idx]
            target = yb
            tp_b = oof_g[idx] if oof_g is not None else None
            use_mix = args.mix > 0 and (ep < args.epochs - args.mix_off_last)
            if use_mix and np.random.rand() < args.mix:
                xb, target, tp_b = mix_batch(xb, yb, nc, args.mix_mode, tp_b)
            xb = xb.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb)
            if args.loss == "focal":
                loss = focal_loss(out, target, weight, ls=args.ls)
            elif args.loss == "logit_adj":
                loss = F.cross_entropy(out.float() + args.tau * log_prior, target, label_smoothing=args.ls)
            else:
                loss = F.cross_entropy(out.float(), target, weight=weight, label_smoothing=args.ls)
            if tp_b is not None and args.distill_alpha > 0:
                T = args.distill_temp
                pt = F.softmax(torch.log(tp_b.clamp_min(1e-6)) / T, dim=1)
                kd = F.kl_div(F.log_softmax(out.float() / T, dim=1), pt, reduction="batchmean") * (T * T)
                loss = (1.0 - args.distill_alpha) * loss + args.distill_alpha * kd
            (loss / args.grad_accum).backward()
            if (s + 1) % args.grad_accum == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                ema.update_parameters(model)
            tl += loss.item() * len(idx)
            tc += (out.argmax(1) == yb).sum().item()
            tn += len(idx)
        hist["train_loss"].append(tl / tn)
        hist["train_acc"].append(tc / tn)

        msg = f"[{args.name} f{fold}] ep {ep + 1:3d}/{args.epochs} loss {tl / tn:.4f} acc {tc / tn:.4f}"
        if va_idx is not None:
            lv = predict_logits(ema.module, Xg[va_idx], tta=False)
            pv = torch.softmax(torch.from_numpy(lv), 1).numpy()
            vl = F.nll_loss(torch.log_softmax(torch.from_numpy(lv), 1), torch.from_numpy(y[va_idx])).item()
            pred = lv.argmax(1)
            va = accuracy_score(y[va_idx], pred)
            vf = f1_score(y[va_idx], pred, average="macro")
            vauc = roc_auc_score(y[va_idx], pv, multi_class="ovr", average="macro")
            hist["val_loss"].append(vl)
            hist["val_acc"].append(va)
            hist["val_f1"].append(vf)
            hist["val_auc"].append(vauc)
            msg += f" | val loss {vl:.4f} acc {va:.4f} macroF1 {vf:.4f} auc {vauc:.4f}"
            sc = vf if args.select == "f1" else (vauc if args.select == "auc" else 0.4 * vf + 0.3 * va + 0.3 * vauc)
            if sc > best_score:
                best_score, best_f1 = sc, vf
                best_state = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}
        print(msg + f" | {time.time() - t0:.0f}s", flush=True)
        if args.resume and ep + 1 < args.epochs:
            ep_s = (time.time() - t0) / max(1, ep + 1)
            if ep_s >= 45.0 or (ep + 1) % 3 == 0:
                os.makedirs(out_dir, exist_ok=True)
                tmp = ckpt_path + ".tmp"
                bs_save = None if best_state is None else {
                    k: (v.to(torch.float16) if (args.save_fp16 and v.is_floating_point() and v.ndim >= 2) else v)
                    for k, v in best_state.items()
                }
                torch.save({
                    "ep": ep, "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "ema": {k: v.detach().cpu() for k, v in ema.module.state_dict().items()}, "ema_n": ema.n,
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "hist": hist,
                    "best_score": best_score, "best_f1": best_f1, "best_state": bs_save,
                    "elapsed_s": time.time() - t0,
                }, tmp)
                os.replace(tmp, ckpt_path)

    if best_state is None:  # 无验证集：保存最后一轮
        best_state = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}
    del ema, model, opt, sched
    torch.cuda.empty_cache()
    final = build_model(args.model, nc, args.img_size, pretrained=False, drop_path=0.0).to(dev).to(memory_format=torch.channels_last)
    final.load_state_dict(best_state)
    os.makedirs(out_dir, exist_ok=True)
    save_sd = {k: (v.to(torch.float16) if (args.save_fp16 and v.is_floating_point() and v.ndim >= 2) else v) for k, v in best_state.items()}
    torch.save({"state_dict": save_sd, "config": vars(args)}, os.path.join(out_dir, "best.pt"))
    save_json(hist, os.path.join(out_dir, "history.json"))
    res = {"best_val_f1_noTTA": best_f1, "time_s": time.time() - t0}
    if va_idx is not None:
        lv = predict_logits(final, Xg[va_idx], tta=True)
        np.save(os.path.join(out_dir, "val_logits_tta.npy"), lv)
        np.save(os.path.join(out_dir, "val_idx.npy"), va_idx)
        pred = lv.argmax(1)
        res.update(val_acc_tta=accuracy_score(y[va_idx], pred),
                   val_f1_tta=f1_score(y[va_idx], pred, average="macro"),
                   val_f1_per_class_tta=f1_score(y[va_idx], pred, average=None).tolist())
        print(f"[{args.name} f{fold}] best noTTA F1 {best_f1:.4f} | TTA acc {res['val_acc_tta']:.4f} "
              f"F1 {res['val_f1_tta']:.4f} per-class {np.round(res['val_f1_per_class_tta'], 4)}", flush=True)
    save_json(res, os.path.join(out_dir, "result.json"))
    if os.path.exists(ckpt_path):
        try:
            os.remove(ckpt_path)
        except OSError:
            pass
    return res


def main():
    args = parse()
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    X, y, _ = load_dataset()
    folds = get_folds(y, args.n_folds)
    run_dir = os.path.join(OUT_DIR, "runs", args.name)
    if args.fold == "full":
        run_fold(args, X, y, np.arange(len(y)), None, 0, os.path.join(run_dir, "full"))
        return
    fold_list = range(args.n_folds) if args.fold == "all" else [int(f) for f in args.fold.split(",")]
    results = {}
    for k in fold_list:
        tr, va = folds[k]
        results[k] = run_fold(args, X, y, tr, va, k, os.path.join(run_dir, f"fold{k}"))
    if len(results) > 1:
        print("mean TTA F1:", np.mean([r["val_f1_tta"] for r in results.values()]))


if __name__ == "__main__":
    main()
