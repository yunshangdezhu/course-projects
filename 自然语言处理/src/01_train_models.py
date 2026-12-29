"""Train, evaluate, and persist 3 clear NLP models for the Medical Intent Triage Assistant:
1) Keyword Rule Baseline (Chi-square discriminative lexicon)
2) Traditional ML (Character 1-3gram TF-IDF + Balanced Logistic Regression)
3) Pretrained Medical Model (MedBERT-base-chinese fine-tuned on RTX 5070 Ti GPU)
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from contextlib import nullcontext
from typing import Any

import jieba
import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from config import (
    DATA_PROCESSED_DIR,
    DEFAULT_SEED,
    HF_CACHE_DIR,
    INTENT_LABELS,
    JIEBA_CACHE_FILE,
    OUTPUTS_DIR,
    SAVED_MODELS_DIR,
)

os.environ["HF_HOME"] = HF_CACHE_DIR
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
jieba.dt.cache_file = JIEBA_CACHE_FILE

STOPWORDS = {
    "的", "了", "吗", "呢", "啊", "吧", "呀", "么", "是", "在", "有", "和", "与", "或",
    "就", "都", "也", "还", "很", "太", "一个", "这个", "我", "你", "请问", "医生", "大夫",
    "您好", "你好", "?", "？", "。", "，", ",", ".", "!", "！", "、", ":", "：", " ",
}


def set_seed(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(name: str) -> list[dict[str, Any]]:
    return json.loads((DATA_PROCESSED_DIR / f"{name}.json").read_text(encoding="utf-8"))


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    ids = list(range(len(INTENT_LABELS)))
    rep = classification_report(y_true, y_pred, labels=ids, target_names=INTENT_LABELS, output_dict=True, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=ids, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=ids, average="weighted", zero_division=0)), 4),
        "per_class_f1": {lbl: round(float(rep[lbl]["f1-score"]), 4) for lbl in INTENT_LABELS},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
    }


# ---------------------------------------------------------------------------
# Model 1: Interpretable Keyword Rule Lexicon (Chi-square weighted)
# ---------------------------------------------------------------------------
def seg_query(text: str) -> list[str]:
    return [w.strip() for w in jieba.lcut(text) if w.strip() and w.strip() not in STOPWORDS]


def train_rule_model(train: list[dict], test: list[dict]) -> tuple[dict[str, Any], np.ndarray]:
    t0 = time.perf_counter()
    docs = [" ".join(seg_query(r["query"])) for r in train]
    y_train = np.array([r["label_id"] for r in train], dtype=int)
    vec = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", min_df=2, ngram_range=(1, 2))
    X = vec.fit_transform(docs)
    vocab = np.array(vec.get_feature_names_out())

    lexicons: dict[str, dict[str, float]] = {}
    for c_id, lbl in enumerate(INTENT_LABELS):
        y_bin = (y_train == c_id).astype(int)
        scores, _ = chi2(X, y_bin)
        in_m = np.asarray(X[y_bin == 1].mean(axis=0)).ravel()
        out_m = np.asarray(X[y_bin == 0].mean(axis=0)).ravel()
        masked = np.where((in_m > out_m) & np.isfinite(scores), scores, -1.0)
        top_idx = np.argsort(masked)[::-1][:80]
        raw_w = {str(vocab[i]): float(np.log1p(scores[i])) for i in top_idx if masked[i] > 0}
        norm = sum(raw_w.values()) or 1.0
        lexicons[lbl] = {k: round(v / norm, 6) for k, v in raw_w.items()}

    default_label = Counter(r["label"] for r in train).most_common(1)[0][0]
    rule_bundle = {"default_label": default_label, "lexicons": lexicons}
    (SAVED_MODELS_DIR / "rule_lexicon.json").write_text(json.dumps(rule_bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    train_sec = time.perf_counter() - t0

    # End-to-end test evaluation
    te0 = time.perf_counter()
    preds = []
    for r in test:
        toks = seg_query(r["query"])
        grams = set(toks) | {f"{toks[i]} {toks[i+1]}" for i in range(len(toks) - 1)}
        best_lbl, best_s = default_label, 0.0
        for lbl, lex in lexicons.items():
            s = sum(lex.get(g, 0.0) for g in grams)
            if s > best_s:
                best_s, best_lbl = s, lbl
        preds.append(INTENT_LABELS.index(best_lbl))
    e2e_ms = (time.perf_counter() - te0) * 1000.0 / len(test)

    y_test = np.array([r["label_id"] for r in test], dtype=int)
    preds_arr = np.array(preds, dtype=int)
    m = eval_metrics(y_test, preds_arr)
    m["train_seconds"] = round(train_sec, 2)
    m["e2e_ms_per_query"] = round(e2e_ms, 4)
    print(f"[1/3 关键词规则] Test Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | e2e={e2e_ms:.4f} ms", flush=True)
    return m, preds_arr


# ---------------------------------------------------------------------------
# Model 2: Traditional ML (Char 1-3gram TF-IDF + Balanced Logistic Regression)
# ---------------------------------------------------------------------------
def train_tfidf_lr(train: list[dict], val: list[dict], test: list[dict]) -> tuple[dict[str, Any], np.ndarray]:
    q_tr = [r["query"] for r in train]
    y_tr = np.array([r["label_id"] for r in train], dtype=int)
    q_va = [r["query"] for r in val]
    y_va = np.array([r["label_id"] for r in val], dtype=int)
    q_te = [r["query"] for r in test]
    y_te = np.array([r["label_id"] for r in test], dtype=int)

    t0 = time.perf_counter()
    best_c, best_f1, best_pipe = 2.0, -1.0, None
    for c_val in [1.0, 2.0, 4.0, 6.0]:
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(C=c_val, class_weight="balanced", max_iter=1500, random_state=DEFAULT_SEED)),
        ])
        pipe.fit(q_tr, y_tr)
        f1 = f1_score(y_va, pipe.predict(q_va), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_c, best_pipe = f1, c_val, pipe
    train_sec = time.perf_counter() - t0
    assert best_pipe is not None
    joblib.dump(best_pipe, SAVED_MODELS_DIR / "tfidf_lr.joblib")

    te0 = time.perf_counter()
    preds_arr = best_pipe.predict(q_te)
    e2e_ms = (time.perf_counter() - te0) * 1000.0 / len(q_te)

    m = eval_metrics(y_te, preds_arr)
    m["best_C"] = best_c
    m["val_macro_f1"] = round(float(best_f1), 4)
    m["train_seconds"] = round(train_sec, 2)
    m["e2e_ms_per_query"] = round(e2e_ms, 4)
    print(f"[2/3 TF-IDF+逻辑回归] best_C={best_c} | Test Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | e2e={e2e_ms:.4f} ms", flush=True)
    return m, preds_arr


# ---------------------------------------------------------------------------
# Model 3: Pretrained Medical Model (MedBERT-base-chinese fine-tuned)
# ---------------------------------------------------------------------------
class QueryDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer: Any, max_len: int = 96) -> None:
        self.enc = tokenizer([r["query"] for r in records], truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
        self.labels = [r["label_id"] for r in records]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }
        if "token_type_ids" in self.enc:
            item["token_type_ids"] = self.enc["token_type_ids"][idx]
        return item


@torch.no_grad()
def predict_medbert(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, trues = [], []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for batch in loader:
        inputs = {
            "input_ids": batch["input_ids"].to(device, non_blocking=True),
            "attention_mask": batch["attention_mask"].to(device, non_blocking=True),
        }
        if "token_type_ids" in batch:
            inputs["token_type_ids"] = batch["token_type_ids"].to(device, non_blocking=True)
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
        with amp_ctx:
            logits = model(**inputs).logits
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
        trues.extend(batch["label"].tolist())
    return np.array(preds, dtype=int), np.array(trues, dtype=int)


def train_medbert(train: list[dict], val: list[dict], test: list[dict]) -> tuple[dict[str, Any], np.ndarray]:
    set_seed(DEFAULT_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = "trueto/medbert-base-chinese"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=HF_CACHE_DIR, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=HF_CACHE_DIR)

    model_kwargs = dict(
        num_labels=len(INTENT_LABELS),
        id2label={i: l for i, l in enumerate(INTENT_LABELS)},
        label2id={l: i for i, l in enumerate(INTENT_LABELS)},
        cache_dir=HF_CACHE_DIR,
        ignore_mismatched_sizes=True,
    )
    model = None
    for local_only in (True, False):
        try:
            try:
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_id, local_files_only=local_only, use_kernels=False, **model_kwargs
                )
            except TypeError:
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_id, local_files_only=local_only, **model_kwargs
                )
            break
        except Exception:
            if not local_only:
                raise
    assert model is not None
    model = model.to(device)

    pin = device.type == "cuda"
    train_loader = DataLoader(QueryDataset(train, tokenizer, 96), batch_size=32, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(QueryDataset(val, tokenizer, 96), batch_size=64, shuffle=False, pin_memory=pin)
    test_loader = DataLoader(QueryDataset(test, tokenizer, 96), batch_size=64, shuffle=False, pin_memory=pin)

    # Mild inverse-sqrt class weights to help minority medical intents
    counts = Counter(r["label_id"] for r in train)
    raw_w = np.array([(len(train) / max(1, counts[i])) ** 0.5 for i in range(len(INTENT_LABELS))], dtype=np.float32)
    weights = torch.tensor(raw_w / raw_w.mean(), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ], lr=3e-5)

    epochs = 5
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    best_val_f1, best_ep, best_state = -1.0, 0, None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for batch in train_loader:
            inputs = {
                "input_ids": batch["input_ids"].to(device, non_blocking=True),
                "attention_mask": batch["attention_mask"].to(device, non_blocking=True),
            }
            if "token_type_ids" in batch:
                inputs["token_type_ids"] = batch["token_type_ids"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
            with amp_ctx:
                loss = criterion(model(**inputs).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tot_loss += float(loss.item()) * labels.size(0)

        vp, vt = predict_medbert(model, val_loader, device)
        vf1 = f1_score(vt, vp, average="macro", zero_division=0)
        print(f"  [MedBERT] epoch {ep}/{epochs} | loss={tot_loss/len(train):.4f} | val_macro_f1={vf1:.4f}", flush=True)
        if vf1 > best_val_f1:
            best_val_f1, best_ep = vf1, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_sec = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)

    # Persist fine-tuned MedBERT directly into saved_models/medbert_intent for live demo!
    save_dir = SAVED_MODELS_DIR / "medbert_intent"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))

    tp, tt = predict_medbert(model, test_loader, device)

    # Honest end-to-end latency on locked test set
    q_te = [r["query"] for r in test]
    if device.type == "cuda":
        torch.cuda.synchronize()
    te0 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        for i in range(0, len(q_te), 64):
            enc = tokenizer(q_te[i : i + 64], truncation=True, max_length=96, padding=True, return_tensors="pt")
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
            with amp_ctx:
                _ = model(**enc).logits.argmax(dim=-1).cpu()
    if device.type == "cuda":
        torch.cuda.synchronize()
    e2e_ms = (time.perf_counter() - te0) * 1000.0 / len(q_te)

    m = eval_metrics(tt, tp)
    m["best_epoch"] = best_ep
    m["val_macro_f1"] = round(float(best_val_f1), 4)
    m["train_seconds"] = round(train_sec, 2)
    m["e2e_ms_per_query"] = round(e2e_ms, 4)
    print(f"[3/3 MedBERT 医学模型] best_ep={best_ep} | Test Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | e2e={e2e_ms:.4f} ms", flush=True)
    return m, tp


def main() -> None:
    set_seed(DEFAULT_SEED)
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")

    m_rule, p_rule = train_rule_model(train, test)
    m_lr, p_lr = train_tfidf_lr(train, val, test)
    m_med, p_med = train_medbert(train, val, test)

    # Collect vivid real PK examples where MedBERT wins over Rule & LR (for PPT & live demo!)
    pk_cases = []
    for idx, r in enumerate(test):
        t_id = r["label_id"]
        if int(p_med[idx]) == t_id and int(p_rule[idx]) != t_id and int(p_lr[idx]) != t_id and 10 <= len(r["query"]) <= 26:
            pk_cases.append({
                "query": r["query"],
                "true": INTENT_LABELS[t_id],
                "rule_pred": INTENT_LABELS[int(p_rule[idx])],
                "lr_pred": INTENT_LABELS[int(p_lr[idx])],
                "medbert_pred": INTENT_LABELS[int(p_med[idx])],
            })

    # Also compute exact "其他" error share for MedBERT
    cm = m_med["confusion_matrix"]
    other_idx = INTENT_LABELS.index("其他")
    tot_err = sum(cm[i][j] for i in range(11) for j in range(11) if i != j)
    other_err = sum(cm[i][j] for i in range(11) for j in range(11) if i != j and (i == other_idx or j == other_idx))

    summary = {
        "dataset": {"train": len(train), "val": len(val), "test": len(test), "total": len(train) + len(val) + len(test)},
        "models": {
            "rule": {"name": "关键词规则匹配", "family": "传统规则", **m_rule},
            "tfidf_lr": {"name": "TF-IDF + 逻辑回归", "family": "传统机器学习", **m_lr},
            "medbert": {"name": "MedBERT 医学预训练模型", "family": "预训练深度学习", **m_med},
        },
        "medbert_error_summary": {
            "total_errors": tot_err,
            "error_rate": round(tot_err / len(test), 4),
            "other_involved_errors": other_err,
            "other_involved_share": round(other_err / max(1, tot_err), 4),
        },
        "pk_cases_medbert_beats_both": pk_cases[:15],
    }
    (OUTPUTS_DIR / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Saved 3 models in {SAVED_MODELS_DIR} and metrics in {OUTPUTS_DIR / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
