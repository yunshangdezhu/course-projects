"""Academic Local Web Demo: Chinese Medical Query Intent Classification & Triage Prototype.
Clean white academic UI with transparent step-by-step intermediate explanations for all 3 NLP methods:
  1) Keyword Rule Matching (shows jieba tokens + matched lexicon words & weights)
  2) Char TF-IDF + Logistic Regression (shows top-5 contributing char n-grams x model weights)
  3) Fine-tuned MedBERT (shows Top-4 probabilities + live [MASK] character occlusion saliency)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import jieba
import joblib
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import (
    DATA_PROCESSED_DIR,
    DEFAULT_SEED,
    INTENT_GUIDE,
    INTENT_LABELS,
    JIEBA_CACHE_FILE,
    OUTPUTS_DIR,
    SAVED_MODELS_DIR,
)

jieba.dt.cache_file = JIEBA_CACHE_FILE
os.environ["TOKENIZERS_PARALLELISM"] = "false"

STOPWORDS = {
    "的", "了", "吗", "呢", "啊", "吧", "呀", "么", "是", "在", "有", "和", "与", "或",
    "就", "都", "也", "还", "很", "太", "一个", "这个", "我", "你", "请问", "医生", "大夫",
    "您好", "你好", "?", "？", "。", "，", ",", ".", "!", "！", "、", ":", "：", " ",
}


class TriageEngine:
    """Loads all 3 persisted NLP models and exposes transparent step-by-step inference traces."""

    @staticmethod
    def _amp_ctx(use_bf16: bool):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    @staticmethod
    def _load_or_rebuild_lr_pipeline():
        joblib_path = SAVED_MODELS_DIR / "tfidf_lr.joblib"
        try:
            return joblib.load(joblib_path)
        except Exception as exc:
            # Cross-version sklearn/numpy fallback on brand-new PCs: deterministically rebuild in ~0.4s
            print(f"[Demo] Notice: rebuilding TF-IDF+LR for local sklearn compatibility ({exc}) ...", flush=True)
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import Pipeline

            train_records = json.loads((DATA_PROCESSED_DIR / "train.json").read_text(encoding="utf-8"))
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)),
                ("clf", LogisticRegression(C=4.0, class_weight="balanced", max_iter=1500, random_state=DEFAULT_SEED)),
            ])
            pipe.fit([r["query"] for r in train_records], [r["label_id"] for r in train_records])
            joblib.dump(pipe, joblib_path)
            return pipe

    def __init__(self, force_cpu: bool = False) -> None:
        self.device = torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
        print(f"[Demo] Loading 3 saved models (device={self.device}) ...", flush=True)

        # 1. Rule Lexicon
        self.rule_data = json.loads((SAVED_MODELS_DIR / "rule_lexicon.json").read_text(encoding="utf-8"))
        jieba.initialize()

        # 2. Char TF-IDF + Logistic Regression pipeline
        self.lr_pipe = self._load_or_rebuild_lr_pipeline()
        self.lr_vec = self.lr_pipe.named_steps["tfidf"]
        self.lr_clf = self.lr_pipe.named_steps["clf"]
        self.lr_features = np.array(self.lr_vec.get_feature_names_out())

        # 3. Fine-tuned MedBERT (compatible with both transformers 4.45+ and 5.x offline)
        med_dir = str(SAVED_MODELS_DIR / "medbert_intent")
        self.tokenizer = AutoTokenizer.from_pretrained(med_dir, local_files_only=True)
        try:
            self.medbert = AutoModelForSequenceClassification.from_pretrained(
                med_dir, local_files_only=True, use_kernels=False
            ).to(self.device).eval()
        except TypeError:
            self.medbert = AutoModelForSequenceClassification.from_pretrained(
                med_dir, local_files_only=True
            ).to(self.device).eval()

        # Warmup GPU so interactive latency reflects steady state
        if self.device.type == "cuda":
            with torch.no_grad():
                enc = self.tokenizer(["发烧怎么治"], return_tensors="pt").to(self.device)
                for _ in range(2):
                    _ = self.medbert(**enc)

        res_path = OUTPUTS_DIR / "results.json"
        self.benchmark = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
        print("[Demo] All 3 models loaded successfully.", flush=True)

    def predict_rule(self, query: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_toks = jieba.lcut(query)
        toks = [w.strip() for w in raw_toks if w.strip() and w.strip() not in STOPWORDS]
        grams = set(toks) | {f"{toks[i]} {toks[i+1]}" for i in range(len(toks) - 1)}

        scores: dict[str, float] = {}
        matched_map: dict[str, list[tuple[str, float]]] = {}
        for lbl, lex in self.rule_data["lexicons"].items():
            hits = sorted([(g, lex[g]) for g in grams if g in lex], key=lambda x: x[1], reverse=True)
            scores[lbl] = sum(w for _, w in hits)
            matched_map[lbl] = hits[:5]

        best_lbl = max(scores, key=lambda k: scores[k])
        if scores[best_lbl] <= 0:
            best_lbl = self.rule_data["default_label"]
            hits_info = []
            step_note = "未命中任何词典特征词，按默认高频类回退。"
        else:
            hits_info = [{"term": g, "weight": round(w, 4)} for g, w in matched_map[best_lbl]]
            terms_str = "、".join(f"「{h['term']}」" for h in hits_info[:4])
            step_note = f"命中该类词典关键词：{terms_str}，累加权重得分最高（{scores[best_lbl]:.4f}）。"

        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "label": best_lbl,
            "latency_ms": round(ms, 2),
            "tokens": raw_toks,
            "matched_terms": hits_info,
            "step_note": step_note,
        }

    def predict_lr(self, query: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        X = self.lr_vec.transform([query])
        probs = self.lr_clf.predict_proba(X)[0]
        idx = int(np.argmax(probs))

        # Exact linear contribution of each char n-gram for the predicted class: x_j * w_{c,j}
        row = X.getrow(0)
        coef = self.lr_clf.coef_[idx]
        contribs = []
        for col, val in zip(row.indices, row.data):
            c_score = float(val * coef[col])
            if c_score > 0:
                contribs.append((str(self.lr_features[col]), c_score))
        contribs.sort(key=lambda x: x[1], reverse=True)
        top_ngrams = [{"gram": g, "contrib": round(s, 3)} for g, s in contribs[:5]]

        ms = (time.perf_counter() - t0) * 1000.0
        grams_str = "、".join(f"「{it['gram']}」" for it in top_ngrams[:4]) if top_ngrams else "无显著正向字片"
        return {
            "label": INTENT_LABELS[idx],
            "confidence": round(float(probs[idx]), 4),
            "latency_ms": round(ms, 2),
            "top_ngrams": top_ngrams,
            "step_note": f"正向贡献最高的字级片段：{grams_str}（1–3字 TF-IDF 线性加权）。",
        }

    @torch.no_grad()
    def predict_medbert_with_saliency(self, query: str) -> dict[str, Any]:
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        enc = self.tokenizer([query], truncation=True, max_length=96, padding=True, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with self._amp_ctx(use_bf16):
            logits = self.medbert(**enc).logits.float()
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0

        top_indices = np.argsort(probs)[::-1]
        best_idx = int(top_indices[0])
        base_prob = float(probs[best_idx])

        # Leave-one-character-out [MASK] occlusion saliency (explains which characters matter most)
        chars = list(query[:48])
        mask_tok = self.tokenizer.mask_token or "[MASK]"
        if chars:
            masked_qs = [query[:i] + mask_tok + query[i + 1 :] for i in range(len(chars))]
            enc_m = self.tokenizer(masked_qs, truncation=True, max_length=96, padding=True, return_tensors="pt")
            enc_m = {k: v.to(self.device) for k, v in enc_m.items()}
            with self._amp_ctx(use_bf16):
                probs_m = torch.softmax(self.medbert(**enc_m).logits.float(), dim=-1)
            raw_drops = [max(0.0, base_prob - float(probs_m[i, best_idx].item())) for i in range(len(chars))]
            mx = max(raw_drops) if raw_drops else 0.0
            norm_scores = [round(v / mx, 3) if mx > 1e-4 else 0.0 for v in raw_drops]
        else:
            raw_drops, norm_scores = [], []

        top_chars = sorted(zip(chars, raw_drops), key=lambda x: x[1], reverse=True)[:4]
        key_chars_str = "、".join(f"「{c}」" for c, d in top_chars if d > 0.005) or "整句上下文综合语义"

        top4 = [
            {"label": INTENT_LABELS[int(i)], "prob": round(float(probs[int(i)]), 4)}
            for i in top_indices[:4]
        ]

        second_prob = float(probs[int(top_indices[1])])
        alert = ""
        if base_prob < 0.60 or second_prob >= 0.25:
            alert = f"边界/复合意图提示：次选类别「{INTENT_LABELS[int(top_indices[1])]}」概率为 {second_prob*100:.1f}%，建议结合上下游场景一并参考。"

        return {
            "label": INTENT_LABELS[best_idx],
            "confidence": round(base_prob, 4),
            "latency_ms": round(ms, 2),
            "top4": top4,
            "saliency": [{"char": ch, "weight": w} for ch, w in zip(chars, norm_scores)],
            "guide": INTENT_GUIDE[INTENT_LABELS[best_idx]],
            "step_note": f"结合医学上下文编码，遮挡实验显示关键决策字符为：{key_chars_str}。",
            "alert": alert,
        }

    def analyze(self, query: str) -> dict[str, Any]:
        q = " ".join(query.strip().split())
        if not q:
            return {"error": "请输入中文医疗问询文本"}
        return {
            "query": q,
            "rule": self.predict_rule(q),
            "tfidf_lr": self.predict_lr(q),
            "medbert": self.predict_medbert_with_saliency(q),
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>中文医疗问询意图识别与智能分诊原型系统</title>
<style>
  :root {
    --primary: #1F3A60;
    --primary-light: #EDF2F8;
    --accent: #B83B3B;
    --text: #1F2937;
    --muted: #5A6577;
    --border: #D5DCE6;
    --bg: #F7F9FC;
    --white: #FFFFFF;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Microsoft YaHei", "PingFang SC", sans-serif;
    background: var(--bg);
    color: var(--text);
    padding: 22px 18px 36px;
    line-height: 1.55;
  }
  .wrap { max-width: 1040px; margin: 0 auto; }
  .top-header {
    background: var(--white);
    border-top: 4px solid var(--primary);
    border-bottom: 1px solid var(--border);
    border-left: 1px solid var(--border);
    border-right: 1px solid var(--border);
    padding: 20px 26px;
    margin-bottom: 16px;
  }
  .top-header h1 { font-size: 22px; color: var(--primary); font-weight: 700; }
  .top-header p { font-size: 13px; color: var(--muted); margin-top: 5px; }
  .panel {
    background: var(--white);
    border: 1px solid var(--border);
    padding: 18px 22px;
    margin-bottom: 14px;
  }
  .panel-title {
    font-size: 14.5px;
    font-weight: 700;
    color: var(--primary);
    border-bottom: 1px solid #E5EAF0;
    padding-bottom: 8px;
    margin-bottom: 12px;
  }
  .input-bar { display: flex; gap: 10px; }
  .input-bar input {
    flex: 1;
    font-size: 15px;
    padding: 10px 14px;
    border: 1.5px solid #B8C4D4;
    outline: none;
  }
  .input-bar input:focus { border-color: var(--primary); }
  .btn {
    background: var(--primary);
    color: #fff;
    border: none;
    padding: 0 22px;
    font-size: 14.5px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
  }
  .btn:hover { background: #162B47; }
  .presets { margin-top: 11px; display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
  .presets span { font-size: 12.5px; color: var(--muted); font-weight: 600; }
  .preset-btn {
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    color: var(--text);
    padding: 5px 10px;
    font-size: 12.5px;
    cursor: pointer;
  }
  .preset-btn:hover { background: var(--primary-light); border-color: var(--primary); color: var(--primary); }
  .grid-2 { display: grid; grid-template-columns: 1.25fr 1fr; gap: 14px; }
  @media (max-width: 820px) { .grid-2 { grid-template-columns: 1fr; } }
  .result-banner { display: flex; align-items: baseline; gap: 16px; margin-bottom: 10px; }
  .intent-label {
    background: var(--primary);
    color: #fff;
    font-size: 19px;
    font-weight: 700;
    padding: 5px 15px;
  }
  .meta-line { font-size: 13.5px; color: var(--muted); }
  .meta-line strong { color: var(--text); font-size: 15px; }
  .route-box {
    background: var(--primary-light);
    border-left: 3px solid var(--primary);
    padding: 10px 14px;
    font-size: 13px;
  }
  .alert-box {
    margin-top: 9px;
    background: #FFF7ED;
    border: 1px solid #FDBA74;
    color: #9A3412;
    padding: 7px 12px;
    font-size: 12.5px;
    display: none;
  }
  .bar-row { margin-bottom: 9px; }
  .bar-head { display: flex; justify-content: space-between; font-size: 12.8px; margin-bottom: 3px; }
  .bar-track { height: 9px; background: #E5E9F0; }
  .bar-fill { height: 100%; background: var(--primary); transition: width .3s ease; }
  .bar-row:not(:first-child) .bar-fill { background: #7D92B0; }
  .saliency-box { display: flex; flex-wrap: wrap; gap: 4px; padding: 10px; background: #FAFBFD; border: 1px solid #E5EAF0; }
  .char-cell {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 29px;
    height: 32px;
    padding: 0 4px;
    font-size: 15px;
    font-weight: 600;
    border: 1px solid #E2E8F0;
  }
  table.compare { width: 100%; border-collapse: collapse; font-size: 13px; }
  table.compare th {
    border-top: 2px solid var(--primary);
    border-bottom: 1px solid var(--primary);
    background: var(--primary-light);
    color: var(--primary);
    text-align: left;
    padding: 9px 10px;
    font-weight: 700;
  }
  table.compare td {
    border-bottom: 1px solid #E5EAF0;
    padding: 10px 10px;
    vertical-align: top;
  }
  table.compare tr:last-child td { border-bottom: 2px solid var(--primary); background: #F8FAFD; }
  .pred-badge { font-weight: 700; color: var(--primary); }
  .pred-best { font-weight: 700; color: var(--accent); }
  .bench-bar {
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    background: var(--white);
    border: 1px solid var(--border);
    padding: 10px 18px;
    font-size: 12.5px;
    color: var(--muted);
  }
  .bench-bar strong { color: var(--primary); }
  .foot-note { text-align: center; font-size: 11.5px; color: #8892A0; margin-top: 12px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="top-header">
    <h1>中文医疗问询意图识别与智能分诊原型系统</h1>
    <p>自然语言处理课程项目实时演示平台 · 基于 CBLUE KUAKE-QIC 公开基准（11 类临床意图，三代方法原理透明对照）</p>
  </div>

  <div class="panel">
    <div class="input-bar">
      <input id="queryInput" type="text" placeholder="请输入任意中文医疗问询..." value="我是半月膜损伤3度需要手术吗" />
      <button class="btn" id="runBtn" onclick="runPredict()">执行意图识别</button>
    </div>
    <div class="presets">
      <span>典型教学病例：</span>
      <button class="preset-btn" onclick="tryPreset(this.textContent)">我是半月膜损伤3度需要手术吗</button>
      <button class="preset-btn" onclick="tryPreset(this.textContent)">近视眼激光治疗有后遗症吗？</button>
      <button class="preset-btn" onclick="tryPreset(this.textContent)">孩子感冒了怎么会喘息呀？</button>
      <button class="preset-btn" onclick="tryPreset(this.textContent)">胎儿头骨9.65股骨8.2大概多少斤</button>
      <button class="preset-btn" onclick="tryPreset(this.textContent)">治疗失眠的中药喝了可以同时吃安眠药吗</button>
      <button class="preset-btn" onclick="tryPreset(this.textContent)">做无痛胃镜检查一般多少钱？</button>
    </div>
  </div>

  <div id="resultArea" style="display:none;">
    <div class="grid-2">
      <div class="panel">
        <div class="panel-title">一、主模型识别结论与导诊路由建议（MedBERT 医学预训练模型）</div>
        <div class="result-banner">
          <span id="mainLabel" class="intent-label">--</span>
          <span class="meta-line">置信度：<strong id="mainConf">--</strong> ｜ 推理耗时：<strong id="mainMs">--</strong></span>
        </div>
        <div class="route-box">
          <div style="font-weight:700; color:#1F3A60; margin-bottom:4px;" id="guideMod">推荐路由模块：--</div>
          <div style="color:#475569; margin-bottom:3px;" id="guideDesc">--</div>
          <div id="guideAct">--</div>
        </div>
        <div id="alertBox" class="alert-box"></div>
      </div>

      <div class="panel">
        <div class="panel-title">二、Top-4 候选意图概率分布</div>
        <div id="top4Bars"></div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-title">三、MedBERT 决策依据可视化（逐字遮挡重要度：颜色越深表示该字对分类贡献越大）</div>
      <div id="saliencyBox" class="saliency-box"></div>
    </div>

    <div class="panel">
      <div class="panel-title">四、三代 NLP 方法实时对照与中间计算过程拆解</div>
      <table class="compare">
        <thead>
          <tr>
            <th style="width:19%;">方法名称</th>
            <th style="width:14%;">预测意图</th>
            <th style="width:12%;">单条耗时</th>
            <th style="width:55%;">内部判别依据（中间特征 / 触发线索）</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>方法 1：关键词规则</strong><br><span style="font-size:11.5px; color:#5A6577;">分词 + 词典权重匹配</span></td>
            <td><span class="pred-badge" id="rLabel">--</span></td>
            <td id="rMs">--</td>
            <td id="rNote">--</td>
          </tr>
          <tr>
            <td><strong>方法 2：TF-IDF + 逻辑回归</strong><br><span style="font-size:11.5px; color:#5A6577;">1–3 字切片线性分类</span></td>
            <td><span class="pred-badge" id="lLabel">--</span></td>
            <td id="lMs">--</td>
            <td id="lNote">--</td>
          </tr>
          <tr>
            <td><strong>方法 3：MedBERT 医学模型</strong><br><span style="font-size:11.5px; color:#5A6577;">医学预训练上下文编码</span></td>
            <td><span class="pred-best" id="mLabel">--</span></td>
            <td id="mMs">--</td>
            <td id="mNote">--</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>

  <div class="bench-bar" id="benchBar"></div>
  <div class="foot-note">说明：本原型系统仅用于自然语言处理课程教学演示与算法机理验证，不作为实际临床医疗建议。</div>
</div>

<script>
function tryPreset(text) {
  document.getElementById('queryInput').value = text;
  runPredict();
}

async function loadBench() {
  try {
    const data = await (await fetch('/api/benchmark')).json();
    const m = data.models || {};
    if (m.rule && m.tfidf_lr && m.medbert) {
      document.getElementById('benchBar').innerHTML =
        `<span>锁定测试集（n=1,955）离线基准：</span>` +
        `<span>方法 1 关键词规则：<strong>Acc ${(m.rule.accuracy*100).toFixed(2)}% / Macro-F1 ${(m.rule.macro_f1*100).toFixed(2)}%</strong></span>` +
        `<span>方法 2 TF-IDF+LR：<strong>Acc ${(m.tfidf_lr.accuracy*100).toFixed(2)}% / Macro-F1 ${(m.tfidf_lr.macro_f1*100).toFixed(2)}%</strong></span>` +
        `<span>方法 3 MedBERT：<strong>Acc ${(m.medbert.accuracy*100).toFixed(2)}% / Macro-F1 ${(m.medbert.macro_f1*100).toFixed(2)}%</strong></span>`;
    }
  } catch (e) {}
}

async function runPredict() {
  const q = document.getElementById('queryInput').value.trim();
  if (!q) return;
  const btn = document.getElementById('runBtn');
  btn.textContent = '计算中...';
  btn.disabled = true;
  try {
    const resp = await fetch('/api/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({query: q})
    });
    const d = await resp.json();
    if (d.error) { alert(d.error); return; }

    document.getElementById('resultArea').style.display = 'block';
    const med = d.medbert;
    document.getElementById('mainLabel').textContent = med.label;
    document.getElementById('mainConf').textContent = (med.confidence * 100).toFixed(1) + '%';
    document.getElementById('mainMs').textContent = med.latency_ms + ' ms';
    document.getElementById('guideMod').textContent = '推荐导诊模块：' + med.guide.module;
    document.getElementById('guideDesc').textContent = '类别说明：' + med.guide.desc;
    document.getElementById('guideAct').textContent = '路由策略：' + med.guide.action;

    const ab = document.getElementById('alertBox');
    if (med.alert) { ab.textContent = med.alert; ab.style.display = 'block'; }
    else { ab.style.display = 'none'; }

    document.getElementById('top4Bars').innerHTML = med.top4.map(it => `
      <div class="bar-row">
        <div class="bar-head"><span>${it.label}</span><span><strong>${(it.prob*100).toFixed(1)}%</strong></span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${(it.prob*100).toFixed(1)}%;"></div></div>
      </div>
    `).join('');

    document.getElementById('saliencyBox').innerHTML = med.saliency.map(it => {
      const w = it.weight;
      const bg = w > 0.08 ? `rgba(184, 59, 59, ${(0.10 + 0.78 * w).toFixed(2)})` : '#FFFFFF';
      const fg = w > 0.58 ? '#FFFFFF' : '#1F2937';
      return `<span class="char-cell" style="background:${bg}; color:${fg};" title="遮挡重要度 ${(w*100).toFixed(0)}%">${it.char}</span>`;
    }).join('');

    document.getElementById('rLabel').textContent = d.rule.label;
    document.getElementById('rMs').textContent = d.rule.latency_ms + ' ms';
    document.getElementById('rNote').textContent = `分词：${d.rule.tokens.join(' / ')} ｜ ${d.rule.step_note}`;

    document.getElementById('lLabel').textContent = d.tfidf_lr.label + ` (${(d.tfidf_lr.confidence*100).toFixed(1)}%)`;
    document.getElementById('lMs').textContent = d.tfidf_lr.latency_ms + ' ms';
    document.getElementById('lNote').textContent = d.tfidf_lr.step_note;

    document.getElementById('mLabel').textContent = med.label + ` (${(med.confidence*100).toFixed(1)}%)`;
    document.getElementById('mMs').textContent = med.latency_ms + ' ms';
    document.getElementById('mNote').textContent = med.step_note;
  } finally {
    btn.textContent = '执行意图识别';
    btn.disabled = false;
  }
}

document.getElementById('queryInput').addEventListener('keydown', e => {
  if (e.key === 'Enter') runPredict();
});
loadBench();
runPredict();
</script>
</body>
</html>
"""


def make_handler(engine: TriageEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in {"/", "/index.html"}:
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/benchmark":
                self._send_json(engine.benchmark)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            if self.path == "/api/predict":
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                self._send_json(engine.analyze(str(data.get("query", ""))))
            else:
                self.send_response(404)
                self.end_headers()

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Medical Intent Triage Academic Prototype")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference mode")
    args = parser.parse_args()

    engine = TriageEngine(force_cpu=args.cpu)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print(f"\n============================================================")
    print(f"  中文医疗问询意图识别与智能分诊原型系统 已启动")
    print(f"  访问地址：{url}   （按 Ctrl+C 停止服务）")
    print(f"============================================================\n", flush=True)

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
