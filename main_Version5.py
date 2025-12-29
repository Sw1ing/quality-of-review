# main.py
"""
核心实现：提供错别字、逻辑性、完整性检测与模型加载函数。
设计为可被 fastApi.py 与评估脚本导入调用。
"""
from typing import List, Dict, Tuple, Optional
import difflib
import re
import os

# NLP libs
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

# pycorrector
try:
    from pycorrector import correct as pycorrector_correct
    HAS_PYCORRECTOR_FUNC = True
except Exception:
    HAS_PYCORRECTOR_FUNC = False
try:
    from pycorrector import Corrector
except Exception:
    Corrector = None

# ---------- 配置 ----------
NLI_MODEL = os.getenv("NLI_MODEL", "joeddav/xlm-roberta-large-xnli")
SENTENCE_MODEL = os.getenv("SENTENCE_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

DEFAULT_CHECKLIST = [
    "问题描述/背景",
    "改动内容（具体说明）",
    "改动原因或依据",
    "预期影响/范围",
    "优先级或建议的实施顺序",
    "测试或验证方法",
]

NLI_CONTRADICTION_THRESHOLD = float(os.getenv("NLI_CONTRADICTION_THRESHOLD", 0.7))
COMPLETENESS_SIM_THRESHOLD = float(os.getenv("COMPLETENESS_SIM_THRESHOLD", 0.55))
TYPO_CONFIDENCE = float(os.getenv("TYPO_CONFIDENCE", 0.8))

# ---------- 辅助函数 ----------
def split_sentences_chinese(text: str) -> List[Tuple[str,int,int]]:
    if not text:
        return []
    sentence_end = re.compile(r'(?<=。|！|\!|\.|？|\?)\s*')
    parts = sentence_end.split(text)
    results = []
    idx = 0
    for p in parts:
        if not p:
            continue
        start = text.find(p, idx)
        end = start + len(p)
        results.append((p.strip(), start, end))
        idx = end
    return results

def char_diffs(original: str, corrected: str) -> List[Tuple[int,int,str,str]]:
    seqm = difflib.SequenceMatcher(None, original, corrected)
    diffs = []
    for tag, i1, i2, j1, j2 in seqm.get_opcodes():
        if tag != 'equal':
            diffs.append((i1, i2, original[i1:i2], corrected[j1:j2]))
    return diffs

def is_suggestion_text(s: str) -> bool:
    heuristics = ["请", "建议", "补充", "存在矛盾", "确认", "请将", "请删除", "需", "应", "请注意"]
    return any(k in s for k in heuristics)

# ---------- 模型加载 ----------
def load_models(nli_model_name: str = NLI_MODEL, sentence_model_name: str = SENTENCE_MODEL):
    """
    加载 NLI tokenizer+model 与 sentence-transformers 模型。
    返回 (nli_tokenizer, nli_model, device, sent_model, corrector_instance)
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # NLI
    tokenizer = AutoTokenizer.from_pretrained(nli_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(nli_model_name).to(device)
    # sentence model
    sent_model = SentenceTransformer(sentence_model_name)
    # pycorrector corrector
    corrector = None
    if Corrector is not None:
        try:
            corrector = Corrector()
        except Exception:
            corrector = None
    return tokenizer, model, device, sent_model, corrector

# ---------- typo 检测 ----------
def detect_typos(text: str, corrector=None) -> List[Dict]:
    corrected = text
    details = {}
    try:
        if HAS_PYCORRECTOR_FUNC:
            res = pycorrector_correct(text)
            # pycorrector.correct may return (corrected, detail) or str
            if isinstance(res, tuple) and len(res) >= 1:
                corrected = res[0]
                details = {"corrector_result": res[1] if len(res) > 1 else None}
            elif isinstance(res, str):
                corrected = res
        elif corrector is not None and hasattr(corrector, "correct"):
            out = corrector.correct(text)
            if isinstance(out, dict):
                corrected = out.get("text", text)
                details = out
            elif isinstance(out, str):
                corrected = out
    except Exception:
        corrected = text
        details = {}

    diffs = char_diffs(text, corrected)
    results = []
    for (s,e,orig,corr) in diffs:
        results.append({
            "type": "typo",
            "span": [s, e],
            "text": orig,
            "suggestion": corr,
            "confidence": TYPO_CONFIDENCE,
            "detail": {"corrected_full_text": corrected, **({"corrector_detail": details} if details else {})}
        })
    return results

# ---------- NLI/Logic 检测 ----------
def nli_contradiction_score(sent_a: str, sent_b: str, tokenizer, model, device='cpu') -> dict:
    encoded = tokenizer(sent_a, sent_b, truncation=True, padding=True, return_tensors='pt').to(device)
    with torch.no_grad():
        outputs = model(**encoded)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1).cpu().numpy()[0].tolist()
    id2label = getattr(model.config, "id2label", None)
    raw = {}
    contradiction_score = 0.0
    if isinstance(id2label, dict):
        for idx, p in enumerate(probs):
            label = id2label.get(idx, str(idx)).upper()
            raw[label] = float(p)
            if "CONTRADICTION" in label:
                contradiction_score = float(p)
    else:
        raw = {str(i): float(p) for i,p in enumerate(probs)}
        if len(probs) == 3:
            contradiction_score = float(probs[-1])
    return {"contradiction_score": float(contradiction_score), "raw": raw, "probs": probs}

def detect_logical_issues(modifications: str, shortcomings: str, nli_tokenizer, nli_model, device='cpu') -> List[Dict]:
    results = []
    sents_mod = split_sentences_chinese(modifications)
    sents_short = split_sentences_chinese(shortcomings)
    for sent_a, sa, ea in sents_mod:
        for sent_b, sb, eb in sents_short:
            try:
                res = nli_contradiction_score(sent_a, sent_b, nli_tokenizer, nli_model, device)
            except Exception:
                continue
            contradiction_score = res.get("contradiction_score", 0.0)
            if os.getenv("DEBUG_NLI", "0") == "1":
                print(f"NLI pair A:{sent_a}\nB:{sent_b}\nraw:{res.get('raw')}\n")
            if contradiction_score > 0 and contradiction_score >= NLI_CONTRADICTION_THRESHOLD:
                results.append({
                    "type": "logic",
                    "span": [sa, eb],
                    "text": f"{sent_a} || {sent_b}",
                    "suggestion": "句子间存在矛盾，请确认或补充上下文说明。",
                    "confidence": float(contradiction_score),
                    "detail": {"nli_raw": res.get("raw"), "probs": res.get("probs")}
                })
    return results

# ---------- 完整性检测 ----------
def detect_completeness(full_text: str, checklist: Optional[List[str]], sent_model) -> List[Dict]:
    if checklist is None:
        checklist = DEFAULT_CHECKLIST
    sentences_meta = split_sentences_chinese(full_text)
    sentences = [s for s,_,_ in sentences_meta]
    results = []
    if len(sentences) == 0:
        for item in checklist:
            results.append({
                "type": "completeness",
                "span": [0,0],
                "text": item,
                "suggestion": "未发现相关说明，请补充。",
                "confidence": 0.0,
                "detail": {}
            })
        return results

    sent_embs = sent_model.encode(sentences, convert_to_tensor=True)
    for item in checklist:
        item_emb = sent_model.encode(item, convert_to_tensor=True)
        sims = util.cos_sim(item_emb, sent_embs)[0].cpu().tolist()
        max_sim = max(sims) if sims else 0.0
        best_idx = sims.index(max_sim) if sims else -1
        if max_sim < COMPLETENESS_SIM_THRESHOLD:
            span = [0,0]
            best_sentence = ""
            if best_idx >= 0 and best_idx < len(sentences_meta):
                s, start, end = sentences_meta[best_idx]
                if is_suggestion_text(s):
                    span = [0,0]
                    best_sentence = s
                else:
                    span = [start, end]
                    best_sentence = s
            results.append({
                "type": "completeness",
                "span": span,
                "text": item,
                "suggestion": "可能缺失或描述不足，请补充对应要点。",
                "confidence": float(max_sim),
                "detail": {"best_match_idx": best_idx, "best_sentence": best_sentence}
            })
    return results

# ---------- 统一入口 ----------
def analyze_review(modifications: str, shortcomings: str,
                   nli_tokenizer=None, nli_model=None, nli_device='cpu',
                   sent_model=None, corrector=None, checklist: Optional[List[str]]=None) -> List[Dict]:
    full_text = modifications.strip() + "\n" + shortcomings.strip()
    typos = detect_typos(full_text, corrector)
    logic_issues = []
    if nli_tokenizer is not None and nli_model is not None:
        logic_issues = detect_logical_issues(modifications, shortcomings, nli_tokenizer, nli_model, device=nli_device)
    completeness_issues = []
    if sent_model is not None:
        completeness_issues = detect_completeness(full_text, checklist, sent_model)
    results = typos + logic_issues + completeness_issues
    results.sort(key=lambda x: x.get('type',''))
    return results

# simple demo when run directly
if __name__ == "__main__":
    mods = "修改意见：请将第三段的算法改为快速排序，并注明时间复杂度为O(nlogn)。此外，增加测试用例。"
    shorts = "不足之处：没有说明为什么选择快速排序；测试没有覆盖边界情况；时间复杂度仅写成 O(nlogn) 但未给出证明。"
    tokenizer, model, device, sent_model, corrector = load_models()
    res = analyze_review(mods, shorts, tokenizer, model, device, sent_model, corrector)
    import json
    print(json.dumps(res, ensure_ascii=False, indent=2))