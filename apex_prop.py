#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
apex_prop.py
============
Single-file experimental pipeline for propagation-aware post-editing on the
APEX-VW corpus (Escribe et al., 2026).

It implements, in one runnable file:

  Engines
  -------
    raw_mt          : do-nothing floor (return the MT output unchanged)
    human_pe        : gold ceiling (return the human PE; upper bound only)
    fuzzy_tm        : Translation-Memory-style reuse over the observed prefix
    indicative_tb   : find/replace using the *indicative* starting term base
    edit_memory     : deterministic PEPr-style edit-pattern propagation
    llm_rules       : LLM induces explicit rules from the prefix -> apply
    rag_llm         : LLM rewrites each segment from retrieved prefix exemplars
    hybrid          : edit_memory proposes candidates, LLM validates/refines

  Evaluation
  ----------
    Quality      : TER, BLEU, chrF (sacrebleu), COMET (optional) vs human PE,
                   always reported as delta over the raw-MT floor,
                   with paired bootstrap significance + 95% CIs.
    Propagation  : fired-suggestion precision, coverage/recall against a mined
                   repeated-correction inventory, per-concept consistency gain,
                   and harm rate (segments pushed *away* from the human PE).
    Scenarios    : per-concept rendering counts for the paper's Scenario A / B.

  Design choices baked in (see the methodology discussion):
    * Propagation is SEQUENTIAL. Splits are within-document prefix -> suffix,
      never shuffled. Prefix fraction is swept to produce a learning curve.
    * The 215-term term base and 79 acronyms were derived *during/after* PE,
      so they are ORACLES for consistency scoring and are NOT given to any
      inference engine. Only a small indicative subset is legitimately
      "available at inference"; supply it with --indicative_tb or let the code
      take the first --indicative_n rows as a stand-in.

Dependencies
------------
    required : sacrebleu
    optional : transformers + torch (local HF models: Qwen / Llama / Mistral / Gemma)
               openai                (OpenAI-compatible endpoints, incl. served open models / GPT-5)
               unbabel-comet         (COMET; enable with --comet)

Examples
--------
    # deterministic engines only, sweep prefix sizes, no models needed
    python apex_prop.py --engines raw_mt fuzzy_tm indicative_tb edit_memory \
        --prefixes 0.25 0.5 0.75 --data apex_vw_src_mt_pe.csv \
        --termbase apex_vw_termbase.csv --acronyms apex_vw_acronyms.csv

    # add an LLM engine with a local HF model
    python apex_prop.py --engines edit_memory llm_rules hybrid \
        --llm_backend hf --llm_model Qwen/Qwen2.5-7B-Instruct --prefixes 0.5

    # try several open-weight models for the LLM engines
    for M in Qwen/Qwen2.5-7B-Instruct meta-llama/Llama-3.1-8B-Instruct mistralai/Mistral-7B-Instruct-v0.3; do
        python apex_prop.py --engines llm_rules --llm_backend hf --llm_model "$M" --tag "${M##*/}"
    done

    # dry run of the plumbing with no model at all
    python apex_prop.py --engines llm_rules rag_llm hybrid --llm_backend dummy
"""

import argparse
import csv
import difflib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- #
# Metrics dependency (required)                                               #
# --------------------------------------------------------------------------- #
try:
    import sacrebleu
    from sacrebleu.metrics import BLEU, CHRF, TER
except ImportError:  # pragma: no cover
    sys.exit("sacrebleu is required:  pip install sacrebleu")

_BLEU = BLEU(effective_order=True)
_CHRF = CHRF()
_TER = TER()


# =========================================================================== #
# 1. Data model                                                               #
# =========================================================================== #
@dataclass
class Segment:
    globalid: int
    docsegmentno: str
    source: str
    mt: str
    pe: str
    doc: int          # sourcetextid
    system: str       # mtsystem
    # filled by an engine at inference time:
    hyp: Optional[str] = None


def load_corpus(path: str) -> List[Segment]:
    """Load the main corpus, ordered by globalid so that document order is
    preserved even where docsegmentno is a split id like '389_x0020_a'."""
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    segs = [
        Segment(
            globalid=int(r["globalid"]),
            docsegmentno=r["docsegmentno"],
            source=r["source"],
            mt=r["targetmt"],
            pe=r["targetpe"],
            doc=int(r["sourcetextid"]),
            system=r["mtsystem"],
        )
        for r in rows
    ]
    segs.sort(key=lambda s: s.globalid)
    return segs


def load_term_pairs(path: str) -> List[Tuple[List[str], List[str]]]:
    """Read a term/acronym CSV whose cells are '|'-separated variant lists.
    Returns [(en_variants, es_variants), ...]."""
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        # first two columns regardless of header spelling / BOM
        keys = list(r.keys())
        en = [t.strip() for t in (r[keys[0]] or "").split("|") if t.strip()]
        es = [t.strip() for t in (r[keys[1]] or "").split("|") if t.strip()]
        if en and es:
            out.append((en, es))
    return out


def group_by_doc(segs: Sequence[Segment]) -> Dict[int, List[Segment]]:
    d: Dict[int, List[Segment]] = defaultdict(list)
    for s in segs:
        d[s.doc].append(s)
    for k in d:
        d[k].sort(key=lambda s: s.globalid)
    return d


def prefix_split(doc_segs: List[Segment], frac: float) -> Tuple[List[Segment], List[Segment]]:
    """First `frac` of the document = observed (already post-edited);
    remainder = test (to be propagated onto)."""
    k = max(1, int(round(len(doc_segs) * frac)))
    k = min(k, len(doc_segs) - 1) if len(doc_segs) > 1 else k
    return doc_segs[:k], doc_segs[k:]


# =========================================================================== #
# 2. Token / edit utilities (stdlib only)                                     #
# =========================================================================== #
_WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tok(s: str) -> List[str]:
    return _WORD.findall(s)


def detok(ts: Sequence[str]) -> str:
    out = ""
    for t in ts:
        if out and re.match(r"\w", t) and not re.match(r"[^\w\s]$", out[-1:]):
            out += " " + t
        elif out and re.match(r"[^\w\s]", t):
            out += t
        else:
            out += (" " if out else "") + t
    return out.strip()


def mine_edits(mt: str, pe: str) -> List[Tuple[str, str]]:
    """Token-level phrase edits (mt_span -> pe_span) via difflib opcodes.
    'equal' blocks are skipped. Insertions have empty lhs, deletions empty rhs."""
    a, b = tok(mt), tok(pe)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    edits = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        edits.append((detok(a[i1:i2]), detok(b[j1:j2])))
    return edits


def src_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(a=a.lower(), b=b.lower(), autojunk=False).ratio()


# =========================================================================== #
# 3. Repeated-correction inventory (gold for coverage) + consistency oracle   #
# =========================================================================== #
def repeated_correction_inventory(doc_segs: Sequence[Segment], min_support: int = 2
                                  ) -> Dict[Tuple[str, str], int]:
    """Edits (mt_span -> pe_span) that recur >= min_support times in the doc and
    where the mt_span maps to a single dominant pe_span (a genuine repeated,
    consistent correction). This is the gold set propagation should cover."""
    by_lhs: Dict[str, Counter] = defaultdict(Counter)
    for s in doc_segs:
        for lhs, rhs in mine_edits(s.mt, s.pe):
            if lhs.strip() and rhs.strip() and lhs.lower() != rhs.lower():
                by_lhs[lhs.lower()][rhs] += 1
    inv: Dict[Tuple[str, str], int] = {}
    for lhs, rhss in by_lhs.items():
        total = sum(rhss.values())
        rhs, cnt = rhss.most_common(1)[0]
        if total >= min_support and cnt / total >= 0.6:   # dominant, recurring
            inv[(lhs, rhs)] = cnt
    return inv


def concept_forms(term_pairs) -> Dict[str, List[str]]:
    """Map an English concept (its first variant) -> list of preferred Spanish
    surface forms (oracle). Used for consistency scoring / scenarios."""
    m: Dict[str, List[str]] = {}
    for en, es in term_pairs:
        m[en[0].lower()] = es
    return m


# =========================================================================== #
# 4. Engines                                                                  #
# =========================================================================== #
# An engine is a callable:  engine(prefix, test, ctx) -> None
# It sets seg.hyp for every seg in `test`.  `ctx` carries shared resources.

@dataclass
class Ctx:
    indicative_tb: List[Tuple[List[str], List[str]]] = field(default_factory=list)
    llm: Optional["LLMBackend"] = None
    apply_mode: str = "det"          # 'det' | 'llm' for rule application
    fuzzy_threshold: float = 0.80
    min_support: int = 2
    rule_min_support: int = 2
    rule_min_precision: float = 0.75


def eng_raw_mt(prefix, test, ctx):
    for s in test:
        s.hyp = s.mt


def eng_human_pe(prefix, test, ctx):
    for s in test:
        s.hyp = s.pe


def _apply_replacements(text: str, rules: List[Tuple[str, str]]) -> str:
    """Case-insensitive, longest-first, word-boundary-aware surface replacement."""
    for lhs, rhs in sorted(rules, key=lambda r: -len(r[0])):
        if not lhs.strip():
            continue
        pat = re.compile(r"(?<!\w)" + re.escape(lhs) + r"(?!\w)", re.IGNORECASE | re.UNICODE)
        text = pat.sub(lambda m: _match_case(m.group(0), rhs), text)
    return text


def _match_case(orig: str, repl: str) -> str:
    if orig.isupper():
        return repl.upper()
    if orig[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def eng_indicative_tb(prefix, test, ctx):
    """Find/replace using only the indicative starting term base. If an English
    term appears in the source, force its preferred Spanish form into the MT."""
    for s in test:
        out = s.mt
        for en_vars, es_vars in ctx.indicative_tb:
            if any(re.search(r"(?<!\w)" + re.escape(e) + r"(?!\w)", s.source, re.I) for e in en_vars):
                preferred = es_vars[0]
                # replace any other listed ES variant with the preferred one
                out = _apply_replacements(out, [(v, preferred) for v in es_vars[1:]])
        s.hyp = out


def eng_fuzzy_tm(prefix, test, ctx):
    """Trados-style TM reuse: if a test source is >= threshold similar to an
    observed source, reuse that segment's PE; else keep MT. Token prefilter for speed."""
    obs = [(set(tok(s.source.lower())), s.source, s.pe) for s in prefix]
    for s in test:
        q = set(tok(s.source.lower()))
        best_r, best_pe = 0.0, None
        for qset, osrc, ope in obs:
            if not q or len(q & qset) / max(1, len(q | qset)) < 0.4:
                continue
            r = src_similarity(s.source, osrc)
            if r > best_r:
                best_r, best_pe = r, ope
        s.hyp = best_pe if (best_pe is not None and best_r >= ctx.fuzzy_threshold) else s.mt


def eng_edit_memory(prefix, test, ctx):
    """Deterministic PEPr-style propagation (modernised AREA-style).
    Mine recurring mt_span -> pe_span rules from the observed prefix, keep the
    high-support / high-precision ones, re-apply them to unseen MT."""
    by_lhs: Dict[str, Counter] = defaultdict(Counter)
    for s in prefix:
        for lhs, rhs in mine_edits(s.mt, s.pe):
            if lhs.strip() and rhs.strip():
                by_lhs[lhs.lower()][rhs] += 1
    rules: List[Tuple[str, str]] = []
    for lhs, rhss in by_lhs.items():
        total = sum(rhss.values())
        rhs, cnt = rhss.most_common(1)[0]
        if total >= ctx.rule_min_support and cnt / total >= ctx.rule_min_precision:
            rules.append((lhs, rhs))
    for s in test:
        s.hyp = _apply_replacements(s.mt, rules)


# ---- LLM-backed engines --------------------------------------------------- #
def _induce_rules_llm(prefix, ctx) -> List[dict]:
    """Ask the LLM to read observed (source, MT, PE) triples and emit explicit,
    reusable propagation rules as JSON. Rules carry scope + confidence so that
    application can be gated (a rule that fires wrongly is worse than no rule)."""
    examples = []
    for s in prefix:
        if s.mt.strip() != s.pe.strip():
            examples.append({"source": s.source, "mt": s.mt, "pe": s.pe})
    examples = examples[:120]   # keep the prompt bounded
    system = (
        "You are a bilingual EN>ES post-editing assistant. From observed "
        "machine-translation corrections, induce REUSABLE rules that fix "
        "recurring lexical/terminology errors. Prefer high precision: only "
        "emit a rule you would trust to fire automatically on unseen text. "
        "Return ONLY JSON, no prose."
    )
    user = (
        "Observed corrections (source / MT / human post-edit):\n"
        + json.dumps(examples, ensure_ascii=False, indent=0)
        + "\n\nReturn a JSON list of rules, each:\n"
        '{"mt_form": "...", "pe_form": "...", '
        '"variants": ["morphological variants of mt_form to also replace"], '
        '"scope": "term|always|context", "confidence": 0.0-1.0}\n'
        "Only include rules with clear, repeated evidence."
    )
    raw = ctx.llm.chat(system, user)
    rules = _safe_json_list(raw)
    clean = []
    for r in rules:
        if isinstance(r, dict) and r.get("mt_form") and r.get("pe_form"):
            r.setdefault("variants", [])
            r.setdefault("scope", "term")
            r.setdefault("confidence", 0.5)
            clean.append(r)
    return clean


def _rules_to_replacements(rules: List[dict], min_conf: float = 0.5) -> List[Tuple[str, str]]:
    reps = []
    for r in rules:
        if float(r.get("confidence", 0)) < min_conf:
            continue
        forms = [r["mt_form"]] + list(r.get("variants", []))
        for f in forms:
            if f and f.strip():
                reps.append((f, r["pe_form"]))
    return reps


def eng_llm_rules(prefix, test, ctx):
    """LLM induces explicit rules from the prefix; apply to the suffix either
    deterministically (transparent) or via the LLM (morphology-robust)."""
    rules = _induce_rules_llm(prefix, ctx)
    reps = _rules_to_replacements(rules)
    if ctx.apply_mode == "det" or ctx.llm is None:
        for s in test:
            s.hyp = _apply_replacements(s.mt, reps)
    else:
        rule_txt = json.dumps(rules, ensure_ascii=False)
        sysmsg = ("Apply the given EN>ES post-editing rules to the MT output. "
                  "Fire a rule only when it clearly applies. Keep everything "
                  "else identical. Return ONLY the corrected Spanish segment.")
        for s in test:
            s.hyp = ctx.llm.chat(
                sysmsg,
                f"RULES:\n{rule_txt}\n\nSOURCE: {s.source}\nMT: {s.mt}\nCorrected:"
            ).strip() or s.mt
    ctx._last_rules = rules  # exposed for inspection/logging


def eng_rag_llm(prefix, test, ctx):
    """Retrieval-augmented in-context propagation: for each test segment, fetch
    the most similar observed (source, MT, PE) triples and let the LLM reuse
    those decisions. No explicit rules -> tests implicit vs explicit propagation."""
    obs = [(set(tok(s.source.lower())), s) for s in prefix]
    sysmsg = ("You are an EN>ES post-editor. Using how similar prior segments "
              "were corrected, correct the new MT output consistently, "
              "especially terminology. Return ONLY the corrected Spanish.")
    for s in test:
        q = set(tok(s.source.lower()))
        scored = []
        for qset, o in obs:
            j = len(q & qset) / max(1, len(q | qset))
            if j > 0:
                scored.append((j, o))
        scored.sort(key=lambda x: -x[0])
        shots = scored[:5]
        demo = "\n".join(
            f"- SOURCE: {o.source}\n  MT: {o.mt}\n  PE: {o.pe}" for _, o in shots
        ) or "(no similar prior segments)"
        s.hyp = ctx.llm.chat(
            sysmsg,
            f"Similar prior corrections:\n{demo}\n\nNew segment:\nSOURCE: {s.source}\nMT: {s.mt}\nCorrected:"
        ).strip() or s.mt


def eng_hybrid(prefix, test, ctx):
    """edit_memory proposes deterministic candidates; the LLM validates/refines,
    preserving rule precision while letting the LLM handle harder contexts."""
    # 1) deterministic proposals from the prefix
    by_lhs: Dict[str, Counter] = defaultdict(Counter)
    for s in prefix:
        for lhs, rhs in mine_edits(s.mt, s.pe):
            if lhs.strip() and rhs.strip():
                by_lhs[lhs.lower()][rhs] += 1
    reps = []
    for lhs, rhss in by_lhs.items():
        total = sum(rhss.values())
        rhs, cnt = rhss.most_common(1)[0]
        if total >= ctx.rule_min_support and cnt / total >= ctx.rule_min_precision:
            reps.append((lhs, rhs))
    sysmsg = ("You are an EN>ES post-editor. A rule-based component proposes a "
              "corrected segment. Accept it if correct; fix it if the rules "
              "over- or under-applied. Return ONLY the final Spanish segment.")
    for s in test:
        proposal = _apply_replacements(s.mt, reps)
        if ctx.llm is None:
            s.hyp = proposal
            continue
        s.hyp = ctx.llm.chat(
            sysmsg,
            f"SOURCE: {s.source}\nMT: {s.mt}\nRULE-BASED PROPOSAL: {proposal}\nFinal:"
        ).strip() or proposal


ENGINES: Dict[str, Callable] = {
    "raw_mt": eng_raw_mt,
    "human_pe": eng_human_pe,
    "fuzzy_tm": eng_fuzzy_tm,
    "indicative_tb": eng_indicative_tb,
    "edit_memory": eng_edit_memory,
    "llm_rules": eng_llm_rules,
    "rag_llm": eng_rag_llm,
    "hybrid": eng_hybrid,
}
LLM_ENGINES = {"llm_rules", "rag_llm", "hybrid"}


# =========================================================================== #
# 5. LLM backends (Qwen / Llama / Mistral / Gemma / GPT-5 / dummy)            #
# =========================================================================== #
class LLMBackend:
    def chat(self, system: str, user: str) -> str:  # pragma: no cover
        raise NotImplementedError


class DummyBackend(LLMBackend):
    """No model. Returns '[]' for rule induction and echoes MT otherwise, so the
    full pipeline runs end-to-end for plumbing tests."""
    def chat(self, system, user):
        if "Return a JSON list of rules" in user:
            return "[]"
        m = re.search(r"MT:\s*(.*)", user)
        return m.group(1).strip() if m else ""


class HFBackend(LLMBackend):
    """Local Hugging Face model via chat template. Works for Qwen2.5-Instruct,
    Llama-3.x-Instruct, Mistral-Instruct, Gemma-Instruct, etc."""
    def __init__(self, model: str, max_new_tokens: int = 512,
                 temperature: float = 0.0, dtype: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=("auto" if dtype == "auto" else getattr(torch, dtype)),
            device_map="auto",
        )
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def chat(self, system, user):
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0, temperature=max(self.temperature, 1e-5),
                pad_token_id=self.tok.eos_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[1]:]
        return self.tok.decode(gen, skip_special_tokens=True)


class OpenAIBackend(LLMBackend):
    """OpenAI-compatible endpoint. Use for GPT-5 (comparison point) or for any
    open-weight model served behind an OpenAI-compatible API (vLLM, TGI, ...)."""
    def __init__(self, model: str, base_url: Optional[str] = None,
                 api_key_env: str = "OPENAI_API_KEY", temperature: float = 0.0):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=os.environ.get(api_key_env, "EMPTY"))
        self.model = model
        self.temperature = temperature

    def chat(self, system, user):
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            temperature=self.temperature,
        )
        return r.choices[0].message.content or ""


def build_backend(kind: str, model: str, base_url: Optional[str],
                  temperature: float) -> Optional[LLMBackend]:
    if kind == "none":
        return None
    if kind == "dummy":
        return DummyBackend()
    if kind == "hf":
        return HFBackend(model, temperature=temperature)
    if kind == "openai":
        return OpenAIBackend(model, base_url=base_url, temperature=temperature)
    raise ValueError(f"unknown backend {kind}")


def _safe_json_list(raw: str) -> list:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        return []
    try:
        v = json.loads(m.group(0))
        return v if isinstance(v, list) else []
    except json.JSONDecodeError:
        return []


# =========================================================================== #
# 6. Evaluation                                                               #
# =========================================================================== #
def _corpus_scores(hyps: List[str], refs: List[str]) -> Dict[str, float]:
    return {
        "TER": _TER.corpus_score(hyps, [refs]).score,
        "BLEU": _BLEU.corpus_score(hyps, [refs]).score,
        "chrF": _CHRF.corpus_score(hyps, [refs]).score,
    }


def _sent_ter(h: str, r: str) -> float:
    return _TER.sentence_score(h, [r]).score


def paired_bootstrap(hyp_a: List[str], hyp_b: List[str], refs: List[str],
                     n: int = 1000, seed: int = 13) -> Dict[str, float]:
    """Paired bootstrap on TER: how often does B beat A, + mean TER delta CI.
    (B is the engine, A is the raw-MT floor.)"""
    rng = random.Random(seed)
    N = len(refs)
    a = [_sent_ter(hyp_a[i], refs[i]) for i in range(N)]
    b = [_sent_ter(hyp_b[i], refs[i]) for i in range(N)]
    deltas = []
    wins = 0
    for _ in range(n):
        idx = [rng.randrange(N) for _ in range(N)]
        da = sum(a[i] for i in idx) / N
        db = sum(b[i] for i in idx) / N
        deltas.append(db - da)          # negative = engine improves (lower TER)
        wins += db < da
    deltas.sort()
    return {
        "ter_delta_mean": sum(deltas) / n,
        "ter_delta_lo": deltas[int(0.025 * n)],
        "ter_delta_hi": deltas[int(0.975 * n)],
        "p_better": wins / n,
    }


def propagation_metrics(test: List[Segment], inv: Dict[Tuple[str, str], int]
                        ) -> Dict[str, float]:
    """Fired-suggestion precision, harm rate, and coverage/recall of the mined
    repeated-correction inventory."""
    fired = moved_right = moved_wrong = harmed = changed = 0
    for s in test:
        h, mt, pe = s.hyp or s.mt, s.mt, s.pe
        if h.strip() != mt.strip():
            changed += 1
            d_mt = _sent_ter(mt, pe)
            d_hy = _sent_ter(h, pe)
            if d_hy < d_mt - 1e-9:
                moved_right += 1
            elif d_hy > d_mt + 1e-9:
                moved_wrong += 1
                harmed += 1
        fired += 1
    # coverage: of gold repeated corrections whose lhs appears in test MT,
    # how many are actually realised in the hypotheses?
    applicable = covered = 0
    joined_mt = " \n ".join(s.mt.lower() for s in test)
    joined_hy = " \n ".join((s.hyp or s.mt).lower() for s in test)
    for (lhs, rhs), _c in inv.items():
        if lhs in joined_mt:
            applicable += 1
            if rhs.lower() in joined_hy and lhs not in _strip_covered(joined_hy, lhs, rhs):
                covered += 1
    return {
        "changed_segments": changed,
        "prop_precision": (moved_right / changed) if changed else float("nan"),
        "harm_rate": harmed / max(1, len(test)),
        "coverage_recall": (covered / applicable) if applicable else float("nan"),
        "n_applicable_rules": applicable,
    }


def _strip_covered(hay: str, lhs: str, rhs: str) -> str:
    # crude: consider covered only if the wrong lhs no longer dominates
    return hay if hay.count(lhs) > hay.count(rhs.lower()) else ""


def consistency_gain(test: List[Segment], concepts: Dict[str, List[str]],
                     source_index: Dict[str, str]) -> List[dict]:
    """Per concept, share of occurrences rendered in the preferred (oracle) form
    in MT vs hypothesis vs PE, over test segments whose source mentions it."""
    rows = []
    for en, es_forms in concepts.items():
        preferred = es_forms[0].lower()
        variants = [v.lower() for v in es_forms]
        rel = [s for s in test if en in s.source.lower()]
        if len(rel) < 3:
            continue

        def share(getter):
            hit = tot = 0
            for s in rel:
                text = getter(s).lower()
                if any(v in text for v in variants) or preferred in text:
                    tot += 1
                    if preferred in text:
                        hit += 1
            return (hit / tot) if tot else float("nan")

        rows.append({
            "concept": en, "n": len(rel),
            "mt_pref": share(lambda s: s.mt),
            "hyp_pref": share(lambda s: s.hyp or s.mt),
            "pe_pref": share(lambda s: s.pe),
        })
    return rows


def scenario_report(doc_segs: List[Segment], concept: str, engine_hyps: Dict[int, str]
                    ) -> dict:
    """Rendering-count table for a concept in a document (Scenario A/B style)."""
    def counts(getter):
        c = Counter()
        for s in doc_segs:
            if concept in s.source.lower():
                # count noun-phrase-ish Spanish renderings crudely by scanning
                c["_segments_with_concept"] += 1
        return c
    return {"concept": concept, "doc": doc_segs[0].doc,
            "segments_with_concept": sum(1 for s in doc_segs if concept in s.source.lower())}


# =========================================================================== #
# 7. Experiment runner                                                        #
# =========================================================================== #
def run(engine_name: str, corpus: List[Segment], ctx: Ctx, frac: float
        ) -> Tuple[Dict[str, float], List[Segment], Dict[str, float]]:
    """Run one engine at one prefix fraction across all documents; return
    corpus-level quality, the scored test segments, and propagation metrics."""
    engine = ENGINES[engine_name]
    docs = group_by_doc(corpus)
    all_test: List[Segment] = []
    prop_acc = Counter()
    prop_den = Counter()

    for doc_id, segs in docs.items():
        # fresh copies so hyps don't leak across engines
        segs = [Segment(**{**s.__dict__, "hyp": None}) for s in segs]
        prefix, test = prefix_split(segs, frac)
        engine(prefix, test, ctx)
        for s in test:
            if s.hyp is None:
                s.hyp = s.mt
        all_test.extend(test)

        inv = repeated_correction_inventory(segs, ctx.min_support)
        pm = propagation_metrics(test, inv)
        for k, v in pm.items():
            if isinstance(v, (int, float)) and v == v:  # skip NaN
                prop_acc[k] += v * (len(test) if "rate" in k else 1)
                prop_den[k] += (len(test) if "rate" in k else 1)

    hyps = [s.hyp for s in all_test]
    refs = [s.pe for s in all_test]
    quality = _corpus_scores(hyps, refs)
    prop = {k: prop_acc[k] / max(1, prop_den[k]) for k in prop_acc}
    return quality, all_test, prop


def main():
    ap = argparse.ArgumentParser(description="APEX-VW propagation experiments (single file)")
    ap.add_argument("--data", default="apex_vw_src_mt_pe.csv")
    ap.add_argument("--termbase", default="apex_vw_termbase.csv")
    ap.add_argument("--acronyms", default="apex_vw_acronyms.csv")
    ap.add_argument("--engines", nargs="+", default=["raw_mt", "fuzzy_tm",
                    "indicative_tb", "edit_memory"], choices=list(ENGINES))
    ap.add_argument("--prefixes", nargs="+", type=float, default=[0.25, 0.5, 0.75])
    ap.add_argument("--indicative_tb", default=None,
                    help="CSV of the *indicative* starting TB. If omitted, first "
                         "--indicative_n rows of --termbase are used as a stand-in.")
    ap.add_argument("--indicative_n", type=int, default=21)
    ap.add_argument("--llm_backend", default="none",
                    choices=["none", "dummy", "hf", "openai"])
    ap.add_argument("--llm_model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--apply_mode", default="det", choices=["det", "llm"])
    ap.add_argument("--fuzzy_threshold", type=float, default=0.80)
    ap.add_argument("--comet", action="store_true")
    ap.add_argument("--scenario", nargs="*", default=["virtual ward"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="apex_prop_results.json")
    args = ap.parse_args()

    corpus = load_corpus(args.data)
    term_pairs = load_term_pairs(args.termbase) if os.path.exists(args.termbase) else []
    acr_pairs = load_term_pairs(args.acronyms) if os.path.exists(args.acronyms) else []
    oracle_concepts = concept_forms(term_pairs + acr_pairs)

    if args.indicative_tb and os.path.exists(args.indicative_tb):
        indicative = load_term_pairs(args.indicative_tb)
    else:
        indicative = term_pairs[:args.indicative_n]   # stand-in only
        print(f"[warn] no --indicative_tb given; using first {args.indicative_n} "
              f"termbase rows as an indicative stand-in.", file=sys.stderr)

    need_llm = any(e in LLM_ENGINES for e in args.engines)
    backend = build_backend(args.llm_backend, args.llm_model, args.base_url,
                            args.temperature) if need_llm else None
    if need_llm and backend is None:
        sys.exit("LLM engine selected but --llm_backend is 'none'.")

    ctx = Ctx(indicative_tb=indicative, llm=backend, apply_mode=args.apply_mode,
              fuzzy_threshold=args.fuzzy_threshold)

    comet_model = None
    if args.comet:
        try:
            from comet import download_model, load_from_checkpoint
            comet_model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
        except Exception as e:  # pragma: no cover
            print(f"[warn] COMET unavailable: {e}", file=sys.stderr)

    results = []
    # precompute the raw-MT floor per prefix for significance testing
    floor_hyps: Dict[float, List[str]] = {}
    floor_refs: Dict[float, List[str]] = {}

    for frac in args.prefixes:
        q0, test0, _ = run("raw_mt", corpus, ctx, frac)
        floor_hyps[frac] = [s.hyp for s in test0]
        floor_refs[frac] = [s.pe for s in test0]

        for eng in args.engines:
            quality, test, prop = run(eng, corpus, ctx, frac)
            hyps = [s.hyp for s in test]
            refs = [s.pe for s in test]

            entry = {"engine": eng, "prefix": frac, "tag": args.tag,
                     "n_test": len(test), **quality, **prop}

            if eng != "raw_mt":
                entry.update(paired_bootstrap(floor_hyps[frac], hyps, refs))

            if comet_model is not None:
                srcs = [s.source for s in test]
                data = [{"src": s, "mt": h, "ref": r}
                        for s, h, r in zip(srcs, hyps, refs)]
                entry["COMET"] = comet_model.predict(data, batch_size=32,
                                                     progress_bar=False).system_score

            # consistency gain (oracle concepts) over the test set
            src_index = {s.source: s.pe for s in test}
            cg = consistency_gain(test, oracle_concepts, src_index)
            entry["consistency_top"] = sorted(
                cg, key=lambda r: (r["pe_pref"] - r["hyp_pref"]), reverse=True)[:5]

            results.append(entry)
            print(f"[{args.tag or eng}] prefix={frac:>4}  "
                  f"TER={quality['TER']:5.2f} BLEU={quality['BLEU']:5.2f} "
                  f"chrF={quality['chrF']:5.2f}  "
                  f"prop_P={prop.get('prop_precision', float('nan')):.2f} "
                  f"harm={prop.get('harm_rate', float('nan')):.3f} "
                  f"cov={prop.get('coverage_recall', float('nan')):.2f}")

    # scenario reports (concept rendering distribution per document)
    scen = []
    docs = group_by_doc(corpus)
    for concept in args.scenario:
        for doc_id, segs in docs.items():
            n = sum(1 for s in segs if concept.lower() in s.source.lower())
            if n >= 5:
                scen.append({"concept": concept, "doc": doc_id, "occurrences": n,
                             "mt_forms": _concept_render_counts(segs, concept, "mt"),
                             "pe_forms": _concept_render_counts(segs, concept, "pe")})

    json.dump({"results": results, "scenarios": scen}, open(args.out, "w"),
              ensure_ascii=False, indent=2)
    print(f"\nWrote {args.out}  ({len(results)} rows, {len(scen)} scenario entries)")


def _concept_render_counts(segs, concept, field_name, top=6):
    """Approximate the competing Spanish renderings of a concept by collecting
    the noun phrases that co-occur with '... virtual' style patterns. Heuristic
    but reproduces the Scenario A/B rendering tables well enough to inspect."""
    pat = re.compile(r"\b([a-záéíóúñ]+(?:\s+[a-záéíóúñ]+){0,3}\s+virtual(?:es)?)\b", re.I)
    c = Counter()
    for s in segs:
        if concept.lower() in s.source.lower():
            text = getattr(s, field_name)
            for m in pat.findall(text):
                c[m.lower().strip()] += 1
    return c.most_common(top)


if __name__ == "__main__":
    main()