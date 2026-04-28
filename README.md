# Feedback Analyzer
## Use feat/slm branch
A multi-model NLP pipeline that classifies, categorizes, and summarizes user feedback — using a cost-conscious routing system to decide between rule-based processing and LLM analysis.

---

## The Core Idea

Not all feedback needs an LLM. Sending every review through GPT is slow and expensive.

This pipeline runs a **decision waterfall** — each piece of feedback is evaluated against a series of gates before any expensive model is called. Simple, clean feedback takes the cheap path. Ambiguous, critical, or sarcastic feedback gets routed to the LLM.

---

## Routing Waterfall

```
Input Text
    │
    ▼
┌─────────────────────────────────────┐
│  VADER Sentiment Analysis           │  ← Always runs (fast)
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  RoBERTa Irony Detection            │  ← Always runs (needed for routing)
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│  Gate 1 — Danger Keywords                               │
│  crash / freeze / data loss / login failure / etc.      │
│  → LLM (rules cannot distinguish context)               │
└─────────────────────────────────────────────────────────┘
    │ no match
    ▼
┌─────────────────────────────────────────────────────────┐
│  Gate 2 — Sarcasm Clash                                 │
│  VADER says positive + RoBERTa confident about irony    │
│  → LLM (sentiment label is unreliable)                  │
└─────────────────────────────────────────────────────────┘
    │ no match
    ▼
┌─────────────────────────────────────────────────────────┐
│  Gate 3 — Low Confidence                                │
│  VADER compound score too weak to trust                 │
│  → LLM (ambiguous feedback, rules would guess)          │
└─────────────────────────────────────────────────────────┘
    │ no match
    ▼
┌─────────────────────────────────────────────────────────┐
│  Gate 4 — Rules Path                                    │
│  spaCy keyword extraction + category matching           │
│  → Fast, deterministic, zero LLM cost                  │
└─────────────────────────────────────────────────────────┘
    │
    ▼
Normalized Output (consistent shape regardless of path)
```

---

## Why This Routing Order Matters

| Gate | Reason for Position |
|------|-------------------|
| Danger keywords first | Critical failures must reach the LLM — no rule can distinguish "the app crashed" from "my car crashed while using the app" |
| Sarcasm second | VADER labels sarcasm as positive — catching this before the confidence gate prevents a wrong label leaking through |
| Low confidence third | Only checked after sarcasm — if irony is already confirmed, we don't need the confidence check |
| Rules last | The cheap path is the fallback, not the default |

---

## Output Contract

Every path returns the same shape — callers never need to know which route was taken:

```python
{
  "text": str,            # Always the original raw input
  "summary": str | None,  # LLM-generated summary (None on rules path)
  "sentiment": str,       # positive | negative | neutral | unknown
  "keywords": list,
  "entities": list,
  "categories": [
    {
      "category": str,        # bug | performance | feature_request | ui_ux | support | pricing | general
      "priority": str,        # high | medium | low
      "matched_keyword": str | None
    }
  ],
  "routed_via": str,      # llm | rules
  "route_reason": str,    # llm_danger | llm_sarcasm | llm_uncertain | rules
  "irony_score": float,   # 0.0 – 1.0
  "is_ironic": bool
}
```

---

## Categories

| Category | Priority | Example Triggers |
|----------|----------|-----------------|
| `bug` | high | crash, broken, error, freeze, glitch |
| `performance` | high | slow, lag, timeout, unresponsive |
| `feature_request` | medium | add, need, wish, missing, would love |
| `ui_ux` | medium | confusing, layout, hard to use, design |
| `pricing` | medium | expensive, subscription, billing |
| `support` | low | help, customer service, contact |
| `general` | low | fallback when nothing matches |

---

## Tech Stack

| Component | Technology | Role |
|-----------|-----------|------|
| Sentiment | VADER | Fast polarity scoring — compound score + confidence |
| Irony Detection | RoBERTa | Catches sarcasm that fools VADER |
| Keyword Extraction | spaCy `en_core_web_sm` | NER + POS-filtered lemmatization (rules path only) |
| LLM Analysis | Configurable (GPT / Claude) | Full analysis for ambiguous or critical feedback |

---

## Project Structure

```
feedback-analyzer/
├── analyzer.py          # Main pipeline — routing logic and orchestration
├── llm.py               # LLM integration layer
├── irony_detector.py    # RoBERTa-based irony/sarcasm detection
└── README.md
```

---

## Key Design Decisions

**spaCy only runs on the rules path.**
If the LLM is doing the full analysis, there is no point extracting keywords separately. Saves compute on every LLM-routed request.

**Confidence is explicit, not binary.**
VADER's compound score of `0.06` and `0.95` are both technically "positive" — but they should not be treated the same. Confidence is surfaced as `abs(compound)` and used as a first-class routing signal.

**Normalization is a hard contract.**
`_normalize_llm_output()` exists to enforce output shape consistency. The pipeline caller — whether an API, a database writer, or a dashboard — should never branch on `routed_via`.
