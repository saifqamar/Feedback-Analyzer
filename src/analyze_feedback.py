from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import spacy
from collections import Counter
import time

from llm import analyze_with_llm
from irony_detector import detect_irony

sentiment_analyzer = SentimentIntensityAnalyzer()
nlp = spacy.load("en_core_web_sm")

# ---------------------------------------------------------------------------
# DANGER LIST
# These words signal a potentially critical bug or failure.
# When any of these appear, we skip rules entirely and go straight to LLM.
# The LLM gives us context — it can tell the difference between
# "the app crashed" and "my car crashed while I was using the app."
# Rules cannot do that.
#
# Expanded from original: added freeze, black screen, data loss signals,
# login failures, and common user frustration patterns.
# ---------------------------------------------------------------------------
DANGER_KEYWORDS = [
    # Original
    "crash", "bug", "broken", "fail", "won't open",
    # Added — failure patterns
    "freeze", "freezing", "frozen", "hang", "hanging", "unresponsive",
    # Added — data loss signals
    "disappeared", "lost my data", "deleted", "wiped", "gone",
    # Added — access failures
    "can't login", "cannot login", "can't log in", "locked out",
    "black screen", "white screen", "blank screen",
    # Added — update-related breakage
    "since the update", "after the update", "new version broke",
    # Added — severity language
    "unusable", "completely broken", "nothing works", "keeps failing"
]

# Confidence threshold below which we don't trust VADER's label
# and route to LLM instead. 0.3 means compound score between -0.3 and 0.3.
VADER_CONFIDENCE_THRESHOLD = 0.3

# Irony score above which we consider the sarcasm clash confirmed.
# 0.65 means we need the model fairly confident, not just marginally over 0.5.
IRONY_CONFIDENCE_THRESHOLD = 0.82

CATEGORY_RULES = {
    'bug': {
        'keywords': ['crash', 'bug', 'broken', 'error', 'fail', 'not working',
                     "doesn't work", 'freeze', 'glitch'],
        'priority': 'high'
    },
    'performance': {
        'keywords': ['slow', 'lag', 'laggy', 'freeze', 'loading', 'timeout',
                     'takes forever', 'hang', 'unresponsive'],
        'priority': 'high'
    },
    'feature_request': {
        'keywords': ['add', 'need', 'want', 'wish', 'should have', 'would love',
                     'missing', 'lacks', 'please add'],
        'priority': 'medium'
    },
    'ui_ux': {
        'keywords': ['design', 'interface', 'layout', 'theme', 'color', 'font',
                     'button', 'confusing', 'hard to use', 'ugly'],
        'priority': 'medium'
    },
    'support': {
        'keywords': ['support', 'help', 'customer service', 'response',
                     'contact', 'reply', 'agent'],
        'priority': 'low'
    },
    'pricing': {
        'keywords': ['price', 'cost', 'expensive', 'cheap', 'subscription',
                     'payment', 'billing', 'charge'],
        'priority': 'medium'
    }
}


# ---------------------------------------------------------------------------
# STEP 1 — Sentiment (VADER)
# ---------------------------------------------------------------------------

def analyze_sentiment(text: str) -> dict:
    """
    Analyze sentiment using VADER.
    Returns label, raw scores, and confidence.

    Confidence = abs(compound score).
    A score of 0.06 and 0.95 are both technically "positive",
    but they should NOT be treated the same way downstream.
    """
    scores = sentiment_analyzer.polarity_scores(text)

    if scores['compound'] >= 0.05:
        label = 'positive'
    elif scores['compound'] <= -0.05:
        label = 'negative'
    else:
        label = 'neutral'

    return {
        'label': label,
        'scores': scores,
        'confidence': abs(scores['compound'])
    }


# ---------------------------------------------------------------------------
# STEP 2 — Keyword + Entity Extraction (spaCy)
# ---------------------------------------------------------------------------

def extract_keywords_and_entities(text: str) -> dict:
    """
    Extract meaningful keywords and named entities using spaCy.
    Only called on the rules path — no need to run this if LLM handles it.
    """
    doc = nlp(text)

    keywords = [
        token.lemma_.lower()
        for token in doc
        if not token.is_stop
        and not token.is_punct
        and token.pos_ in ['NOUN', 'VERB', 'ADJ']
        and len(token.text) > 2
    ]

    entities = [
        {'text': ent.text, 'label': ent.label_}
        for ent in doc.ents
    ]

    return {
        'keywords': keywords,
        'entities': entities,
        'keyword_freq': Counter(keywords)
    }


# ---------------------------------------------------------------------------
# STEP 3 — Rule-Based Categorization
# ---------------------------------------------------------------------------

def categorize_with_rules(text: str, keywords: list) -> list:
    """
    Apply rule-based categorization using keyword matching.
    Falls back to 'general' if nothing matches.
    """
    text_lower = text.lower()
    matched_categories = []

    for category, config in CATEGORY_RULES.items():
        for trigger in config['keywords']:
            if trigger in text_lower or any(trigger in kw for kw in keywords):
                matched_categories.append({
                    'category': category,
                    'priority': config['priority'],
                    'matched_keyword': trigger
                })
                break

    if not matched_categories:
        matched_categories.append({
            'category': 'general',
            'priority': 'low',
            'matched_keyword': None
        })

    return matched_categories


# ---------------------------------------------------------------------------
# NORMALIZATION — LLM output shape standardizer
# ---------------------------------------------------------------------------

def _normalize_llm_output(llm_result: dict, original_text: str, irony: dict) -> dict:
    """
    The LLM returns its own shape. This function enforces the same
    output contract as the rules-based path so callers always get
    a consistent structure regardless of which path was taken.

    Why does this matter?
    Whoever calls analyze_feedback() — your API, your dashboard, your
    database writer — should never need to know which path was taken.
    That's an internal implementation detail. The contract is the contract.

    text vs summary:
    'text' is always the original raw input — never overwritten.
    'summary' is the LLM-generated condensed version from the schema's
    'text' field (which the LLM was prompted to summarize).
    We remap here to keep the distinction clean throughout the pipeline.
    """
    return {
        'text': original_text,                          # Always the raw original
        'summary': llm_result.get('summary', None),        # LLM-generated summary (was 'text' in schema)
        'sentiment': llm_result.get('sentiment', 'unknown').lower(),  # Enforce lowercase
        'keywords': llm_result.get('keywords', []),
        'entities': llm_result.get('entities', []),
        'categories': llm_result.get('categories', [
            {'category': 'general', 'priority': 'low', 'matched_keyword': None}
        ]),
        'routed_via': 'llm',
        'irony_score': irony['irony_score'],
        'is_ironic': irony['is_ironic']
    }


# ---------------------------------------------------------------------------
# THE DECISION WATERFALL
# Each gate is checked in order. First match wins.
# This order is intentional — do not reorder without thought.
# ---------------------------------------------------------------------------

def _route(text: str, sentiment: dict, irony: dict) -> str:
    """
    Determines which processing path this feedback should take.

    Returns one of: 'llm_danger' | 'llm_sarcasm' | 'llm_uncertain' | 'rules'

    Gate 1 — Safety First (checked before everything else)
    Gate 2 — Sarcasm Guard (VADER positive but RoBERTa confident about irony)
    Gate 3 — Low Confidence (VADER isn't sure enough to trust rules)
    Gate 4 — Rules (clean, simple feedback — the cheap path)
    """
    text_lower = text.lower()

    # Gate 1: Danger keyword detected → LLM regardless of anything else
    for keyword in DANGER_KEYWORDS:
        if keyword in text_lower:
            return 'llm_danger'

    # Gate 2: Sentiment clash
    # VADER says positive, but RoBERTa is confident about irony
    if sentiment['label'] == 'positive' and irony['irony_score'] >= IRONY_CONFIDENCE_THRESHOLD:
        return 'llm_sarcasm'
    
    # Gate 3: VADER confidence too low to trust the rules
    if sentiment['confidence'] < VADER_CONFIDENCE_THRESHOLD and irony['irony_score'] > 0.30:
        return 'llm_uncertain'

    # Gate 4: Clean path — rules are reliable here
    return 'rules'


# ---------------------------------------------------------------------------
# MAIN ENTRY POINT
# ---------------------------------------------------------------------------

def analyze_feedback(feedback_text: str) -> dict:
    """
    Main analysis pipeline. Orchestrates all components.

    Flow:
    1. Run VADER sentiment (always — fast, needed for routing)
    2. Run RoBERTa irony detection (always — needed for routing)
    3. Decide route via waterfall
    4. LLM path OR rules path
    5. Normalize and return consistent output shape

    The key design principle: spaCy keyword extraction is only called
    on the rules path. No point extracting keywords if the LLM is
    doing the full analysis anyway.
    """

    # Always run these two — both needed before routing decision can be made
    sentiment = analyze_sentiment(feedback_text)
    t1 = time.perf_counter()
    irony = detect_irony(feedback_text)
    t2 = time.perf_counter()
    print(f"[analyzer] Irony detection completed in {t2 - t1:.2f}s")

    route = _route(feedback_text, sentiment, irony)

    print(f"[analyzer] Route: {route} | "
          f"Sentiment: {sentiment['label']} ({sentiment['confidence']:.2f}) | "
          f"Irony score: {irony['irony_score']:.2f}")

    # --- LLM Paths ---
    if route in ('llm_danger', 'llm_sarcasm', 'llm_uncertain'):
        t3 = time.perf_counter()
        llm_result = analyze_with_llm(feedback_text)
        t4 = time.perf_counter()
        print(f"[analyzer] LLM analysis completed in {t4 - t3:.2f}s")
        normalized = _normalize_llm_output(llm_result, feedback_text, irony)
        normalized['route_reason'] = route
        return normalized

    # --- Rules Path ---
    # Only run spaCy on this path — saves compute on LLM-routed feedback
    nlp_results = extract_keywords_and_entities(feedback_text)
    categories = categorize_with_rules(feedback_text, nlp_results['keywords'])

    return {
        'text': feedback_text,
        'summary': None,            # No LLM summary on rules path — that's expected
        'sentiment': sentiment['label'],
        'keywords': nlp_results['keywords'][:10],
        'entities': nlp_results['entities'],
        'categories': categories,
        'routed_via': 'rules',
        'route_reason': route,
        'irony_score': irony['irony_score'],
        'is_ironic': irony['is_ironic']
    }