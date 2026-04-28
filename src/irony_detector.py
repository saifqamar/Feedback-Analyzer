from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import numpy as np
from scipy.special import softmax

# ---------------------------------------------------------------------------
# Model is loaded ONCE at module level.
# This is critical — loading a transformer model takes ~1-2 seconds.
# If you loaded it inside detect_irony(), every single call would pay that
# cost. Module-level loading means you pay it once on startup, then every
# subsequent call just runs inference (~300ms).
# ---------------------------------------------------------------------------

MODEL_NAME = "cardiffnlp/twitter-roberta-base-irony"

print(f"[irony_detector] Loading model: {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()  # Put model in inference mode — disables dropout layers
print("[irony_detector] Model loaded successfully.")

# Label mapping for this specific model
# 0 = non_irony, 1 = irony
LABELS = ["non_irony", "irony"]


def _preprocess(text: str) -> str:
    """
    Preprocess text to match the format the model was trained on.
    The model was trained on tweets, so it expects:
    - @mentions replaced with @user
    - URLs replaced with http

    Why does this matter? The model learned patterns around these
    placeholders. Feeding raw @handles or full URLs creates tokens
    it hasn't seen in context during training, which can hurt accuracy.
    """
    tokens = []
    for token in text.split(" "):
        if token.startswith("@") and len(token) > 1:
            token = "@user"
        elif token.startswith("http"):
            token = "http"
        tokens.append(token)
    return " ".join(tokens)


def detect_irony(text: str) -> dict:
    """
    Detect irony/sarcasm in a piece of feedback text.

    Returns a dict with:
    - label: 'irony' or 'non_irony'
    - confidence: float between 0 and 1 (probability of the winning label)
    - irony_score: float — raw probability of irony specifically
                   (useful for threshold logic in the waterfall)
    - is_ironic: bool — convenience flag (True if irony_score > 0.5)

    Why return irony_score separately?
    A label of 'irony' with confidence 0.51 is very different from
    one with confidence 0.95. The caller (analyzer.py) needs the raw
    score to make smart routing decisions — not just the binary label.
    """
    try:
        processed_text = _preprocess(text)

        # Tokenize — truncate to 512 tokens (model's max context window)
        encoded = tokenizer(
            processed_text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        # Run inference without computing gradients.
        # torch.no_grad() is critical here — without it, PyTorch builds a
        # computation graph for backpropagation, wasting memory and time.
        # We're only doing inference, never backprop.
        with torch.no_grad():
            output = model(**encoded)

        # Convert raw logits to probabilities via softmax
        scores = output.logits[0].numpy()
        probabilities = softmax(scores)

        winning_idx = int(np.argmax(probabilities))
        irony_score = float(probabilities[1])  # Index 1 is always 'irony'

        return {
            "label": LABELS[winning_idx],
            "confidence": float(probabilities[winning_idx]),
            "irony_score": irony_score,
            "is_ironic": irony_score > 0.5
        }

    except Exception as e:
        # Never let the irony detector crash the whole pipeline.
        # If the model fails, return a safe default that won't
        # accidentally trigger LLM routing for the wrong reason.
        print(f"[irony_detector] Error during inference: {e}")
        return {
            "label": "non_irony",
            "confidence": 0.0,
            "irony_score": 0.0,
            "is_ironic": False
        }