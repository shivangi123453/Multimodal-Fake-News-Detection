"""Explainability (Objective 7).

1. Signal-based explanation: always available, built from consistency score,
   class probabilities, linguistic cues and retrieved evidence.
2. Optional VLM explanation: if ANTHROPIC_API_KEY is set, a vision-language
   model (Claude) is shown the post image + text + evidence and writes a
   grounded justification. Falls back to (1) on any error.
"""
import base64
import os
import re

SENSATIONAL = ["shocking", "breaking", "you won't believe", "secret", "they don't want", "hiding the truth",
               "exposed", "miracle", "100%", "share before", "wake up", "cover-up", "banned"]


def linguistic_cues(text: str):
    t = text.lower()
    cues = [w for w in SENSATIONAL if w in t]
    if text.count("!") >= 2:
        cues.append("excessive exclamation marks")
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.4:
        cues.append("heavy use of capital letters")
    return cues


def consistency_label(sim: float) -> str:
    # CLIP cosine similarity for matching image-caption pairs is typically ~0.25-0.35
    if sim >= 0.27:
        return "consistent"
    if sim >= 0.20:
        return "weakly related"
    return "inconsistent"


def signal_explanation(label, probs, sim, cues, evidence):
    parts = [f"Predicted **{label}** (confidence {max(probs.values()) * 100:.0f}%)."]
    c = consistency_label(sim)
    parts.append(f"Image–text consistency is **{c}** (CLIP similarity {sim:.2f}).")
    if c == "inconsistent":
        parts.append("The image does not appear to depict what the text claims, a common sign of out-of-context media.")
    if cues:
        parts.append("Sensational / manipulative language detected: " + ", ".join(cues) + ".")
    if evidence:
        parts.append(f"{len(evidence)} external reference(s) were retrieved for manual verification.")
    else:
        parts.append("No external evidence could be retrieved, so verification relies on the model only.")
    return " ".join(parts)


def vlm_explanation(text, image_bytes, mime, label, evidence):
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        ev = "\n".join(f"- [{e['source']}] {e['title']}: {e['snippet']}" for e in evidence) or "none"
        msg = client.messages.create(
            model=os.getenv("VLM_MODEL", "claude-sonnet-5-5"), max_tokens=400,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": mime,
                                             "data": base64.b64encode(image_bytes).decode()}},
                {"type": "text", "text": (
                    f"A classifier labelled this social media post as '{label}'.\nPost text: {text}\n"
                    f"Retrieved evidence:\n{ev}\n\nIn 3-4 sentences, explain whether the image supports the "
                    "text claim, note any mismatch, manipulation or context problems, and what to verify. "
                    "Do not claim certainty you do not have.")}]}])
        return msg.content[0].text
    except Exception:
        return None
