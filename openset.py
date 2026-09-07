"""Open-set recognition: say "not sure / not a bird" instead of guessing.

A closed-set classifier always returns one of its trained species, so a photo of
a dog becomes some confident bird. We guard against that with two cheap signals
from the probability vector:

  - max probability   -- low means the model isn't committed to anything.
  - normalized entropy -- high means probability is spread across many classes.

If the top probability is below `min_confidence` OR the entropy is above
`max_entropy`, we flag the input as "unknown". Thresholds are dataset-dependent;
tune them on a validation set (and ideally on some non-bird images).
"""
import math


def normalized_entropy(probs) -> float:
    """Shannon entropy scaled to [0, 1] (1 = uniform, 0 = one-hot)."""
    n = len(probs)
    if n <= 1:
        return 0.0
    ent = -sum(p * math.log(p + 1e-12) for p in probs)
    return ent / math.log(n)


def assess(classes, probs, min_confidence: float = 0.30,
           max_entropy: float = 0.80):
    """Return a dict describing whether the prediction is trustworthy.

    {
      "known": bool,
      "top_class": str,
      "top_prob": float,
      "entropy": float,
      "reason": str,        # why it was rejected, or "ok"
    }
    """
    top_idx = max(range(len(probs)), key=lambda i: probs[i])
    top_prob = float(probs[top_idx])
    ent = normalized_entropy(probs)

    reason = "ok"
    known = True
    if top_prob < min_confidence:
        known, reason = False, f"low confidence ({top_prob:.2f} < {min_confidence})"
    elif ent > max_entropy:
        known, reason = False, f"high entropy ({ent:.2f} > {max_entropy})"

    return {
        "known": known,
        "top_class": classes[top_idx],
        "top_prob": top_prob,
        "entropy": ent,
        "reason": reason,
    }
