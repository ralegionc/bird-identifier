"""Location + date priors: down-weight species that don't occur here/now.

A Northern Cardinal in the UK is almost certainly a misidentification. If the
user tells us their region and the month, we can multiply each species'
probability by a prior that is ~1.0 for plausible species and small for
implausible ones, then renormalize. This both improves accuracy and makes the
app feel much smarter.

The range table is a JSON file (data/species_ranges.json) shaped like:

    {
      "Northern_Cardinal": {"regions": ["NA"], "months": [1,2,3,4,5,6,7,8,9,10,11,12]},
      "European_Robin":    {"regions": ["EU"], "months": [1,2,...]}
    }

A small illustrative file ships with the repo. To cover all species properly,
build this table from eBird/GBIF occurrence data (see data/README_ranges.md).
Any species missing from the table is left unchanged (prior = 1.0), so the
filter degrades gracefully.
"""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from config import DATA_DIR  # noqa: E402

RANGE_FILE = DATA_DIR / "species_ranges.json"


def normalize_key(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def load_ranges(path: Path = RANGE_FILE) -> dict:
    if not Path(path).exists():
        return {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {normalize_key(k): v for k, v in raw.items()}


def apply_priors(classes, probs, region: str | None = None,
                 month: int | None = None, penalty: float = 0.02,
                 ranges: dict | None = None):
    """Reweight (classes, probs) by geographic/seasonal plausibility.

    region: short code you define, e.g. "NA", "EU", "SA" -- must match the table.
    month:  1-12.
    penalty: multiplier applied to species ruled out by region/month.
    Returns a new probs list (same order), renormalized to sum to 1.
    """
    if ranges is None:
        ranges = load_ranges()
    if not ranges or (region is None and month is None):
        return list(probs)

    adjusted = []
    for cls, p in zip(classes, probs):
        info = ranges.get(normalize_key(cls))
        factor = 1.0
        if info:
            if region is not None and "regions" in info:
                if region not in info["regions"]:
                    factor *= penalty
            if month is not None and "months" in info:
                if month not in info["months"]:
                    factor *= penalty
        adjusted.append(p * factor)

    total = sum(adjusted) or 1.0
    return [a / total for a in adjusted]
