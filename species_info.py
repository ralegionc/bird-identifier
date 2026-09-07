"""Fetch a short description and a sample call for a species.

Used by the app's info panel to enrich a prediction. Everything is best-effort
and network-dependent: on any failure we return a graceful fallback rather than
breaking the prediction. Results are cached in-process.

Sources:
  - Wikipedia REST summary API for a one-paragraph description + thumbnail.
  - xeno-canto API for a sample recording URL.
"""
import functools
import urllib.parse
import urllib.request
import json

_UA = {"User-Agent": "BirdIdentifier/1.0 (educational project)"}
_TIMEOUT = 8


def _get_json(url: str):
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as r:
        return json.loads(r.read().decode("utf-8"))


@functools.lru_cache(maxsize=256)
def wikipedia_summary(species_display: str) -> dict:
    """{title, extract, thumbnail} for a species, or {} on failure."""
    title = urllib.parse.quote(species_display.replace("_", " "))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
    try:
        data = _get_json(url)
        return {
            "title": data.get("title", species_display),
            "extract": data.get("extract", ""),
            "thumbnail": (data.get("thumbnail") or {}).get("source", ""),
            "url": (data.get("content_urls", {}).get("desktop", {}) or {}).get("page", ""),
        }
    except Exception:  # noqa: BLE001
        return {}


@functools.lru_cache(maxsize=256)
def sample_call_url(species_display: str) -> str:
    """A xeno-canto recording URL for the species, or '' on failure."""
    name = species_display.replace("_", " ")
    q = urllib.parse.quote(f'{name} q:A')
    url = f"https://xeno-canto.org/api/2/recordings?query={q}"
    try:
        data = _get_json(url)
        recs = data.get("recordings", [])
        if not recs:
            return ""
        file_url = recs[0].get("file", "")
        if file_url.startswith("//"):
            file_url = "https:" + file_url
        return file_url
    except Exception:  # noqa: BLE001
        return ""


def info_markdown(species_display: str) -> str:
    """A Markdown blurb for the info panel."""
    wiki = wikipedia_summary(species_display)
    if not wiki or not wiki.get("extract"):
        return f"**{species_display.replace('_', ' ')}**\n\n_No description found._"
    md = f"**{wiki['title']}**\n\n{wiki['extract']}"
    if wiki.get("url"):
        md += f"\n\n[Wikipedia]({wiki['url']})"
    call = sample_call_url(species_display)
    if call:
        md += f" · [Sample call]({call})"
    return md
