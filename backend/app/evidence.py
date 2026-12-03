"""External evidence retrieval (Objective 6).

Uses the free Wikipedia search API for supporting context, and optionally the
Google Fact Check Tools API if GOOGLE_FACTCHECK_API_KEY is set.
"""
import os
import re
import requests

UA = {"User-Agent": "MMFND-student-project/1.0"}


def _keywords(text: str, n: int = 8) -> str:
    words = re.findall(r"[A-Za-z][A-Za-z\-']{3,}", text)
    stop = {"this", "that", "with", "from", "have", "were", "they", "about", "which", "there", "their", "shocking", "breaking"}
    words = [w for w in words if w.lower() not in stop]
    return " ".join(words[:n])


def wikipedia(query: str, k: int = 3):
    try:
        r = requests.get("https://en.wikipedia.org/w/api.php", headers=UA, timeout=6, params={
            "action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": k})
        out = []
        for h in r.json().get("query", {}).get("search", []):
            snippet = re.sub(r"<[^>]+>", "", h["snippet"])
            out.append({"source": "Wikipedia", "title": h["title"], "snippet": snippet,
                        "url": "https://en.wikipedia.org/wiki/" + h["title"].replace(" ", "_")})
        return out
    except Exception:
        return []


def factcheck(query: str, k: int = 3):
    key = os.getenv("GOOGLE_FACTCHECK_API_KEY")
    if not key:
        return []
    try:
        r = requests.get("https://factchecktools.googleapis.com/v1alpha1/claims:search",
                         params={"query": query, "key": key, "pageSize": k}, timeout=6)
        out = []
        for c in r.json().get("claims", []):
            rev = (c.get("claimReview") or [{}])[0]
            out.append({"source": rev.get("publisher", {}).get("name", "Fact-checker"),
                        "title": c.get("text", "")[:120],
                        "snippet": f"Rating: {rev.get('textualRating', 'n/a')}",
                        "url": rev.get("url", "")})
        return out
    except Exception:
        return []


def retrieve(text: str):
    q = _keywords(text)
    if not q:
        return []
    return factcheck(text[:200]) + wikipedia(q)
