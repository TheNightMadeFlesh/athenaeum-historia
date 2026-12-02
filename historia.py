#!/usr/bin/env python3
"""Historia Obscura: daily, source-grounded historical discovery for Neocities.

Install: pip install requests
Set HISTORIA_USER_AGENT to a descriptive agent with a contact URL/email.
Run: python historia.py
Outputs: historia.json and historia-archive.json (alongside this script).

This first version uses Wikipedia category members as a curated candidate pool,
Wikidata dates to exclude modern subjects, and Wikipedia readership/link metrics.
No AI text generation; summaries are attributed extracts from Wikipedia.
"""
from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
FEATURE = ROOT / "historia.json"
ARCHIVE = ROOT / "historia-archive.json"
WIKI = "https://en.wikipedia.org/w/api.php"
WIKIDATA = "https://www.wikidata.org/w/api.php"
VIEWS = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article"
USER_AGENT = os.getenv("HISTORIA_USER_AGENT", "HistoriaObscura/0.1 (https://example.org/contact; replace-contact-before-running)")
MAX_TRIES = int(os.getenv("HISTORIA_MAX_TRIES", "110"))
SHORTLIST_TARGET = int(os.getenv("HISTORIA_SHORTLIST_TARGET", "12"))
MIN_OBSCURITY = int(os.getenv("HISTORIA_MIN_OBSCURITY", "45"))
MIN_ARTICLE_BYTES = 900
MIN_SUMMARY_WORDS = 45
RECENT_EXCLUSION = 365
# Wikipedia category names are discovery seeds, not guaranteed valid endpoints.
# Unavailable/empty seeds are automatically removed for the remainder of a run.
# Keep themes relatively specific to avoid irrelevant category leakage.
THEMES = [
    ("Esoteric History", 20, [
        "Category:Alchemists", "Category:Occultists", "Category:Hermeticists",
        "Category:Astrologers", "Category:Western esotericism",
        "Category:History of magic", "Category:Christian mystics"]),
    ("Unusual Lives", 20, [
        "Category:Impostors", "Category:Confidence tricksters", "Category:Explorers",
        "Category:Women adventurers", "Category:Hermits", "Category:Historical figures"]),
    ("Macabre & Mysterious", 15, [
        "Category:Unsolved murders", "Category:Witch trials", "Category:Witch hunts",
        "Category:Mass hysteria", "Category:Unexplained phenomena",
        "Category:Historical epidemics"]),
    ("Forgotten Scholars", 15, [
        "Category:Natural philosophers", "Category:Philosophers by century",
        "Category:Early modern scientists", "Category:Historians by century",
        "Category:Medieval scientists"]),
    ("Strange Inventions", 10, [
        "Category:Inventors", "Category:Obsolete scientific theories",
        "Category:History of technology", "Category:History of medicine",
        "Category:Pseudoscience"]),
    ("Lost Places & Artefacts", 10, [
        "Category:Lost cities", "Category:Ghost towns", "Category:Archaeological artifacts",
        "Category:Archaeological discoveries", "Category:Ancient ruins",
        "Category:Lost works"]),
    ("Unexpected Discoveries", 10, [
        "Category:History of science", "Category:Historical anomalies",
        "Category:Historical controversies", "Category:History of astronomy",
        "Category:History of mathematics"]),
]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
retry = Retry(total=3, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504],
              respect_retry_after_header=True)
session.mount("https://", HTTPAdapter(max_retries=retry))


def get_json(url, params=None):
    response = session.get(url, params=params, timeout=25)
    response.raise_for_status()
    return response.json()


def load_archive():
    if not ARCHIVE.exists():
        return []
    data = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Archive must be a JSON list")
    return data


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


_category_cache = {}


def category_members(category, member_type="page", limit=500):
    """Fetch one category's members, including API continuation when needed."""
    result, continuation = [], {}
    while len(result) < limit:
        params = {"action": "query", "list": "categorymembers", "cmtitle": category,
                  "cmtype": member_type, "cmnamespace": 0 if member_type == "page" else 14,
                  "cmlimit": min(500, limit - len(result)), "format": "json"}
        params.update(continuation)
        data = get_json(WIKI, params)
        result.extend(p["title"] for p in data.get("query", {}).get("categorymembers", []))
        continuation = data.get("continue", {})
        if not continuation:
            break
    return result


def candidates(category):
    """Collect direct articles plus articles from a bounded set of subcategories."""
    if category in _category_cache:
        return _category_cache[category]
    titles = set(category_members(category, "page"))
    subcategories = category_members(category, "subcat", 100)
    random.shuffle(subcategories)
    for subcategory in subcategories[:12]:
        titles.update(category_members(subcategory, "page", 200))
    pool = sorted(titles)
    _category_cache[category] = pool
    logging.info("Category %s: %d candidate articles", category, len(pool))
    return pool


def article(title):
    data = get_json(WIKI, {"action": "query", "prop": "extracts|info|pageprops|pageimages",
                           "titles": title, "redirects": 1, "inprop": "url", "explaintext": 1,
                           "exintro": 1, "exsentences": 7, "pithumbsize": 480, "format": "json"})
    page = next(iter(data.get("query", {}).get("pages", {}).values()))
    if "missing" in page or page.get("ns") != 0 or "disambiguation" in page.get("pageprops", {}):
        return None
    extract = re.sub(r"\s+", " ", page.get("extract", "")).strip()
    if page.get("length", 0) < MIN_ARTICLE_BYTES or len(extract.split()) < MIN_SUMMARY_WORDS:
        return None
    qid = page.get("pageprops", {}).get("wikibase_item")
    if not qid:
        return None
    return {"title": page["title"], "url": page.get("fullurl"), "summary": extract,
            "image": page.get("thumbnail", {}).get("source"), "qid": qid,
            "article_bytes": page.get("length", 0)}


def complete_summary(text, target_words=110, max_words=145):
    """Keep complete sentences only; never chop text at a word boundary."""
    text = re.sub(r"\s+", " ", text).strip()
    # A conservative sentence boundary: punctuation followed by whitespace and a capital.
    boundaries = [m.end() for m in re.finditer(r"[.!?](?=\s+[A-Z\u00c0-\u00de])", text)]
    if text.endswith((".", "!", "?")):
        boundaries.append(len(text))
    complete = [text[:end].strip() for end in boundaries]
    under = [x for x in complete if len(x.split()) <= max_words]
    if not under:
        return None
    return min(under, key=lambda x: (abs(len(x.split()) - target_words),
                                      len(x.split()) < 45))


def century_label(year):
    if year is None:
        return None
    n = (abs(year) - 1) // 100 + 1 if year != 0 else 1
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix} century" + (" BCE" if year < 0 else "")


def historical_period(start, end):
    def fmt(y):
        return f"{abs(y)} BCE" if y < 0 else str(y)
    display = fmt(start) if end is None or end == start else f"{fmt(start)}–{fmt(end)}"
    first, last = century_label(start), century_label(end)
    century = first if not last or first == last else f"{first}–{last}"
    return {"start": start, "end": end, "display": display, "century": century}


def curiosity_score(theme, metadata, summary):
    """Transparent thematic-fit heuristic, not a judgement of historical importance."""
    base = {"Esoteric History": 78, "Unusual Lives": 74,
            "Macabre & Mysterious": 83, "Forgotten Scholars": 52,
            "Strange Inventions": 72, "Lost Places & Artefacts": 77,
            "Unexpected Discoveries": 55}.get(theme, 50)
    # Only structured Wikidata statement types are used for modest extra signals.
    signals = metadata.get("curiosity_signals", 0)
    completeness = min(len(summary.split()) / 100, 1)
    return min(100, round(base + min(signals, 4) * 3 + 6 * completeness))


def historical_metadata(qid):
    data = get_json(WIKIDATA, {"action": "wbgetentities", "ids": qid,
                              "props": "claims|sitelinks|descriptions", "languages": "en", "format": "json"})
    entity = data.get("entities", {}).get(qid, {})
    if "missing" in entity:
        return None
    claims = entity.get("claims", {})
    def years(prop):
        values = []
        for statement in claims.get(prop, []):
            value = statement.get("mainsnak", {}).get("datavalue", {}).get("value", {})
            raw = value.get("time", "") if isinstance(value, dict) else ""
            match = re.match(r"^[+-](\d{1,16})-", raw)
            if match:
                year = int(match.group(1))
                values.append(-year if raw.startswith("-") else year)
        return values
    # P569 birth, P570 death, P571 inception, P576 dissolution, P585 point in time.
    birth, death = years("P569"), years("P570")
    other = years("P571") + years("P576") + years("P585")
    dates = birth + death + other
    if not dates or min(dates) > 1900:
        return None  # Undated or exclusively modern subjects are excluded.
    # Exclude people born after 1900, and events established after 1900.
    if birth and min(birth) > 1900:
        return None
    if not birth and not death and other and min(other) > 1900:
        return None
    languages = sum(key.endswith("wiki") and key not in ("commonswiki", "specieswiki")
                    for key in entity.get("sitelinks", {}))
    start = min(birth or other or death)
    end = max(death) if death else (max(years("P576")) if years("P576") else None)
    # Explicitly documented affiliations/occupations/instances are weak signals of
    # structured coverage, not proof that a subject is unusual.
    signals = sum(bool(claims.get(prop)) for prop in ("P106", "P136", "P101", "P279"))
    return {"period_year": start, "period": historical_period(start, end),
            "curiosity_signals": signals, "language_editions": languages,
            "description": entity.get("descriptions", {}).get("en", {}).get("value", "")}


def backlinks(title, cap=500):
    """Count incoming article links, capped; enough for ranking, not a census."""
    count, continuation = 0, {}
    while count < cap:
        params = {"action": "query", "list": "backlinks", "bltitle": title,
                  "blnamespace": 0, "bllimit": min(500, cap - count), "format": "json"}
        params.update(continuation)
        data = get_json(WIKI, params)
        count += len(data.get("query", {}).get("backlinks", []))
        continuation = data.get("continue", {})
        if not continuation:
            break
    return count


def monthly_views(title):
    # Previous 30 complete UTC days; avoid partial current-day readings.
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    start = end - timedelta(days=29)
    encoded = quote(title.replace(" ", "_"), safe="")
    url = f"{VIEWS}/en.wikipedia.org/all-access/user/{encoded}/daily/{start:%Y%m%d}/{end:%Y%m%d}"
    data = get_json(url)
    items = data.get("items", [])
    if len(items) < 20:
        raise ValueError("Insufficient pageview history")
    return sum(int(item["views"]) for item in items), str(start), str(end)


def obscurity(views, languages, links):
    """Heuristic 0-100 index; logarithms prevent popular outliers dominating."""
    def rarity(value, ceiling):
        return max(0.0, min(100.0, 100 * (1 - math.log1p(value) / math.log1p(ceiling))))
    return round(.50 * rarity(views, 100_000) +
                 .25 * rarity(languages, 100) + .25 * rarity(links, 2_000))


def choose_theme(available, archive=None):
    """Respect configured theme weights among themes with untried seeds."""
    eligible = [(name, weight, [cat for cat in cats if cat in available])
                for name, weight, cats in THEMES]
    eligible = [row for row in eligible if row[2]]
    if not eligible:
        return None
    recent = (archive or [])[-30:]
    weights = [weight / (1 + 0.35 * sum(e.get("category") == name for e in recent))
               for name, weight, _ in eligible]
    return random.choices(eligible, weights=weights, k=1)[0]


def choose_discovery(shortlist, archive):
    """Weighted random selection, balancing rarity, theme variety and article quality."""
    recent_categories = [e.get("category") for e in archive[-14:]]
    recent_titles = [e.get("title", "").casefold() for e in archive[-60:]]
    weights = []
    for result in shortlist:
        score = result["obscurity_index"]
        rarity = 0.3 + 2.7 * (score / 100) ** 2
        curiosity = 0.6 + 0.8 * result["curiosity_index"] / 100
        variety = 1 / (1 + 0.5 * recent_categories.count(result["category"]))
        quality = 0.8 + 0.2 * min(len(result["summary"].split()) / 100, 1)
        tokens = set(re.findall(r"[a-z]{4,}", result["title"].casefold()))
        similar = any(tokens and len(tokens & set(re.findall(r"[a-z]{4,}", title))) /
                      len(tokens) >= 0.8 for title in recent_titles)
        weights.append(rarity * curiosity * variety * quality * (0.25 if similar else 1))
    return random.choices(shortlist, weights=weights, k=1)[0]


def select(archive):
    recent = {entry.get("wikidata_id") for entry in archive[-RECENT_EXCLUSION:]}
    seen = set(recent)
    tried_titles = set()
    shortlist = []
    available = {cat for _, _, cats in THEMES for cat in cats}
    for attempt in range(1, MAX_TRIES + 1):
        if len(shortlist) >= SHORTLIST_TARGET:
            break
        chosen = choose_theme(available, archive)
        if chosen is None:
            break
        theme, _, cats = chosen
        category = random.choice(cats)
        try:
            pool = [title for title in candidates(category) if title not in tried_titles]
            if not pool:
                available.discard(category)
                logging.info("Skipping exhausted/empty seed: %s", category)
                continue
            title = random.choice(pool)
            tried_titles.add(title)
            item = article(title)
            if not item or item["qid"] in seen:
                continue
            seen.add(item["qid"])
            metadata = historical_metadata(item["qid"])
            if not metadata:
                continue
            views, start, end = monthly_views(item["title"])
            links = backlinks(item["title"])
            score = obscurity(views, metadata["language_editions"], links)
            logging.info("Candidate %s: obscurity %s", title, score)
            if score < MIN_OBSCURITY:
                continue
            summary = complete_summary(item["summary"])
            if not summary or len(summary.split()) < 45:
                continue
            result = {
                "date": datetime.now(timezone.utc).date().isoformat(),
                "title": item["title"], "category": theme,
                "description": metadata["description"],
                "period_year": metadata["period_year"],
                "period": metadata["period"],
                "summary": summary,
                "curiosity_index": curiosity_score(theme, metadata, summary),
                "obscurity_index": score,
                "metrics": {"pageviews_30_days": views,
                            "pageview_period": {"start": start, "end": end},
                            "wikipedia_languages": metadata["language_editions"],
                            "incoming_links_capped_at_500": links},
                "wikipedia_url": item["url"], "wikidata_id": item["qid"],
                "image_url": item["image"],
                "source_attribution": "Text adapted from Wikipedia contributors; CC BY-SA. See article for attribution and licence.",
                "source_license_url": "https://creativecommons.org/licenses/by-sa/4.0/"
            }
            shortlist.append(result)
            logging.info("Shortlisted %s (%d/%d)", title, len(shortlist), SHORTLIST_TARGET)
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            logging.warning("Attempt %s failed for %s: %s", attempt, category, exc)
        time.sleep(0.4)
    if not shortlist:
        raise RuntimeError("No suitable historical discovery found. Check category coverage and API errors.")
    selected = choose_discovery(shortlist, archive)
    logging.info("Selected from %d eligible candidates: %s (%s/100)",
                 len(shortlist), selected["title"], selected["obscurity_index"])
    return selected


def main():
    if "replace-contact-before-running" in USER_AGENT:
        raise SystemExit("Set HISTORIA_USER_AGENT to include a real contact URL or email.")
    archive = load_archive()
    today = datetime.now(timezone.utc).date().isoformat()
    if FEATURE.exists():
        current = json.loads(FEATURE.read_text(encoding="utf-8"))
        if current.get("date") == today:
            logging.info("Today's discovery already exists: %s", current.get("title"))
            return
    result = select(archive)
    # Write archive before featured entry so a failure doesn't lose historical records.
    if not any(row.get("date") == today for row in archive):
        archive.append(result)
    else:
        archive = [result if row.get("date") == today else row for row in archive]
    atomic_json(ARCHIVE, archive)
    atomic_json(FEATURE, result)
    logging.info("Selected %s (%s/100)", result["title"], result["obscurity_index"])


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, requests.RequestException, ValueError, OSError) as exc:
        logging.error("Historia Obscura failed: %s", exc)
        sys.exit(1)
