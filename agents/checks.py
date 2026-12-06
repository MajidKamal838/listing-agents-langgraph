"""Rule-based checks for a marketplace listing (Etsy-style limits).

These are deterministic, so they are cheap, testable, and catch the
mistakes small models make most (too-long titles, wrong tag count,
inventing a different price or material).
"""
import re

TITLE_MAX = 140
TAGS_COUNT = 13
TAG_MAX = 20
DESC_MIN_WORDS = 60


def normalize_listing(raw: dict) -> dict:
    """Coerce model output into the expected shape (models vary)."""
    tags = raw.get("tags", [])
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",")]
    return {
        "title": str(raw.get("title", "")).strip(),
        "description": str(raw.get("description", "")).strip(),
        "tags": [str(t).strip().lower() for t in tags if str(t).strip()],
    }


def check_listing(listing: dict, product: dict) -> list[str]:
    """Return a list of problems. Empty list = passes all rules."""
    problems = []
    title, desc, tags = listing["title"], listing["description"], listing["tags"]

    if not title:
        problems.append("title is empty")
    elif len(title) > TITLE_MAX:
        problems.append(f"title is {len(title)} chars, max is {TITLE_MAX}")

    words = len(desc.split())
    if words < DESC_MIN_WORDS:
        problems.append(f"description has {words} words, needs at least {DESC_MIN_WORDS}")

    if len(tags) != TAGS_COUNT:
        problems.append(f"has {len(tags)} tags, needs exactly {TAGS_COUNT}")
    long_tags = [t for t in tags if len(t) > TAG_MAX]
    if long_tags:
        problems.append(f"tags longer than {TAG_MAX} chars: {long_tags}")
    if len(set(tags)) != len(tags):
        problems.append("duplicate tags")

    # Grounding: any price in the text must be the real price.
    price = str(product.get("price", ""))
    for found in re.findall(r"\$\s?(\d+(?:\.\d+)?)", f"{title} {desc}"):
        if price and float(found) != float(price):
            problems.append(f"mentions price ${found} but real price is ${price}")

    material = product.get("material", "").lower()
    if material and material.split()[0] not in f"{title} {desc}".lower():
        problems.append(f"does not mention the material ({material})")

    return problems
