"""Turn dataset rows into Chroma metadata."""
import json
import math

# Columns stored as metadata. The other text (features, description, review body) is in the document.
PRODUCT_FIELDS = ("parent_asin", "title", "store", "main_category", "price", "average_rating",
                  "rating_number", "n_reviews", "image_url")
REVIEW_FIELDS = ("parent_asin", "asin", "title", "rating", "helpful_vote", "timestamp")


def is_missing(value) -> bool:
    """None, NaN, blank text and empty lists/dicts are missing; 0 is a real value."""
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, str):
        return value.strip() in ("", "None")
    if isinstance(value, (list, dict)):
        return len(value) == 0
    return False


def flatten_details(details: str | dict | None) -> dict:
    """One "details.<key>" field per key the product has (Chroma does not store dicts)."""
    if isinstance(details, str):
        details = json.loads(details)
    return {
        f"details.{key}": value if isinstance(value, (str, int, float, bool)) else json.dumps(value, ensure_ascii=False)
        for key, value in (details or {}).items() if not is_missing(value)
    }


def product_metadata(row: dict) -> dict:
    """Every field is always present, with False if it is empty; details only has its existing keys."""
    fields = {f: False if is_missing(row[f]) else row[f] for f in PRODUCT_FIELDS}
    return fields | flatten_details(row["details"])


def review_metadata(row: dict) -> dict:
    fields = {f: False if is_missing(row[f]) else row[f] for f in REVIEW_FIELDS}
    image_urls = [im["large_image_url"] for im in row["images"] or [] if im.get("large_image_url")]
    return fields | {"image_urls": image_urls or False}
