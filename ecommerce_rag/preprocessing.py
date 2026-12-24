import html
import re

from datasets import Dataset
from fast_langdetect import LangDetectConfig, LangDetector


#### CSS / HTML cleaning ####
# CSS selector made of CSS-looking tokens only (.class, #id, tag names, :pseudo), so normal words before "{" survive
_CSS_TOKEN = r"(?:[.#][\w\-]+|\b(?:body|html|h[1-6]|a|p|div|span|table|thead|tbody|tr|td|th|ul|ol|li|img|b|strong|em|i)\b)(?::[\w\-]+)*"
_CSS_SELECTOR = rf"(?:{_CSS_TOKEN}(?:\s*[,>+~]?\s*{_CSS_TOKEN})*)?\s*"

_MARKUP_PATTERNS = (
    re.compile(r"/\*.*?\*/", re.S),                                              # /* CSS comment */
    re.compile(rf"{_CSS_SELECTOR}\{{\s*[a-z\-]+\s*:[^{{}}]*\}}", re.I),          # .x { prop: value; }
    re.compile(rf"{_CSS_SELECTOR}\{{\s*[a-z\-]+\s*:[^{{}}]*$", re.I),            # unclosed rule at the end
    re.compile(r"@(?:media|font-face|import|keyframes)\b[^{};]*(?:\{\s*\}|;)", re.I),  # @media shell left empty
    re.compile(r"\b(?:style|class|id)\s*=\s*(?:\"[^\"]*\"|'[^']*'|(?:[a-z\-]+\s*:[^;<>]*;\s*)+)", re.I),  # style="..."
    re.compile(r"</?(?:br|p|b|i|u|strong|em|font|span|div|ul|ol|li|table|thead|tbody|tr|td|th|h[1-6]|img|hr)\b[^<>]*>"
               r"|<a\s+href[^<>]*>|</a>|\s/br>", re.I),                           # real tag names only, so "<1>" stays
    re.compile(r"\{\{[^{}]*\}\}"),                                               # {{ITEMSHORTDESC}} placeholders
)


def clean_markup(text: str) -> str:
    """Remove CSS and HTML from a text, keeping the text around it.

    Args:
        text: Raw text.
    """
    text = html.unescape(text)  # &nbsp; &reg; &#34; -> characters
    for pattern in _MARKUP_PATTERNS:
        text = pattern.sub(" ", text)
    return " ".join(text.split())


#### Products ####
def clean_products(metadata: Dataset, min_confidence: float) -> Dataset:
    """Clean every product in one pass and add the columns the filters and the encoder need.

    - title, description, features: CSS/HTML removed, empty strings dropped
    - text: "Title: ...", then "Description: ..." and "Features: ..." when present (what gets encoded)
    - is_english: False only if fastText is confident (>= min_confidence) the text is not English
    - image_url: `large` URL of the MAIN image (else the first image)
    - details: keys with empty values removed
    Columns that are not product metadata (images, videos, bought_together, categories) are dropped.

    Args:
        metadata: Raw products.
        min_confidence: Language score from which a non-English text is trusted.
    """
    detector = LangDetector(LangDetectConfig(model="lite", max_input_length=None))  # whole text, not 80 chars

    def clean_batch(batch: dict) -> dict:
        out = {k: [] for k in ("title", "description", "features", "text", "is_english", "image_url", "details")}
        rows = zip(batch["title"], batch["description"], batch["features"], batch["images"], batch["details"])
        for title, description, features, images, details in rows:
            title = clean_markup(title or "")
            description = [c for s in description or [] if (c := clean_markup(s))]
            features = [c for s in features or [] if (c := clean_markup(s))]

            text = "\n".join(part for part in (
                title and f"Title: {title}",
                description and "Description: " + " ".join(description),
                features and "Features:\n" + "\n".join(f"- {f}" for f in features),
            ) if part)

            lang = detector.detect(" ".join(text.split()), k=1)[0] if text else {"lang": "", "score": 0.0}
            large = [im for im in images or [] if im.get("large")]
            main = next((im for im in large if im.get("variant") == "MAIN"), large[0] if large else None)

            out["title"].append(title or None)
            out["description"].append(description)
            out["features"].append(features)
            out["text"].append(text)
            out["is_english"].append(lang["lang"] == "en" or lang["score"] < min_confidence)
            out["image_url"].append(main["large"] if main else None)
            out["details"].append({k: v for k, v in (details or {}).items() if v not in (None, "", [], {})})
        return out

    return metadata.map(
        clean_batch, batched=True, desc="Cleaning products",
        remove_columns=["images", "videos", "bought_together", "categories"],
    )


def filter_products(metadata: Dataset, min_words: int) -> Dataset:
    """Keep English products with enough text.

    Args:
        metadata: Products from `clean_products`.
        min_words: Fewest words a product text needs.
    """
    return metadata.filter(
        lambda english, texts: [e and len(t.split()) >= min_words for e, t in zip(english, texts)],
        input_columns=["is_english", "text"], batched=True, desc="Filtering products",
    ).remove_columns("is_english")


#### Reviews ####
def clean_reviews(reviews: Dataset, product_ids: set[str]) -> Dataset:
    """Keep verified-purchase reviews with text, of products in `product_ids`.

    `text` becomes what gets encoded: the review title, then the review body.

    Args:
        reviews: Raw reviews.
        product_ids: Products whose reviews are kept.
    """
    reviews = reviews.filter(
        lambda ids, verified, texts: [
            i in product_ids and v is True and bool((t or "").strip())
            for i, v, t in zip(ids, verified, texts)
        ],
        input_columns=["parent_asin", "verified_purchase", "text"], batched=True, desc="Cleaning reviews",
    )
    return reviews.map(
        lambda titles, texts: {"text": [
            "\n\n".join(p for p in ((title or "").strip(), text.strip()) if p) for title, text in zip(titles, texts)
        ]},
        input_columns=["title", "text"], batched=True, desc="Building review text",
    )
