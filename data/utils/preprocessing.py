import html
import random
import re
from functools import lru_cache

from datasets import Dataset
from fast_langdetect import LangDetectConfig, LangDetector
from sentence_transformers import SentenceTransformer

from .data_loading_and_saving import split_dataset, stream_jsonl
#### Language detection ####
@lru_cache(maxsize=1)
def _get_lang_detector() -> LangDetector:
    """fastText lid.176 language-ID model ('lite', ~1 MB, bundled with fast-langdetect).

    `max_input_length=None` classifies the whole text (the default cuts it to 80 characters).
    """
    return LangDetector(LangDetectConfig(model="lite", max_input_length=None))


def detect_language(text: str | list[str] | None) -> tuple[str, float]:
    """Classify the entire text with fastText. Returns (language code, confidence)."""
    if isinstance(text, list):  # descriptions are lists of strings
        text = " ".join(text)
    text = " ".join((text or "").split())  # fastText needs a single line
    if not text:
        return "unknown", 0.0
    prediction = _get_lang_detector().detect(text, k=1)[0]
    return prediction["lang"], prediction["score"]


def is_english(text: str | list[str] | None, min_confidence: float = 0.5) -> bool:
    """Remove a text only if fastText is confident (>= min_confidence) it is not English."""
    lang, score = detect_language(text)
    return lang == "en" or score < min_confidence


def _product_text(description: list[str] | None, features: list[str] | None) -> list[str]:
    """Description and features together: the product text that is checked for language."""
    return (description or []) + (features or [])


def non_english_examples(
    removed: Dataset, n: int = 15, seed: int = 42, id_key: str = "parent_asin",
) -> list[dict]:
    """Random sample of `n` removed products with their predicted language, for manual inspection."""
    idx = random.Random(seed).sample(range(len(removed)), min(n, len(removed)))
    examples = []
    for row in removed.select(idx):
        lang, score = detect_language(_product_text(row["description"], row["features"]))
        examples.append({
            id_key: row[id_key],
            "lang": lang,
            "score": round(score, 3),
            "description": "\n".join(row["description"] or []),
            "features": "\n".join(row["features"] or []),
        })
    return examples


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
    """Remove CSS and HTML from a text, keeping the text around it."""
    text = html.unescape(text)  # &nbsp; &reg; &#34; -> characters
    for pattern in _MARKUP_PATTERNS:
        text = pattern.sub(" ", text)
    return " ".join(text.split())


def _clean_markup_batch(batch: dict) -> dict:
    """Clean every string of `description` and `features`; strings that end up empty are dropped."""
    return {
        column: [[c for s in (texts or []) if (c := clean_markup(s))] for texts in batch[column]]
        for column in ("description", "features")
    }


def clean_metadata_markup(metadata: Dataset, num_proc: int | None = None) -> Dataset:
    return metadata.map(_clean_markup_batch, batched=True, num_proc=num_proc,
                        desc="Removing CSS/HTML from description and features")


#### Data cleaning ####
def _is_verified(values):
    return [v is True for v in values]


def _has_text(texts: list[str] | None) -> bool:
    return bool(texts) and any(s.strip() for s in texts)


def split_verified_purchases(reviews: Dataset, num_proc: int | None = None):
    return split_dataset(reviews, _is_verified, "verified_purchase",
                         "Verified purchases", num_proc)


def split_by_description_or_features(metadata: Dataset, num_proc: int | None = None):
    """Keep products that have a description, features, or both."""
    return split_dataset(
        metadata,
        lambda descriptions, features: [_has_text(d) or _has_text(f) for d, f in zip(descriptions, features)],
        ["description", "features"], "Products with description or features", num_proc,
    )


def split_english_products(
    metadata: Dataset, min_confidence: float = 0.5, num_proc: int | None = None,
):
    """Keep products whose description + features are English (see `is_english`)."""
    return split_dataset(
        metadata,
        lambda descriptions, features: [
            is_english(_product_text(d, f), min_confidence) for d, f in zip(descriptions, features)
        ],
        ["description", "features"], "Products with English text", num_proc,
    )


def split_reviews_by_product(
    reviews: Dataset, metadata: Dataset,
    id_key: str = "parent_asin", num_proc: int | None = None,
):
    kept_ids = set(metadata[id_key])
    return split_dataset(
        reviews, lambda ids: [i in kept_ids for i in ids], id_key,
        "Reviews with matching product", num_proc,
    )    

#### Dataset sampling ####
def sample_from_dataset(cache_dir, id_key, seed, n_samples, reviews_file, meta_records):
    # get HuggingFace token
    import os
    HF_TOKEN = os.getenv("HF_TOKEN")

    if HF_TOKEN:
        print(f"Fetched token sucessfully.\nPreview: {HF_TOKEN[:5]}")
    else: 
        raise ValueError("Token not found.")

    # sample from dataset
    rng = random.Random(seed)
    if n_samples < len(meta_records):
        meta_records = rng.sample(meta_records, n_samples)
    sampled_ids = {r[id_key] for r in meta_records}
    review_stream = stream_jsonl(reviews_file, cache_dir, HF_TOKEN)
    review_records = [r for r in review_stream if r[id_key] in sampled_ids]
    return meta_records,review_records

#### Creating embeddings ####
