import sys
import json
import argparse
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from datasets import Dataset, load_from_disk
from loguru import logger
from sentence_transformers import SentenceTransformer


#### Config ####
@dataclass
class EncoderConfig:
    model_name: str = "BAAI/bge-m3"
    batch_size: int = 32
    max_seq_length: int | None = 512
    normalize: bool = True
    device: str | None = None


@dataclass
class EncodeDataConfig:
    cleaned_data_dir: str
    output_dir: str = "results/embeddings"
    encoder: EncoderConfig = field(default_factory=EncoderConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "EncodeDataConfig":
        with open(path, "r", encoding="utf-8") as file:
            cfg = yaml.safe_load(file)
        return cls(
            cleaned_data_dir=cfg["data"]["cleaned_data_dir"],
            output_dir=cfg.get("output", {}).get("output_dir", "results/embeddings"),
            encoder=EncoderConfig(**(cfg.get("encoder") or {})),
        )


#### Text building ####
def _join(texts: list[str] | None) -> str:
    return "\n".join(t.strip() for t in (texts or []) if t and t.strip())


def _details_text(details: dict | None) -> str:
    # HF Datasets fills every `details` key seen anywhere in the dataset with None: skip those
    return "\n".join(f"{k}: {v}" for k, v in (details or {}).items() if v not in (None, ""))


def metadata_text(product: dict) -> str:
    """Title, features, description and details as one labelled text; empty fields are left out."""
    sections = {
        "Title": (product.get("title") or "").strip(),
        "Features": _join(product.get("features")),
        "Description": _join(product.get("description")),
        "Details": _details_text(product.get("details")),
    }
    return "\n\n".join(f"{name}:\n{text}" for name, text in sections.items() if text)


def review_text(review: dict) -> str:
    """Review title and body."""
    parts = [(review.get("title") or "").strip(), (review.get("text") or "").strip()]
    return "\n\n".join(p for p in parts if p)


#### Encoding and saving ####
def load_encoder(cfg: EncoderConfig) -> SentenceTransformer:
    logger.info(f"Loading encoder {cfg.model_name}")
    model = SentenceTransformer(cfg.model_name, device=cfg.device)
    if cfg.max_seq_length:
        model.max_seq_length = cfg.max_seq_length
    logger.info(f"Device: {model.device}, max_seq_length: {model.max_seq_length}")
    return model


def encode_texts(model: SentenceTransformer, texts: list[str], cfg: EncoderConfig) -> np.ndarray:
    return model.encode(
        texts,
        batch_size=cfg.batch_size,
        normalize_embeddings=cfg.normalize,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)


def save_embeddings(embeddings: np.ndarray, ids: pd.DataFrame, out_dir: Path) -> None:
    """Save embeddings and their IDs side by side; row i of ids.parquet belongs to embeddings[i]."""
    assert len(embeddings) == len(ids), "every embedding needs exactly one ID row"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", embeddings)
    ids.to_parquet(out_dir / "ids.parquet", index=False)
    logger.info(f"Saved {embeddings.shape} embeddings + IDs -> {out_dir}")


def encode_metadata(metadata: Dataset, model: SentenceTransformer, cfg: EncoderConfig, out_dir: Path) -> np.ndarray:
    """Encode one text per product; IDs: parent_asin (unique per product)."""
    texts = [metadata_text(p) for p in metadata]
    ids = pd.DataFrame({"parent_asin": metadata["parent_asin"], "text": texts})
    assert ids["parent_asin"].is_unique, "parent_asin must identify each product"

    logger.info(f"Encoding {len(texts)} products")
    embeddings = encode_texts(model, texts, cfg)
    save_embeddings(embeddings, ids, out_dir)
    return embeddings


def encode_reviews(reviews: Dataset, model: SentenceTransformer, cfg: EncoderConfig, out_dir: Path) -> np.ndarray:
    """Encode one text per review.

    Reviews have no unique ID in the source data (the same review can appear several times with an
    identical user_id + parent_asin + timestamp), so review_id is the row position in the cleaned
    reviews dataset. parent_asin links each review to its product embedding.
    """
    texts = [review_text(r) for r in reviews]
    ids = pd.DataFrame({
        "review_id": np.arange(len(reviews)),
        "parent_asin": reviews["parent_asin"],
        "asin": reviews["asin"],
        "user_id": reviews["user_id"],
        "timestamp": reviews["timestamp"],
        "rating": reviews["rating"],
        "text": texts,
    })

    logger.info(f"Encoding {len(texts)} reviews")
    embeddings = encode_texts(model, texts, cfg)
    save_embeddings(embeddings, ids, out_dir)
    return embeddings


#### Main ####
def main(args: argparse.Namespace) -> None:
    logger.remove()
    logger.add(sys.stderr, level=args.log_level)

    cfg = EncodeDataConfig.from_yaml(args.config)
    data_dir = Path(cfg.cleaned_data_dir)
    model_slug = cfg.encoder.model_name.replace("/", "__")
    out_dir = Path(cfg.output_dir) / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{model_slug}"

    logger.info(f"Loading cleaned data from {data_dir}")
    metadata = load_from_disk(str(data_dir / "kept" / "metadata"))
    reviews = load_from_disk(str(data_dir / "kept" / "reviews"))

    model = load_encoder(cfg.encoder)
    meta_emb = encode_metadata(metadata, model, cfg.encoder, out_dir / "metadata")
    review_emb = encode_reviews(reviews, model, cfg.encoder, out_dir / "reviews")

    manifest = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "source_data": str(data_dir),
        "encoder": asdict(cfg.encoder),
        "embedding_dim": int(meta_emb.shape[1]),
        "metadata": {"rows": len(meta_emb), "id_column": "parent_asin"},
        "reviews": {"rows": len(review_emb), "id_column": "review_id", "product_id_column": "parent_asin"},
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.success(f"Done -> {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Encode cleaned Amazon metadata and reviews.")
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to encoder config YAML.")
    parser.add_argument(
        "--log-level", type=str.upper, default="INFO",
        choices=["TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
