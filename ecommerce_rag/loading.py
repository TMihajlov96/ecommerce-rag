import os

from datasets import Dataset, load_dataset

from ecommerce_rag.config import DatasetConfig


def load_raw_data(cfg: DatasetConfig) -> tuple[Dataset, Dataset]:
    """Load the raw product metadata and reviews from Hugging Face.

    Not streamed: `datasets` keeps an Arrow copy in cache_dir and reuses it on the next run.

    Args:
        cfg: Dataset location, endpoints and cache folder.
    """
    hf = dict(split="train", cache_dir=cfg.cache_dir, token=os.getenv("HF_TOKEN"))
    metadata = load_dataset("json", data_files=f"{cfg.url}/{cfg.metadata_endpoint}/meta_{cfg.subset}.jsonl", **hf)
    reviews = load_dataset("json", data_files=f"{cfg.url}/{cfg.reviews_endpoint}/{cfg.subset}.jsonl", **hf)
    return metadata, reviews
