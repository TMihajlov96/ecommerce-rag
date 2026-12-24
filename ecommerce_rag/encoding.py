import numpy as np
import pyarrow as pa
from loguru import logger
from sentence_transformers import SentenceTransformer

from ecommerce_rag.config import EncoderConfig


def load_encoder(cfg: EncoderConfig) -> SentenceTransformer:
    """Load the sentence-transformers model.

    Args:
        cfg: Model name, device and maximum text length.
    """
    encoder = SentenceTransformer(cfg.model_name, device=cfg.device)
    encoder.max_seq_length = cfg.max_seq_length
    logger.info(f"Encoder {cfg.model_name} on {encoder.device}, max_seq_length {cfg.max_seq_length}")
    return encoder


def count_truncated(encoder: SentenceTransformer, texts: list[str]) -> int:
    """Count the texts that are longer than the encoder reads.

    Args:
        encoder: Model from `load_encoder`.
        texts: Texts to check.
    """
    token_ids = encoder.tokenizer(texts, verbose=False)["input_ids"]
    return sum(len(ids) > encoder.max_seq_length for ids in token_ids)


def encode_texts(encoder: SentenceTransformer, texts: list[str], cfg: EncoderConfig) -> np.ndarray:
    """Encode texts into float32 vectors.

    Args:
        encoder: Model from `load_encoder`.
        texts: Texts to encode.
        cfg: Batch size and normalisation.
    """
    embeddings = encoder.encode(
        texts, batch_size=cfg.batch_size, normalize_embeddings=cfg.normalize, show_progress_bar=True
    )
    return embeddings.astype(np.float32)


def add_embeddings(table: pa.Table, embeddings: np.ndarray) -> pa.Table:
    """Add an `embedding` column, so each row keeps its ID, text and metadata next to its vector.

    Args:
        table: Rows that were encoded.
        embeddings: One vector per row, in the same order.
    """
    column = pa.FixedSizeListArray.from_arrays(pa.array(embeddings.ravel()), embeddings.shape[1])
    # the old schema metadata does not describe the new column
    return table.replace_schema_metadata(None).append_column("embedding", column)
