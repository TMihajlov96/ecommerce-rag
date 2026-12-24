import shutil
import sys
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from loguru import logger
from sentence_transformers import SentenceTransformer

from vectordb.scripts.config import EncodeDataConfig, EncoderConfig


CHUNK_SIZE = 1000  # rows encoded between two saves


def start_run(args: argparse.Namespace) -> tuple[EncodeDataConfig, Path, Path]:
    """Create a new run folder, or reopen the one to resume. Returns the config, data folder and run folder."""
    if args.resume:
        out_dir = Path(args.resume)
        with open(out_dir / "config.yaml", encoding="utf-8") as f:
            data_dir = Path(yaml.safe_load(f)["data"]["cleaned_data_dir"])
        return EncodeDataConfig.from_yaml(out_dir / "config.yaml"), data_dir, out_dir

    cfg, data_dir = EncodeDataConfig.from_yaml(args.config), Path(args.data_dir)
    if not (data_dir / "metadata.parquet").exists():
        raise FileNotFoundError(f"No metadata.parquet in {data_dir}: pass a prepare_data run folder")
    model_name = cfg.encoder.model_name.replace("/", "__")
    out_dir = Path(cfg.output_dir) / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{model_name}"
    out_dir.mkdir(parents=True, exist_ok=False)

    # copy the config with the data folder actually used, so the run folder records its input
    with open(args.config, encoding="utf-8") as f:
        run_cfg = yaml.safe_load(f)
    run_cfg["data"] = {"cleaned_data_dir": data_dir.as_posix()}
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(run_cfg, f, sort_keys=False)
    return cfg, data_dir, out_dir


def encode_texts(model: SentenceTransformer, enc: EncoderConfig, texts: list[str], parts_dir: Path) -> np.ndarray:
    """Encode texts chunk by chunk. Chunks already saved in `parts_dir` are loaded instead of encoded again."""
    parts_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    for start in range(0, len(texts), CHUNK_SIZE):
        part = parts_dir / f"{start}.npy"
        if not part.exists():
            embeddings = model.encode(
                texts[start:start + CHUNK_SIZE],
                batch_size=enc.batch_size,
                normalize_embeddings=enc.normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32)
            # save, then rename: a part that exists is always complete
            tmp = parts_dir / "tmp.npy"
            np.save(tmp, embeddings)
            tmp.replace(part)
            logger.info(f"{parts_dir.name}: {min(start + CHUNK_SIZE, len(texts))}/{len(texts)}")
        chunks.append(np.load(part))
    return np.concatenate(chunks)


def main(args: argparse.Namespace) -> None:
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    cfg, data_dir, out_dir = start_run(args)
    enc = cfg.encoder
    logger.add(out_dir / "run.log", level="INFO")
    logger.info(f"Encoding {data_dir} -> {out_dir}")

    model = SentenceTransformer(enc.model_name, device=enc.device)
    model.max_seq_length = enc.max_seq_length
    logger.info(f"Encoder {enc.model_name} on {model.device}, max_seq_length {model.max_seq_length}")

    for name in ("metadata", "reviews"):
        table = pq.read_table(data_dir / f"{name}.parquet").replace_schema_metadata(None)
        texts = table["text"].to_pylist()
        n_tokens = [len(ids) for ids in model.tokenizer(texts, verbose=False)["input_ids"]]
        logger.info(f"{name}: encoding {len(texts)} texts, "
                    f"{sum(n > enc.max_seq_length for n in n_tokens)} over {enc.max_seq_length} tokens get truncated")

        embeddings = encode_texts(model, enc, texts, out_dir / "parts" / name)

        # each embedding is stored in its own row, next to the IDs, text and metadata it belongs to
        column = pa.FixedSizeListArray.from_arrays(pa.array(embeddings.ravel()), embeddings.shape[1])
        pq.write_table(table.append_column("embedding", column), out_dir / f"{name}.parquet")
        logger.info(f"{name}: saved {len(texts)} rows with {embeddings.shape[1]}-dim embeddings")

    shutil.rmtree(out_dir / "parts")  # only needed to resume
    logger.success(f"Done -> {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Encode cleaned Amazon metadata and reviews.")
    parser.add_argument("-c", "--config", type=str, help="Path to encoder config YAML.")
    parser.add_argument("-d", "--data-dir", type=str,
                        help="prepare_data run folder to encode, e.g. results/data/2026-12-23_14-10-00.")
    parser.add_argument("--resume", type=str, help="Run folder of an interrupted run to continue (instead of -c and -d).")
    args = parser.parse_args()
    if not args.resume and not (args.config and args.data_dir):
        parser.error("pass --config and --data-dir, or --resume")
    return args

if __name__ == "__main__":
    main(parse_args())
