# ecommerce-rag

This repository contains code for an e-commerce RAG project. It currently builds the knowledge base: Amazon products and their reviews are cleaned, encoded with [bge-m3](https://huggingface.co/BAAI/bge-m3) and stored in a local [Chroma](https://www.trychroma.com/) database for semantic search. There is no answer generation yet.

The data is the `Amazon_Fashion` subset of [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023).

## Setup

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Optionally, put a Hugging Face token in a `.env` file at the repository root. `prepare_data.py` uses it when downloading the dataset:

```
HF_TOKEN=<your token>
```

## Build the knowledge base

Run the three stages in order, from the repository root (paths in the configs are relative to it):

```bash
uv run python scripts/prepare_data.py -c configs/amazon_fashion/preparation.yaml -o results/data/amazon_fashion_10k
uv run python scripts/encode.py -c configs/amazon_fashion/encoding.yaml -o results/embeddings/amazon_fashion_10k
uv run python scripts/build_index.py -c configs/amazon_fashion/indexing.yaml
```

| Stage | What it does | Output |
|---|---|---|
| `prepare_data.py` | Cleans products and reviews, then samples 10,000 products and keeps all of their cleaned reviews | `metadata.parquet`, `reviews.parquet`, `images.parquet` |
| `encode.py` | Encodes the `text` column of products and reviews | The same `metadata.parquet` and `reviews.parquet`, with an `embedding` column |
| `build_index.py` | Uploads text, vectors and metadata to Chroma | `products` and `reviews` collections in `vectordb/.chroma` |

Things to know:

- **Each stage reads the previous one's folder from its config.** The `-o` folders above match `preparation_dir` in `encoding.yaml` and `encoding_dir` in `indexing.yaml`. Without `-o`, a run goes to a new timestamped folder and you have to update those paths.
- **Runs are never overwritten.** `prepare_data.py` and `encode.py` stop if the output folder already exists. Each run folder also holds the `config.yaml` it used and a log.
- **`build_index.py` stops if the collections already exist.** Pass `--overwrite` to delete and rebuild them.
- **Encoding uses a GPU if one is available**, otherwise the CPU, which is much slower. Set `encoder.device` in `encoding.yaml` to choose.

### What data preparation keeps

- **Products:** English, with at least 3 words of text. HTML and CSS are removed from the title, description and features, which together form the encoded text.
- **Reviews:** verified purchases with text, for products that passed the filters. The encoded text is the review title and body.
- **Sample:** products with a price, an image and reviews are picked first, and the rest are filled at random.

Thresholds, sample size and seed are set in `preparation.yaml`. Unknown keys in any config raise an error.

## Query the index

The collections have no embedding function, so encode queries with the same model and settings as the documents:

```python
import chromadb
from sentence_transformers import SentenceTransformer

encoder = SentenceTransformer("BAAI/bge-m3")
encoder.max_seq_length = 1024

client = chromadb.PersistentClient(path="vectordb/.chroma")
products = client.get_collection("products")

results = products.query(
    query_embeddings=encoder.encode(["warm winter coat for women"], normalize_embeddings=True),
    n_results=5,
    where={"average_rating": {"$gte": 4.0}},
    include=["documents", "metadatas", "distances"],
)
for metadata, distance in zip(results["metadatas"][0], results["distances"][0]):
    print(f"{distance:.3f}  {metadata['title']}")
```

Distances are cosine distances, so lower is closer. Missing metadata values are stored as `False`. Reviews link to their product through `parent_asin`.

## Repository layout

```
configs/amazon_fashion/   one YAML per stage
ecommerce_rag/            package with the code behind each stage
scripts/                  command-line entry point for each stage
notebooks/                dataset exploration and Chroma experiments
results/                  run outputs (not in git)
vectordb/                 Chroma database (not in git)
```

The notebooks are exploratory: some read outputs of earlier pipeline versions and will not run on a fresh clone.

## License

[Apache 2.0](LICENSE)
