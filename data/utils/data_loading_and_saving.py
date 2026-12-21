from datasets import Dataset, load_dataset
from pathlib import Path

def stream_jsonl(data_file: str, cache_dir: str | None = None, hf_token: str | None = None):
    return load_dataset(
        "json",
        data_files=data_file,
        split="train",
        cache_dir=cache_dir,
        streaming=True,
        token=hf_token,
    )

def save_dataset(ds: Dataset, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(path))
    print(f"Saved {len(ds)} rows -> {path}")


def split_dataset(ds: Dataset, predicate, column: str | list[str], desc: str, num_proc: int | None = None):
    """Return (kept, removed). The predicate runs once per row; both sides come from the same result.

    With several columns, the predicate gets one batch per column: predicate(col1_values, col2_values).
    """
    columns = [column] if isinstance(column, str) else column
    keep = ds.map(
        lambda *values: {"_keep": predicate(*values)},
        input_columns=columns, batched=True, remove_columns=ds.column_names,
        num_proc=num_proc, desc=desc,
    )["_keep"]
    kept_idx = [i for i, k in enumerate(keep) if k]
    removed_idx = [i for i, k in enumerate(keep) if not k]
    return ds.select(kept_idx), ds.select(removed_idx)