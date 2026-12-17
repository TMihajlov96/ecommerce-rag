from datasets import Dataset
from pathlib import Path

def save_dataset(ds: Dataset, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(path))
    print(f"Saved {len(ds)} rows -> {path}")


def split_dataset(ds: Dataset, predicate, column: str, desc: str, num_proc: int | None = None):
    """Return (kept, removed). The predicate is defined once, so the two sides can't drift apart."""
    kept = ds.filter(
        predicate, input_columns=[column], batched=True,
        num_proc=num_proc, desc=f"{desc} [kept]",
    )
    removed = ds.filter(
        lambda values: [not k for k in predicate(values)],
        input_columns=[column], batched=True,
        num_proc=num_proc, desc=f"{desc} [removed]",
    )
    return kept, removed