"""Load the two unmodified UCI tables shared by DT and RF."""

from hashlib import sha256
from io import BytesIO
from urllib.request import urlopen

import pandas as pd

from .config import RAW_DIR, TABLES_DIR, UCI_IDS


# Pin the original CSV bytes, including row order, before sharing row IDs.
SHA256 = {
    "spambase": "d86711ceadadd177f09ca816fffa79d82edf5007b585a836c112462e2c217c0d",
    "dry_bean": "c91a086bb4357e69409d23287ec22be1be9512145cead1d8ca988c918be38fcb",
}


def source_url(name: str) -> str:
    if name not in UCI_IDS:
        raise ValueError(f"Unknown dataset {name!r}. Choose from {list(UCI_IDS)}.")
    return f"https://archive.ics.uci.edu/static/public/{UCI_IDS[name]}/data.csv"


def load_dataset(name: str) -> tuple[pd.DataFrame, pd.Series]:
    """Return numeric features and original class labels, indexed by source row."""
    url = source_url(name)
    path = RAW_DIR / f"{name}.csv"
    cached = path.is_file()
    if cached:
        raw = path.read_bytes()
    else:
        with urlopen(url, timeout=45) as response:
            raw = response.read()

    if sha256(raw).hexdigest() != SHA256[name]:
        source = path if cached else url
        raise ValueError(f"Unexpected SHA-256 for {source}. Verify the source before using row IDs.")

    frame = pd.read_csv(BytesIO(raw))
    frame.index.name = "row_id"
    y = frame.pop("Class")
    if not cached:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return frame, y


def main() -> None:
    summaries = []
    for name, uci_id in UCI_IDS.items():
        X, y = load_dataset(name)
        summaries.append({
            "dataset": name,
            "uci_id": uci_id,
            "n_samples": len(X),
            "n_features": X.shape[1],
            "n_classes": y.nunique(),
            "target": y.name,
            "missing_features": int(X.isna().sum().sum()),
            "missing_labels": int(y.isna().sum()),
            "source_url": source_url(name),
        })
    overview = pd.DataFrame(summaries)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    overview.to_csv(TABLES_DIR / "dataset_overview.csv", index=False, lineterminator="\n")
    print(overview.to_string(index=False))


if __name__ == "__main__":
    main()
