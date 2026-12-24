"""Download and inspect the Russian news headline dataset."""
from datasets import load_dataset

DATASET_NAME = "ai-forever/headline-classification"

def main() -> None:
    dataset = load_dataset(DATASET_NAME)
    print(f"Dataset: {DATASET_NAME}")
    print(f"Splits: {list(dataset.keys())}")

    for split_name, split in dataset.items():
        print(f"\\n--- {split_name} ---")
        print(f"Rows: {len(split)}")
        print(f"Columns: {split.column_names}")
        if len(split):
            print("First record:")
            print(split[0])

        frame = split.to_pandas()
        candidates = [
            c for c in frame.columns
            if any(word in c.lower() for word in ("label", "category", "class"))
        ]
        for column in candidates:
            print(f"\\nValue counts for {column}:")
            print(frame[column].value_counts(dropna=False).head(30))

if __name__ == "__main__":
    main()
