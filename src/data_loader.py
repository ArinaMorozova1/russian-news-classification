"""Load the Russian news headline dataset."""

import pandas as pd
from datasets import load_dataset

DATASET_NAME = "ai-forever/headline-classification"


def load_news_data() -> dict[str, pd.DataFrame]:
    dataset = load_dataset(DATASET_NAME)

    return {
        split_name: split.to_pandas()
        for split_name, split in dataset.items()
    }