import sqlite3
from contextlib import closing

import pandas as pd


def export_training_rows() -> None:
    with closing(sqlite3.connect("file:data/churn.db?mode=ro", uri=True)) as conn:
        profiles = pd.read_sql_query("SELECT * FROM customers", conn)

    profiles.drop(columns="customer_id").to_csv("data/training_rows.csv", index=False)
    print(f"Exported {len(profiles):,} profiles. Feature engineering runs after the training split.")


if __name__ == "__main__":
    export_training_rows()
