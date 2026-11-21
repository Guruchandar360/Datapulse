import sqlite3
import pandas as pd
import os

DB_PATH = 'data/churn.db'
CSV_PATH = 'data/raw/customers.csv'
CHUNK_SIZE = 50_000

os.makedirs('data', exist_ok=True)
conn = sqlite3.connect(DB_PATH)

# Drop existing table to avoid stale data from previous runs
conn.execute("DROP TABLE IF EXISTS customers")
conn.commit()
print("Cleared old data.")

for i, chunk in enumerate(pd.read_csv(CSV_PATH, chunksize=CHUNK_SIZE, keep_default_na=False)):
    chunk.to_sql('customers', conn, if_exists='append', index=False)
    if i % 5 == 0:
        print(f"Ingested {(i+1)*CHUNK_SIZE:,} rows...")

conn.execute("CREATE INDEX IF NOT EXISTS idx_churn ON customers(churn)")
conn.execute("CREATE INDEX IF NOT EXISTS idx_tenure ON customers(tenure_months)")
conn.commit()
conn.close()
print("Ingestion complete. Indexes created.")
