import sqlite3
import pandas as pd
import numpy as np

conn = sqlite3.connect('data/churn.db')
df = pd.read_sql("SELECT * FROM customers", conn)
conn.close()

# Mirror the exact normalized features used in data generation
df['tenure_n'] = df['tenure_months'] / 72
df['monthly_n'] = (df['monthly_charges'] - 20) / 100
df['support_n'] = df['num_support_calls'] / 10
df['late_n'] = df['late_payments'] / 5

# Additional engineered features
df['charge_per_product'] = df['monthly_charges'] / df['num_products']
df['support_call_rate'] = df['num_support_calls'] / (df['tenure_months'] + 1)
df['is_high_value'] = (df['monthly_charges'] > df['monthly_charges'].quantile(0.75)).astype(int)
df['tenure_bucket'] = pd.cut(df['tenure_months'],
                              bins=[0,12,24,48,72],
                              labels=[0,1,2,3]).astype(int)
df['risk_score'] = (
    - 0.5 * df['tenure_n']
    - 0.3 * df['has_contract']
    + 0.4 * df['support_n']
    + 0.3 * df['late_n']
    + 0.1 * df['monthly_n']
)

# One-hot encode categoricals
df = pd.get_dummies(df, columns=['payment_method','internet_service',
                                  'region','age_group'], drop_first=True)
df = df.drop(columns=['customer_id'])

df.to_csv('data/features.csv', index=False)
print(f"Features saved: {df.shape[0]:,} rows × {df.shape[1]} columns")