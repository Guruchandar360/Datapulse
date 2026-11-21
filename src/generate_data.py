from pathlib import Path

import pandas as pd
import numpy as np

np.random.seed(42)
N = 1_000_000

tenure = np.random.randint(1, 73, N)
monthly = np.round(np.random.uniform(20, 120, N), 2)
has_contract = np.random.choice([0, 1], N, p=[0.55, 0.45])
support_calls = np.random.randint(0, 11, N)
late_payments = np.random.randint(0, 6, N)
num_products = np.random.randint(1, 6, N)
has_streaming = np.random.randint(0, 2, N)
has_security = np.random.randint(0, 2, N)
payment_method = np.random.choice(['auto','manual','credit_card','bank_transfer'], N)
internet_service = np.random.choice(['DSL','Fiber','None'], N, p=[0.4,0.45,0.15])
region = np.random.choice(['North','South','East','West'], N)
age_group = np.random.choice(['18-25','26-35','36-50','50+'], N)

# Rule-based churn — hard learnable signal
churn = np.zeros(N, dtype=int)

# High risk: short tenure + no contract + high complaints
high_risk = (tenure < 12) & (has_contract == 0) & (support_calls >= 5)
churn[high_risk] = 1

# High risk: lots of late payments + no contract
churn[(late_payments >= 3) & (has_contract == 0)] = 1

# Medium risk: short tenure + high bill
churn[(tenure < 24) & (monthly > 80) & (support_calls >= 3)] = 1

# Low risk overrides: long tenure always retains
churn[tenure > 48] = 0

# Contract holders rarely churn
churn[(has_contract == 1) & (late_payments < 2)] = 0

# Add 8% random noise flip to make it realistic
flip_mask = np.random.rand(N) < 0.08
churn[flip_mask] = 1 - churn[flip_mask]

df = pd.DataFrame({
    'customer_id': [f'CUST{i:07d}' for i in range(N)],
    'tenure_months': tenure,
    'monthly_charges': monthly,
    'total_charges': np.round(tenure * monthly + np.random.normal(0, 50, N), 2),
    'num_products': num_products,
    'has_contract': has_contract,
    'payment_method': payment_method,
    'internet_service': internet_service,
    'num_support_calls': support_calls,
    'avg_daily_usage_gb': np.round(np.random.exponential(2.5, N), 2),
    'late_payments': late_payments,
    'has_streaming': has_streaming,
    'has_security': has_security,
    'region': region,
    'age_group': age_group,
    'churn': churn
})

output = Path("data/raw/customers.csv")
output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)
print(f"Generated {N:,} rows. Churn rate: {churn.mean():.2%}")
