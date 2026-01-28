import numpy as np
import pandas as pd

def generate_client_data(n=500):
    np.random.seed(42)

    data = pd.DataFrame({
        "client_id": range(1, n + 1),
        "annual_revenue": np.random.normal(2_000_000, 500_000, n).clip(200_000),
        "service_cost": np.random.normal(800_000, 200_000, n).clip(100_000),
        "credit_utilization": np.random.uniform(0.2, 0.95, n),
        "tenure_years": np.random.randint(1, 15, n),
        "late_payments": np.random.poisson(1.5, n)
    })

    data["profit"] = data["annual_revenue"] - data["service_cost"]
    return data
