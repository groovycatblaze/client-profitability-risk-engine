from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def train_risk_model(df):
    df = df.copy()
    df["default"] = ((df["credit_utilization"] > 0.75) & (df["late_payments"] > 2)).astype(int)

    X = df[["credit_utilization", "late_payments", "tenure_years"]]
    y = df["default"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression()
    model.fit(X_scaled, y)

    df["risk_score"] = model.predict_proba(X_scaled)[:, 1]
    return df, model
