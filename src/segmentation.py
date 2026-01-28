from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def segment_clients(df, k=4):
    features = df[["profit", "risk_score"]]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=k, random_state=42)
    df["segment"] = kmeans.fit_predict(scaled)
    return df
