import os
from data_generator import generate_client_data
from risk_model import train_risk_model
from segmentation import segment_clients
from visuals import plot_profit_risk

os.makedirs("outputs", exist_ok=True)

df = generate_client_data()
df, model = train_risk_model(df)
df = segment_clients(df)

df.to_csv("outputs/client_scorecard.csv", index=False)
plot_profit_risk(df)

print("Client scorecard generated")
print("Outputs saved in /outputs")
