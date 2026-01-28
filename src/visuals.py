import matplotlib.pyplot as plt
import seaborn as sns

def plot_profit_risk(df):
    plt.figure(figsize=(8,6))
    sns.scatterplot(
        data=df,
        x="profit",
        y="risk_score",
        hue="segment",
        palette="tab10"
    )
    plt.title("Client Profitability vs Risk Segments")
    plt.tight_layout()
    plt.savefig("outputs/profit_risk_segments.png")
