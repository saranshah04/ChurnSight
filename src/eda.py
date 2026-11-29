
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv("data/processed/cleaned_customer_churn.csv")
os.makedirs("reports", exist_ok=True)
churn_counts = df["Churn"].value_counts()
print("Customer Churn Counts:")
print(churn_counts)
churn_percentage = df["Churn"].value_counts(normalize=True) * 100
print("\nCustomer Churn Percentages:")
print(churn_percentage.round(2))
sns.countplot(data=df, x="Churn", order=["No", "Yes"])
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("reports/churn_distribution.png")
plt.show()
contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100
print("\nChurn Percentage by Contract:")
print(contract_churn.round(2))
contract_churn.plot(
    kind="bar",
    figsize=(9, 5)
)
plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Customer Percentage (%)")
plt.xticks(rotation=0)
plt.legend(title="Churn")
plt.tight_layout()
plt.savefig("reports/churn_by_contract.png")
plt.show()
print("\nAverage Tenure by Churn:")
print(df.groupby("Churn")["tenure"].mean().round(2))
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="Churn",
    y="tenure"
)
plt.title("Customer Tenure vs Churn")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")
plt.tight_layout()
plt.savefig("reports/tenure_vs_churn.png")
plt.show()
print("\nAverage Monthly Charges by Churn:")
print(
    df.groupby("Churn")["MonthlyCharges"]
    .mean()
    .round(2)
)
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges"
)
plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")
plt.tight_layout()
plt.savefig("reports/monthly_charges_vs_churn.png")
plt.show()
internet_churn = pd.crosstab(
    df["InternetService"],
    df["Churn"],
    normalize="index"
) * 100
print("\nChurn Percentage by Internet Service:")
print(internet_churn.round(2))
internet_churn.plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("Customer Churn by Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Customer Percentage (%)")
plt.xticks(rotation=0)
plt.legend(title="Churn")
plt.tight_layout()
plt.savefig("reports/churn_by_internet_service.png")
plt.show()
payment_churn = pd.crosstab(
    df["PaymentMethod"],
    df["Churn"],
    normalize="index"
) * 100
print("\nChurn Percentage by Payment Method:")
print(payment_churn.round(2))
payment_churn.plot(
    kind="bar",
    figsize=(10, 5)
)
plt.title("Customer Churn by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Customer Percentage (%)")
plt.xticks(rotation=20, ha="right")
plt.legend(title="Churn")
plt.tight_layout()
plt.savefig("reports/churn_by_payment_method.png")
plt.show()
numerical_df = df[
    ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
]
correlation = numerical_df.corr()
print("\nCorrelation Matrix:")
print(correlation.round(2))
plt.figure(figsize=(9, 6))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("reports/correlation_heatmap.png")
plt.show()
