import pandas as pd
import numpy as np

df = pd.read_csv("data/raw/Telco-Customer-Churn.csv")
print("Original Shape:", df.shape)
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)
print(df["TotalCharges"].dtype)
print("Missing Values:")
print(df.isnull().sum())
missing_rows = df[df["TotalCharges"].isnull()]

print(missing_rows)
condition = (
    df["TotalCharges"].isnull() &
    (df["tenure"] == 0)
)

df.loc[condition, "TotalCharges"] = 0
print("Remaining Missing Values:")
print(df.isnull().sum())

print("Duplicate Rows:", df.duplicated().sum())
for column in df.select_dtypes(include="str").columns:
    df[column] = df[column].str.strip()
    df.to_csv(
    "data/processed/cleaned_customer_churn.csv",
    index=False
)

print("Cleaned dataset saved successfully!")
print("Final Shape:", df.shape)