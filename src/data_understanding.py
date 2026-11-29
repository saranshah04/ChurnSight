import pandas as pd
import numpy as np


df = pd.read_csv("data/raw/Telco-Customer-Churn.csv")
print(df)
print("Dataset Shape:", df.shape)
print(df.head())
print(df.head(10))
print(df.columns)
print(df.dtypes)
df.info()
print(df.describe())
print(df.describe(include="all"))
print(df.isnull().sum())
print(df["Churn"].value_counts())
print(df["Churn"].value_counts(normalize=True) * 100)
print("Gender:")
print(df["gender"].value_counts())

print("\nContract:")
print(df["Contract"].value_counts())

print("\nInternet Service:")
print(df["InternetService"].value_counts())

print("\nPayment Method:")
print(df["PaymentMethod"].value_counts())
print("Duplicate Rows:", df.duplicated().sum())
