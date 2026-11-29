
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv(
    "data/processed/cleaned_customer_churn.csv"
)

df = df.drop(columns=["customerID"])

X = df.drop(columns=["Churn"])

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

categorical_columns = X_train.select_dtypes(
    include=["object", "str"]
).columns.tolist()

numerical_columns = X_train.select_dtypes(
    include="number"
).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_columns
        )
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ]
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/best_churn_model.pkl"
)

print("Model Training Completed!")

print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nModel Saved Successfully!")

print("Saved Location: models/best_churn_model.pkl")
