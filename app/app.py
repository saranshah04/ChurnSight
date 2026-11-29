
import os
import pandas as pd
import joblib

from flask import Flask, render_template, request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

model = joblib.load(
    os.path.join(BASE_DIR, "models", "best_churn_model.pkl")
)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/terms")
def terms():
    return render_template("terms.html")


@app.route("/predict", methods=["POST"])
def predict():

    customer_info = {
        "customer_id": request.form.get("customer_id", ""),
        "customer_name": request.form.get("customer_name", ""),
        "city": request.form.get("city", ""),
        "email": request.form.get("email", ""),
        "phone": request.form.get("phone", "")
    }

    customer_data = {
        "gender": request.form["gender"],
        "SeniorCitizen": int(request.form["SeniorCitizen"]),
        "Partner": request.form["Partner"],
        "Dependents": request.form["Dependents"],
        "tenure": int(request.form["tenure"]),
        "PhoneService": request.form["PhoneService"],
        "MultipleLines": request.form["MultipleLines"],
        "InternetService": request.form["InternetService"],
        "OnlineSecurity": request.form["OnlineSecurity"],
        "OnlineBackup": request.form["OnlineBackup"],
        "DeviceProtection": request.form["DeviceProtection"],
        "TechSupport": request.form["TechSupport"],
        "StreamingTV": request.form["StreamingTV"],
        "StreamingMovies": request.form["StreamingMovies"],
        "Contract": request.form["Contract"],
        "PaperlessBilling": request.form["PaperlessBilling"],
        "PaymentMethod": request.form["PaymentMethod"],
        "MonthlyCharges": float(request.form["MonthlyCharges"]),
        "TotalCharges": float(request.form["TotalCharges"])
    }

    customer_df = pd.DataFrame([customer_data])

    prediction = int(model.predict(customer_df)[0])

    probabilities = model.predict_proba(customer_df)[0]
    classes = list(model.classes_)
    churn_index = classes.index(1)

    churn_probability = float(probabilities[churn_index]) * 100
    stay_probability = 100 - churn_probability

    if prediction == 1:
        result = "Customer is likely to Churn"
    else:
        result = "Customer is likely to Stay"

    if churn_probability >= 60:
        risk_level = "HIGH RISK"
    elif churn_probability >= 30:
        risk_level = "MEDIUM RISK"
    else:
        risk_level = "LOW RISK"

    return render_template(
        "result.html",
        prediction=result,
        customer_info=customer_info,
        customer_data=customer_data,
        churn_probability=round(churn_probability, 2),
        stay_probability=round(stay_probability, 2),
        risk_level=risk_level,
        model_name="Logistic Regression"
    )


if __name__ == "__main__":
    app.run(debug=True)
