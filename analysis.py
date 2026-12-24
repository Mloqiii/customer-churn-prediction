"""Predict telecom customer churn and build an interactive dashboard."""
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
            "master/data/Telco-Customer-Churn.csv")
LABELS = {
    "Contract": "Contract", "tenure": "Time as a customer", "InternetService": "Internet",
    "TechSupport": "Tech support", "PaymentMethod": "Payment method", "SeniorCitizen": "Senior citizen",
    "TotalCharges": "Total paid so far", "MonthlyCharges": "Monthly bill",
    "PaperlessBilling": "Paperless billing", "OnlineSecurity": "Online security",
}
FIELDS = ["Contract", "InternetService", "TechSupport", "tenure"]
SEGMENTS = FIELDS + ["PaymentMethod", "SeniorCitizen"]
TENURE = {3: "First 3 months", 12: "4 to 12 months", 24: "1 to 2 years", 48: "2 to 4 years", 72: "Over 4 years"}


def load(source=DATA_URL) -> pd.DataFrame:
    df = pd.read_csv(source)
    # Blank TotalCharges belong to brand-new customers who have not been billed yet
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df.drop(columns="customerID")


def groups(df: pd.DataFrame) -> pd.DataFrame:
    """The customer details shown on the dashboard, in plain words and a fixed order."""
    out = df[SEGMENTS].copy()
    out["InternetService"] = out["InternetService"].replace(
        {"Fiber optic": "Fibre optic", "No": "No internet"})
    out["TechSupport"] = out["TechSupport"].replace("No internet service", "No internet")
    out["PaymentMethod"] = out["PaymentMethod"].str.replace(" (automatic)", ", automatic", regex=False)
    out["tenure"] = pd.cut(df["tenure"], [-1, *TENURE], labels=list(TENURE.values()))
    return out.apply(lambda s: s if s.name == "tenure" else s.astype("category"))


def build_model(estimator, X: pd.DataFrame):
    numeric = X.select_dtypes("number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    prep = make_column_transformer(
        (StandardScaler(), numeric),
        (OneHotEncoder(handle_unknown="ignore"), categorical),
    )
    return make_pipeline(prep, estimator)


def run(df: pd.DataFrame) -> dict:
    X, y = df.drop(columns="Churn"), df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)

    candidates = {
        "Logistic regression": LogisticRegression(max_iter=2000),
        "Random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=42),
        "Gradient boosting": GradientBoostingClassifier(random_state=42),
    }
    # The model is chosen by cross-validation on training data only
    cv = {name: cross_val_score(build_model(est, X), X_train, y_train,
                                cv=5, scoring="roc_auc").mean()
          for name, est in candidates.items()}
    best = max(cv, key=cv.get)

    models = []
    for name, est in candidates.items():
        fitted = build_model(est, X).fit(X_train, y_train)
        prob = fitted.predict_proba(X_test)[:, 1]
        models.append({"name": name, "cv": round(float(cv[name]), 3),
                       "test": round(float(roc_auc_score(y_test, prob)), 3)})
        if name == best:
            chosen, chosen_prob = fitted, prob

    importance = permutation_importance(
        chosen, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=42)
    drivers = sorted(zip(X.columns, importance.importances_mean),
                     key=lambda p: p[1], reverse=True)[:8]

    shown = groups(df)
    segments = {}
    for column in SEGMENTS:
        grouped = df.groupby(shown[column], observed=True)["Churn"].agg(["mean", "size"])
        if column != "tenure":
            grouped = grouped.sort_values("mean", ascending=False)
        segments[LABELS[column]] = [
            {"label": str(i), "rate": round(float(r["mean"]) * 100, 1), "n": int(r["size"])}
            for i, r in grouped.iterrows()]
    codes = pd.DataFrame({c: shown[c].cat.codes for c in FIELDS}).assign(churn=df["Churn"])
    # Highest risk first, with the bill, so the page can work out what a call is worth
    ranked = sorted(zip(chosen_prob, y_test, X_test["MonthlyCharges"]), key=lambda r: -r[0])

    return {
        "customers": len(df),
        "churn_rate": round(float(df["Churn"].mean()) * 100, 1),
        "best": best,
        "models": models,
        "drivers": [{"label": LABELS.get(c, c), "value": round(float(v), 4)} for c, v in drivers],
        "segments": segments,
        "fields": [{"name": LABELS[c], "options": shown[c].cat.categories.tolist()} for c in FIELDS],
        "rows": codes.to_numpy().tolist(),
        "scores": [[round(float(p), 3), int(t), float(c)] for p, t, c in ranked],
    }


def main() -> None:
    results = run(load())
    template = Path("dashboard.html").read_text(encoding="utf-8")
    Path("site").mkdir(exist_ok=True)
    Path("site/index.html").write_text(
        template.replace("__DATA__", json.dumps(results)), encoding="utf-8")
    print(results["best"], results["models"])


if __name__ == "__main__":
    main()
