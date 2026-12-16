import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

FEATURE_RENAME = {
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}
FEATURES = list(FEATURE_RENAME.values())
TARGET = "Machine failure"

BEST_N_ESTIMATORS = 300
BEST_MAX_DEPTH = None
RANDOM_STATE = 42


def load_data(path: str = "data/ai4i2020.csv"):
    df = pd.read_csv(path)
    df = df.rename(columns=FEATURE_RENAME)
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )


def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=BEST_N_ESTIMATORS,
        max_depth=BEST_MAX_DEPTH,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model


def main():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)

    preds = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "f1_score": float(f1_score(y_test, preds, zero_division=0)),
    }

    joblib.dump(model, "model.joblib")
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()