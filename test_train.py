import numpy as np
from sklearn.metrics import f1_score
from train import load_data, train_model


def test_data_shape_and_features():
    X_train, X_test, _, _ = load_data()
    total_rows = len(X_train) + len(X_test)
    assert X_train.shape[1] == 5
    assert X_test.shape[1] == 5
    assert total_rows == 10000


def test_no_missing_values():
    X_train, X_test, y_train, y_test = load_data()
    assert X_train.isna().sum().sum() == 0
    assert X_test.isna().sum().sum() == 0
    assert y_train.isna().sum() == 0
    assert y_test.isna().sum() == 0


def test_predictions_shape_and_binary_values():
    X_train, X_test, y_train, _ = load_data()
    model = train_model(X_train, y_train)
    preds = model.predict(X_test)

    assert len(preds) == len(X_test)
    unique_vals = set(np.unique(preds).tolist())
    assert unique_vals.issubset({0, 1})


def test_f1_score_threshold():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    preds = model.predict(X_test)
    score = f1_score(y_test, preds, zero_division=0)

    assert score >= 0.70