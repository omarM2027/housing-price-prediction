import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import joblib

from utils import save_json

def build_preprocessor(X):
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    numeric = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric, num_cols),
            ("cat", categorical, cat_cols),
        ],
        remainder="drop",
    )
    return preprocessor

def main(args):
    df = pd.read_csv(args.data)
    y = df[args.target]
    X = df.drop(columns=[args.target])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pre = build_preprocessor(X_train)

    pipe_ridge = Pipeline(steps=[("pre", pre), ("model", Ridge(random_state=42))])
    pipe_rf = Pipeline(steps=[("pre", pre), ("model", RandomForestRegressor(random_state=42))])

    param_grid = [
        {"model": [Ridge(random_state=42)], "model__alpha": [0.1, 1.0, 10.0]},
        {"model": [RandomForestRegressor(random_state=42)], "model__n_estimators": [200, 400],
         "model__max_depth": [None, 10, 20]},
    ]

    grid = GridSearchCV(
        Pipeline(steps=[("pre", pre), ("model", Ridge())]),
        param_grid=param_grid,
        cv=5,
        n_jobs=-1,
        scoring="neg_root_mean_squared_error"
    )
    grid.fit(X_train, y_train)

    best = grid.best_estimator_
    preds = best.predict(X_test)

    metrics = {
        "MAE": float(mean_absolute_error(y_test, preds)),
        "RMSE": float(mean_squared_error(y_test, preds, squared=False)),
        "R2": float(r2_score(y_test, preds)),
        "best_params": grid.best_params_,
        "model_type": best.named_steps["model"].__class__.__name__
    }
    save_json(metrics, Path(args.outdir) / "metrics.json")
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    joblib.dump(best, Path(args.outdir) / "model.joblib")

    # Feature importance for RF
    if best.named_steps["model"].__class__.__name__ == "RandomForestRegressor":
        model = best.named_steps["model"]
        try:
            ohe = best.named_steps["pre"].transformers_[1][1].named_steps["onehot"]
            num_cols = best.named_steps["pre"].transformers_[0][2]
            cat_cols = best.named_steps["pre"].transformers_[1][2]
            cat_features = ohe.get_feature_names_out(cat_cols)
            feature_names = list(num_cols) + list(cat_features)
        except Exception:
            feature_names = [f"f{i}" for i in range(model.feature_importances_.shape[0])]
        importances = model.feature_importances_
        idx = np.argsort(importances)[-20:]
        plt.figure(figsize=(6,5))
        plt.barh(range(len(idx)), importances[idx])
        plt.yticks(range(len(idx)), [feature_names[i] for i in idx])
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(Path(args.outdir) / "feature_importance.png", dpi=200)

    print("Saved artifacts to", args.outdir)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True, help="Path to CSV")
    ap.add_argument("--target", type=str, required=True, help="Target column name")
    ap.add_argument("--outdir", type=str, default="artifacts")
    args = ap.parse_args()
    main(args)
