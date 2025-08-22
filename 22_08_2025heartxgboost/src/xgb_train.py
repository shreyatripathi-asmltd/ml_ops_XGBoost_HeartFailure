# src/xgb_train.py
# Train XGBoost on heart.csv with preprocessing + class-imbalance handling.
# Saves (logs) the CURRENT model to MLflow, including signature & input example,
# and (if a registry is available) tags the newest version with alias "current".

import os
import warnings
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
load_dotenv()

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from xgboost import XGBClassifier

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from mlflow.models import infer_signature

# ----------------------------
# Env & MLflow configuration
# ----------------------------
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "heart_disease_xgboost")
ARTIFACT_LOCATION = os.getenv("MLFLOW_ARTIFACT_LOCATION", None)  # e.g. ./mlartifacts
REGISTERED_MODEL_NAME = os.getenv("MLFLOW_REGISTERED_MODEL_NAME", "xgb")  # optional

DATA_PATH = os.getenv("DATA_PATH", "data/heart_label_encoded.csv")
TARGET_COL = os.getenv("TARGET_COL", "HeartDisease")
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))

mlflow.set_tracking_uri(TRACKING_URI)

# Ensure experiment exists (optionally with artifact location)
client = MlflowClient(tracking_uri=TRACKING_URI)
exp = client.get_experiment_by_name(EXPERIMENT_NAME)
if exp is None:
    exp_id = client.create_experiment(
        name=EXPERIMENT_NAME,
        artifact_location=ARTIFACT_LOCATION if ARTIFACT_LOCATION else None
    )
else:
    exp_id = exp.experiment_id
mlflow.set_experiment(EXPERIMENT_NAME)

# ----------------------------
# Load data
# ----------------------------
df = pd.read_csv(DATA_PATH)
if TARGET_COL not in df.columns:
    raise ValueError(f"Target column '{TARGET_COL}' not found in {DATA_PATH}")

X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL].astype(int)

# Coerce object/category to string for OHE (if any remain)
for col in X.select_dtypes(include=["object", "category"]).columns:
    X[col] = X[col].astype(str)

categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
numeric_cols = [c for c in X.columns if c not in categorical_cols]

# ----------------------------
# Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)

# ----------------------------
# Compute class weight (balance)
# ----------------------------
# scale_pos_weight = (#negative / #positive) computed on TRAIN ONLY
neg, pos = np.bincount(y_train)
if pos == 0:
    raise ValueError("Training set has no positive samples; cannot compute scale_pos_weight.")
scale_pos_weight = neg / pos

# ----------------------------
# Preprocess & Model
# ----------------------------
# Handle case where there are no categorical columns (e.g., after label-encoding)
if len(categorical_cols) > 0:
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numeric_cols),
        ]
    )
else:
    preprocessor = "passthrough"  # only numeric features

xgb = XGBClassifier(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    eval_metric="logloss",
    scale_pos_weight=scale_pos_weight,   # imbalance handling
)

pipe = Pipeline(steps=[("prep", preprocessor), ("clf", xgb)])

# ----------------------------
# Train, Evaluate, Log
# ----------------------------
with mlflow.start_run(experiment_id=exp_id, run_name="xgb-train-with-metrics-and-save-current"):
    # Params
    mlflow.log_params({
        "model": "XGBClassifier",
        "n_estimators": xgb.n_estimators,
        "max_depth": xgb.max_depth,
        "learning_rate": xgb.learning_rate,
        "subsample": xgb.subsample,
        "colsample_bytree": xgb.colsample_bytree,
        "reg_lambda": xgb.reg_lambda,
        "random_state": RANDOM_STATE,
        "scale_pos_weight": scale_pos_weight,
        "categorical_cols": ",".join(categorical_cols),
        "numeric_cols": ",".join(numeric_cols),
        "data_path": DATA_PATH,
        "target": TARGET_COL,
        "test_size": TEST_SIZE,
    })

    # Fit
    pipe.fit(X_train, y_train)

    # Evaluate on untouched test set
    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    mlflow.log_metrics({
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    })

    # -------- Save the CURRENT model to MLflow --------
    # Add model signature & input example for reproducibility
    input_example = X_train.head(5).copy()
    try:
        signature = infer_signature(input_example, pipe.predict(input_example))
    except Exception:
        signature = None

    model_info = mlflow.sklearn.log_model(
        sk_model=pipe,
        artifact_path="model",
        signature=signature,
        input_example=input_example,
        registered_model_name=REGISTERED_MODEL_NAME if REGISTERED_MODEL_NAME else None,
    )

    # If a Model Registry is available, set alias "current" on this new version
    try:
        if REGISTERED_MODEL_NAME:
            run_id = mlflow.active_run().info.run_id
            # Find the version that was just created for this run
            versions = client.search_model_versions(
                f"name='{REGISTERED_MODEL_NAME}' and run_id='{run_id}'"
            )
            if versions:
                # pick the highest version for this run
                new_version = max(int(v.version) for v in versions)
                # set alias "current" to point to this version
                client.set_registered_model_alias(
                    name=REGISTERED_MODEL_NAME,
                    alias="current",
                    version=new_version,
                )
                # (optional) Move it to "Staging" without archiving others
                try:
                    client.transition_model_version_stage(
                        name=REGISTERED_MODEL_NAME,
                        version=new_version,
                        stage="Staging",
                        archive_existing_versions=False,
                    )
                except Exception:
                    pass
                print(f"✅ Registered model '{REGISTERED_MODEL_NAME}' version {new_version} set as alias 'current'.")
            else:
                print("ℹ️ Model registered, but could not resolve version for aliasing.")
    except Exception as e:
        print(f"ℹ️ Model registry aliasing skipped: {e}")

    # Save final feature names (post-OHE) for traceability
    try:
        if len(categorical_cols) > 0 and isinstance(pipe.named_steps.get("prep"), ColumnTransformer):
            ohe = pipe.named_steps["prep"].named_transformers_["cat"]
            cat_feature_names = ohe.get_feature_names_out(categorical_cols).tolist()
            final_feature_names = cat_feature_names + numeric_cols
        else:
            final_feature_names = numeric_cols  # passthrough only

        feat_path = "final_feature_names.csv"
        pd.Series(final_feature_names, name="feature").to_csv(feat_path, index=False)
        mlflow.log_artifact(feat_path)
        os.remove(feat_path)
    except Exception:
        pass

print("✅ Training complete. Metrics & model logged to MLflow (and aliased as 'current' if registry enabled).")
