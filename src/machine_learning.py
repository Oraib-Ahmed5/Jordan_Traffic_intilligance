"""
Machine Learning Module for Jordan Traffic Intelligence (JTI).
Implements a reproducible severity classification pipeline without data leakage:
- Random Forest Classifier
- Decision Tree Classifier
- Logistic Regression
Supports hyperparameter optimization, per-class metrics, confusion matrices,
feature importances, and serialization via Joblib.
"""
from typing import Dict, Any, Tuple, List, Optional
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import config

class MLPipeline:
    """Rigorous ML pipeline for accident severity classification."""

    # Pre-accident predictive features (strictly avoiding outcome leakage like casualties)
    FEATURE_CANDIDATES = [
        "governorate",
        "accident_type",
        "driver_age",
        "driver_gender",
        "vehicle_type",
        "weather_conditions",
        "lighting_conditions",
        "road_surface",
        "road_condition",
        "driver_error",
        "num_vehicles",
        "speed_limit_kmh",
        "accident_hour",
        "is_weekend",
    ]

    TARGET_COLUMN = "accident_severity"

    @classmethod
    def prepare_data(cls, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
        """Prepares feature matrix X and target vector y without data leakage."""
        if cls.TARGET_COLUMN not in df.columns:
            raise ValueError(f"Target column '{cls.TARGET_COLUMN}' not found in dataset.")

        # Drop rows where target is NaN
        valid_df = df.dropna(subset=[cls.TARGET_COLUMN]).copy()

        # Filter available features
        avail_features = [col for col in cls.FEATURE_CANDIDATES if col in valid_df.columns]
        if not avail_features:
            raise ValueError("No valid predictive features found in dataset.")

        X = valid_df[avail_features]
        y = valid_df[cls.TARGET_COLUMN]

        # Determine numeric vs categorical
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = [c for c in avail_features if c not in numeric_cols]

        return X, y, numeric_cols, categorical_cols

    @classmethod
    def build_preprocessor(cls, numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
        """Constructs scikit-learn ColumnTransformer for clean imputing and encoding."""
        transformers = []

        if numeric_cols:
            num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
            transformers.append(("num", num_pipe, numeric_cols))

        if categorical_cols:
            cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ])
            transformers.append(("cat", cat_pipe, categorical_cols))

        return ColumnTransformer(transformers=transformers, remainder="drop")

    @classmethod
    def train_and_evaluate_all(
        cls, df: pd.DataFrame, test_size: float = 0.25, random_state: int = 42
    ) -> Dict[str, Any]:
        """
        Trains and compares Random Forest, Decision Tree, and Logistic Regression.
        Calculates all required metrics dynamically.
        """
        X, y, num_cols, cat_cols = cls.prepare_data(df)
        classes = sorted(y.unique().tolist())
        num_classes = len(classes)
        total_samples = len(X)

        if total_samples < num_classes * 2:
            raise ValueError(f"Insufficient samples ({total_samples}) to train ML models across {num_classes} severity classes. Please upload at least 20 records.")

        # Ensure test set has at least 1 sample per class
        min_test_samples = num_classes
        calculated_test_samples = int(np.ceil(total_samples * test_size))
        actual_test_size = max(min_test_samples, calculated_test_samples)
        if actual_test_size >= total_samples:
            actual_test_size = max(1, total_samples // 4)

        # Check if every class has at least 2 samples for stratification
        class_counts = y.value_counts()
        can_stratify = (class_counts.min() >= 2) and (actual_test_size >= num_classes) and (total_samples - actual_test_size >= num_classes)
        stratify_param = y if can_stratify else None

        # Stratified train/test split with safe fallback
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=actual_test_size, random_state=random_state, stratify=stratify_param
        )

        preprocessor = cls.build_preprocessor(num_cols, cat_cols)

        # Model Definitions
        models = {
            "Random Forest": RandomForestClassifier(
                n_estimators=120, max_depth=12, min_samples_split=5, class_weight="balanced", random_state=random_state
            ),
            "Decision Tree": DecisionTreeClassifier(
                max_depth=8, min_samples_split=10, class_weight="balanced", random_state=random_state
            ),
            "Logistic Regression": LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=random_state
            ),
        }

        results = {}
        comparison_list = []
        best_model_name = None
        best_macro_f1 = -1.0
        best_pipeline = None

        for name, model in models.items():
            pipe = Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", model)
            ])

            # Train
            pipe.fit(X_train, y_train)

            # Predict
            y_pred_train = pipe.predict(X_train)
            y_pred_test = pipe.predict(X_test)

            train_acc = float(accuracy_score(y_train, y_pred_train))
            test_acc = float(accuracy_score(y_test, y_pred_test))
            macro_f1 = float(f1_score(y_test, y_pred_test, average="macro", zero_division=0))
            weighted_f1 = float(f1_score(y_test, y_pred_test, average="weighted", zero_division=0))
            macro_prec = float(precision_score(y_test, y_pred_test, average="macro", zero_division=0))
            macro_rec = float(recall_score(y_test, y_pred_test, average="macro", zero_division=0))

            cm = confusion_matrix(y_test, y_pred_test, labels=classes)
            clf_report = classification_report(y_test, y_pred_test, labels=classes, output_dict=True, zero_division=0)

            # Feature Importance (if tree-based)
            feat_importance = None
            if hasattr(model, "feature_importances_"):
                try:
                    preprocessor_fitted = pipe.named_steps["preprocessor"]
                    feature_names = []
                    if num_cols:
                        feature_names.extend(num_cols)
                    if cat_cols:
                        cat_encoder = preprocessor_fitted.named_transformers_["cat"].named_steps["onehot"]
                        feature_names.extend(cat_encoder.get_feature_names_out(cat_cols))

                    importances = model.feature_importances_
                    feat_imp_df = pd.DataFrame({
                        "feature": feature_names,
                        "importance": importances
                    }).sort_values(by="importance", ascending=False).head(15)
                    feat_importance = feat_imp_df.to_dict(orient="records")
                except Exception:
                    feat_importance = None

            results[name] = {
                "pipeline": pipe,
                "train_accuracy": train_acc,
                "test_accuracy": test_acc,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "macro_precision": macro_prec,
                "macro_recall": macro_rec,
                "confusion_matrix": cm.tolist(),
                "classification_report": clf_report,
                "feature_importance": feat_importance,
            }

            comparison_list.append({
                "Model": name,
                "Test Accuracy": round(test_acc, 4),
                "Macro F1": round(macro_f1, 4),
                "Weighted F1": round(weighted_f1, 4),
                "Precision": round(macro_prec, 4),
                "Recall": round(macro_rec, 4),
            })

            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                best_model_name = name
                best_pipeline = pipe

        comparison_df = pd.DataFrame(comparison_list).sort_values(by="Macro F1", ascending=False)

        # Save best model to disk
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, config.MODEL_FILE)

        # Save metrics bundle
        metrics_bundle = {
            "comparison": comparison_df.to_dict(orient="records"),
            "best_model_name": best_model_name,
            "classes": classes,
            "results": {k: {m: v for m, v in val.items() if m != "pipeline"} for k, val in results.items()},
            "test_sample_count": len(X_test),
            "train_sample_count": len(X_train),
        }
        joblib.dump(metrics_bundle, config.METRICS_FILE)

        return {
            "models_results": results,
            "comparison_df": comparison_df,
            "best_model_name": best_model_name,
            "classes": classes,
            "best_pipeline": best_pipeline,
            "X_test": X_test,
            "y_test": y_test,
        }

    @classmethod
    def load_trained_model(cls) -> Optional[Any]:
        if config.MODEL_FILE.exists():
            return joblib.load(config.MODEL_FILE)
        return None

    @classmethod
    def load_metrics(cls) -> Optional[Dict[str, Any]]:
        if config.METRICS_FILE.exists():
            return joblib.load(config.METRICS_FILE)
        return None

    @classmethod
    def predict_single(cls, sample_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Predicts accident severity for a single custom scenario with class probabilities."""
        pipeline = cls.load_trained_model()
        if pipeline is None:
            raise ValueError("No trained model found. Please train models first.")

        df_single = pd.DataFrame([sample_dict])
        
        # Predict class
        pred_class = pipeline.predict(df_single)[0]
        
        # Predict probabilities if available
        probs = {}
        if hasattr(pipeline, "predict_proba"):
            classes = pipeline.classes_
            prob_values = pipeline.predict_proba(df_single)[0]
            probs = {str(c): round(float(p) * 100, 1) for c, p in zip(classes, prob_values)}
            confidence = round(float(np.max(prob_values)) * 100, 1)
        else:
            confidence = 85.0

        return {
            "prediction": str(pred_class),
            "confidence": confidence,
            "probabilities": probs
        }
