"""Train and evaluate Titanic survival classification models."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "titanic.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
NUMERICAL_FEATURES = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "CabinKnown"]
CATEGORICAL_FEATURES = ["Sex", "Embarked"]
FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def load_and_prepare_data(data_path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load raw Titanic data and create Task 1 features without fitting transforms."""
    data = pd.read_csv(data_path)
    required_columns = {
        "Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked",
        "Cabin",
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    data = data.copy()
    data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
    data["CabinKnown"] = data["Cabin"].notna().astype(int)
    features = data[FEATURE_COLUMNS]
    target = data["Survived"]
    return features, target


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing steps that will be fit only on training data."""
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_model_pipelines() -> dict[str, Pipeline]:
    """Return both required classifiers with independent preprocessing pipelines."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", RandomForestClassifier(random_state=42)),
            ]
        ),
    }


def evaluate_models(
    models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Calculate comparison metrics, predictions, and classification reports."""
    rows = []
    details = {}
    for model_name, model in models.items():
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision_score(y_test, predictions, zero_division=0),
                "Recall": recall_score(y_test, predictions, zero_division=0),
                "F1 Score": f1_score(y_test, predictions, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, probabilities),
            }
        )
        details[model_name] = {
            "predictions": predictions,
            "probabilities": probabilities,
            "confusion_matrix": confusion_matrix(y_test, predictions),
            "classification_report": classification_report(
                y_test, predictions, zero_division=0
            ),
        }
    return pd.DataFrame(rows), details


def save_visualizations(
    y_test: pd.Series,
    models: dict[str, Pipeline],
    comparison: pd.DataFrame,
    details: dict[str, dict[str, object]],
    results_dir: Path = RESULTS_DIR,
) -> None:
    """Save confusion-matrix, accuracy-comparison, and ROC-curve charts."""
    results_dir.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, len(models), figsize=(11, 4))
    for axis, (model_name, result) in zip(axes, details.items()):
        sns.heatmap(
            result["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Not Survived", "Survived"],
            yticklabels=["Not Survived", "Survived"],
            ax=axis,
        )
        axis.set_title(model_name)
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("Actual label")
    figure.suptitle("Confusion Matrices")
    figure.tight_layout()
    figure.savefig(results_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 5))
    sns.barplot(data=comparison, x="Model", y="Accuracy", hue="Model", legend=False, ax=axis)
    axis.set_ylim(0, 1)
    axis.set_title("Model Accuracy Comparison")
    axis.set_ylabel("Accuracy")
    axis.set_xlabel("")
    figure.tight_layout()
    figure.savefig(results_dir / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 5))
    for model_name, model in models.items():
        false_positive_rate, true_positive_rate, _ = roc_curve(
            y_test, details[model_name]["probabilities"]
        )
        auc = comparison.loc[comparison["Model"] == model_name, "ROC-AUC"].iloc[0]
        axis.plot(false_positive_rate, true_positive_rate, label=f"{model_name} (AUC = {auc:.3f})")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
    axis.set_title("ROC Curves")
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.legend()
    figure.tight_layout()
    figure.savefig(results_dir / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def run_experiment() -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Train both models, save results, and print evaluation details."""
    features, target = load_and_prepare_data()
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    models = build_model_pipelines()
    for model in models.values():
        model.fit(X_train, y_train)

    comparison, details = evaluate_models(models, X_test, y_test)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False, float_format="%.6f")
    save_visualizations(y_test, models, comparison, details)

    print("Model comparison:")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    for model_name, result in details.items():
        print(f"\n{model_name} classification report:")
        print(result["classification_report"])
    print(f"Saved results to: {RESULTS_DIR}")
    return comparison, details


if __name__ == "__main__":
    run_experiment()
