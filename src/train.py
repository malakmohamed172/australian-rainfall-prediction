"""Train and compare rainfall classifiers on Australian weather data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_DATA_URL = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "_0eYOqji3unP1tDNKWZMjg/weatherAUS-2.csv"
)
MELBOURNE_LOCATIONS = ("Melbourne", "MelbourneAirport", "Watsonia")
RANDOM_STATE = 42


def date_to_season(date: pd.Timestamp) -> str:
    """Map an Australian calendar month to its meteorological season."""
    if date.month in (12, 1, 2):
        return "Summer"
    if date.month in (3, 4, 5):
        return "Autumn"
    if date.month in (6, 7, 8):
        return "Winter"
    return "Spring"


def load_and_prepare_data(data_source: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load weather data and return Melbourne-area predictors and target."""
    dataframe = pd.read_csv(data_source).dropna()
    dataframe = dataframe.rename(
        columns={"RainToday": "RainYesterday", "RainTomorrow": "RainToday"}
    )
    dataframe = dataframe[
        dataframe["Location"].isin(MELBOURNE_LOCATIONS)
    ].copy()
    dataframe["Date"] = pd.to_datetime(dataframe["Date"])
    dataframe["Season"] = dataframe["Date"].apply(date_to_season)
    dataframe = dataframe.drop(columns="Date")

    features = dataframe.drop(columns="RainToday")
    target = dataframe["RainToday"]
    return features, target


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Create numeric scaling and categorical one-hot preprocessing."""
    numeric_features = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = features.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(steps=[("scaler", StandardScaler())]),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[("onehot", OneHotEncoder(handle_unknown="ignore"))]
                ),
                categorical_features,
            ),
        ]
    )


def build_search(
    classifier: object,
    parameter_grid: dict[str, list[object]],
    features: pd.DataFrame,
) -> GridSearchCV:
    """Build a deterministic stratified grid search."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(features)),
            ("classifier", classifier),
        ]
    )
    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    return GridSearchCV(
        pipeline,
        parameter_grid,
        cv=cross_validation,
        scoring="accuracy",
        n_jobs=-1,
    )


def save_confusion_matrix(
    actual: pd.Series,
    predicted: pd.Series,
    model_name: str,
    output_path: Path,
) -> None:
    """Save a labeled confusion-matrix image."""
    matrix = confusion_matrix(actual, predicted, labels=["No", "Yes"])
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        cmap="Blues",
        fmt="d",
        xticklabels=["No", "Yes"],
        yticklabels=["No", "Yes"],
    )
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_feature_importance(
    fitted_search: GridSearchCV,
    output_path: Path,
) -> str:
    """Save the top Random Forest feature importances and return the leader."""
    preprocessor = fitted_search.best_estimator_.named_steps["preprocessor"]
    classifier = fitted_search.best_estimator_.named_steps["classifier"]

    numeric_names = list(preprocessor.transformers_[0][2])
    categorical_names = list(
        preprocessor.named_transformers_["cat"]
        .named_steps["onehot"]
        .get_feature_names_out(preprocessor.transformers_[1][2])
    )
    importance_frame = pd.DataFrame(
        {
            "feature": numeric_names + categorical_names,
            "importance": classifier.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    top_features = importance_frame.head(20).sort_values("importance")
    plt.figure(figsize=(10, 7))
    plt.barh(
        top_features["feature"],
        top_features["importance"],
        color="skyblue",
    )
    plt.title("Top 20 Random Forest Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    importance_frame.to_csv(output_path.with_suffix(".csv"), index=False)
    return str(importance_frame.iloc[0]["feature"])


def evaluate(
    fitted_search: GridSearchCV,
    test_features: pd.DataFrame,
    test_target: pd.Series,
    model_name: str,
    output_directory: Path,
) -> dict[str, object]:
    """Evaluate a fitted search and save its report and confusion matrix."""
    predictions = fitted_search.predict(test_features)
    report = classification_report(
        test_target,
        predictions,
        output_dict=True,
        zero_division=0,
    )
    report_path = output_directory / f"{model_name}_classification_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_confusion_matrix(
        test_target,
        predictions,
        model_name.replace("_", " ").title(),
        output_directory / f"{model_name}_confusion_matrix.png",
    )

    return {
        "accuracy": accuracy_score(test_target, predictions),
        "yes_recall": recall_score(
            test_target,
            predictions,
            pos_label="Yes",
            zero_division=0,
        ),
        "best_cross_validation_score": fitted_search.best_score_,
        "best_parameters": fitted_search.best_params_,
    }


def run_training(data_source: str, output_directory: Path) -> dict[str, object]:
    """Run preprocessing, model selection, evaluation, and artifact export."""
    output_directory.mkdir(parents=True, exist_ok=True)
    features, target = load_and_prepare_data(data_source)
    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=RANDOM_STATE,
    )

    random_forest_search = build_search(
        RandomForestClassifier(random_state=RANDOM_STATE),
        {
            "classifier__n_estimators": [50, 100],
            "classifier__max_depth": [None, 10, 20],
            "classifier__min_samples_split": [2, 5],
        },
        train_features,
    )
    random_forest_search.fit(train_features, train_target)
    random_forest_metrics = evaluate(
        random_forest_search,
        test_features,
        test_target,
        "random_forest",
        output_directory,
    )
    random_forest_metrics["most_important_feature"] = save_feature_importance(
        random_forest_search,
        output_directory / "random_forest_feature_importance.png",
    )

    logistic_regression_search = build_search(
        LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        {
            "classifier__solver": ["liblinear"],
            "classifier__penalty": ["l1", "l2"],
            "classifier__class_weight": [None, "balanced"],
        },
        train_features,
    )
    logistic_regression_search.fit(train_features, train_target)
    logistic_regression_metrics = evaluate(
        logistic_regression_search,
        test_features,
        test_target,
        "logistic_regression",
        output_directory,
    )

    results = {
        "dataset": {
            "observations": len(target),
            "class_counts": {
                str(label): int(count)
                for label, count in target.value_counts().items()
            },
            "locations": list(MELBOURNE_LOCATIONS),
        },
        "random_forest": random_forest_metrics,
        "logistic_regression": logistic_regression_metrics,
    }
    (output_directory / "metrics.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )
    return results


def parse_arguments() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="Train rainfall classifiers on Melbourne-area weather data."
    )
    parser.add_argument(
        "--data",
        default=DEFAULT_DATA_URL,
        help="CSV file path or URL. Defaults to the IBM-hosted dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory for metrics, reports, and plots.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the command-line training workflow."""
    arguments = parse_arguments()
    results = run_training(arguments.data, arguments.output_dir)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
