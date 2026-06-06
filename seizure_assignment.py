"""
Semester Major Assignment
Epileptic seizure prediction with preprocessing, regularization, imbalance handling,
and overfitting/underfitting analysis.

The code is intentionally written as one clear script because this is an academic
assignment. Comments explain what each step does so the workflow is easy to study.
"""

from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import learning_curve, train_test_split, validation_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


# ---------------------------------------------------------------------------
# Project paths and dataset location
# ---------------------------------------------------------------------------

# The dataset is a public copy of the UCI/Kaggle Epileptic Seizure Recognition CSV.
# Each row has 178 EEG values from a one-second recording and a target label y.
DATA_URL = "https://raw.githubusercontent.com/akshayg056/Epileptic-seizure-detection-/master/data.csv"

# These folders keep raw data and generated assignment outputs separated.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
DATA_PATH = DATA_DIR / "epileptic_seizure_data.csv"

# A fixed random seed makes the results repeatable.
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Custom preprocessing transformers
# ---------------------------------------------------------------------------

class MovingAverageDenoiser(BaseEstimator, TransformerMixin):
    """Simple noise-reduction transformer for EEG-like time-series rows."""

    def __init__(self, window_size=5):
        # The window controls how many neighboring signal points are averaged.
        self.window_size = window_size

    def fit(self, X, y=None):
        # There is nothing to learn from data for a fixed moving average filter.
        return self

    def transform(self, X):
        # Convert input to a NumPy array so the code works with pandas or arrays.
        X_array = np.asarray(X, dtype=float)

        # A window of 1 means no smoothing.
        if self.window_size <= 1:
            return X_array

        # The normalized kernel averages neighboring EEG readings.
        kernel = np.ones(self.window_size) / self.window_size

        # Apply the same smoothing operation to each EEG sample row.
        return np.apply_along_axis(
            lambda row: np.convolve(row, kernel, mode="same"),
            axis=1,
            arr=X_array,
        )


class StatisticalFeatureExtractor(BaseEstimator, TransformerMixin):
    """Convert each 178-point EEG signal into compact statistical features."""

    def __init__(self, segments=6):
        # Segment means roughly describe which parts of the signal are high or low.
        self.segments = segments

    def fit(self, X, y=None):
        # Statistical features are calculated directly, so no fitted parameters are needed.
        return self

    def transform(self, X):
        # Work with NumPy arrays for fast row-wise calculations.
        X_array = np.asarray(X, dtype=float)

        # Basic descriptive statistics summarize the shape of each EEG signal.
        mean = X_array.mean(axis=1)
        std = X_array.std(axis=1)
        minimum = X_array.min(axis=1)
        maximum = X_array.max(axis=1)
        median = np.median(X_array, axis=1)
        signal_range = maximum - minimum

        # Energy measures how strong the signal is overall.
        energy = np.mean(X_array ** 2, axis=1)

        # Line length measures how sharply the signal changes from point to point.
        line_length = np.sum(np.abs(np.diff(X_array, axis=1)), axis=1)

        # Zero crossings count how often the signal changes sign.
        zero_crossings = np.sum(np.diff(np.signbit(X_array), axis=1), axis=1)

        # Segment means keep some simple time-location information.
        segments = np.array_split(X_array, self.segments, axis=1)
        segment_means = [segment.mean(axis=1) for segment in segments]

        # Stack all engineered features into one feature matrix.
        return np.column_stack(
            [
                mean,
                std,
                minimum,
                maximum,
                median,
                signal_range,
                energy,
                line_length,
                zero_crossings,
                *segment_means,
            ]
        )


# ---------------------------------------------------------------------------
# Dataset loading and preparation
# ---------------------------------------------------------------------------

def download_dataset():
    """Download the EEG seizure dataset if it is not already present."""

    DATA_DIR.mkdir(exist_ok=True)

    # Keeping the download automatic makes the project easy to reproduce.
    if not DATA_PATH.exists():
        print("Downloading dataset...")
        urlretrieve(DATA_URL, DATA_PATH)


def load_dataset():
    """Load the dataset and convert the original five classes into a binary task."""

    download_dataset()

    # The CSV contains columns X1 to X178 plus target column y.
    df = pd.read_csv(DATA_PATH)

    # Some copies include an unnamed index column, which is not a real EEG feature.
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    # Feature columns are all EEG readings except the target column.
    feature_columns = [column for column in df.columns if column != "y"]
    X = df[feature_columns]

    # Original label 1 means seizure; labels 2-5 are non-seizure conditions.
    y = (df["y"] == 1).astype(int)

    return df, X, y


def save_dataset_summary(y):
    """Save basic class balance information required by the assignment."""

    RESULTS_DIR.mkdir(exist_ok=True)

    # Count positive and negative examples after converting to binary labels.
    class_counts = y.value_counts().sort_index()

    # Store summary values in a small table for the report.
    summary = pd.DataFrame(
        {
            "class_label": ["non_seizure_0", "seizure_1"],
            "count": [class_counts.get(0, 0), class_counts.get(1, 0)],
            "percentage": [
                class_counts.get(0, 0) / len(y) * 100,
                class_counts.get(1, 0) / len(y) * 100,
            ],
        }
    )
    summary.to_csv(RESULTS_DIR / "dataset_summary.csv", index=False)


def make_splits(X, y):
    """Create train, validation, and test sets with the same class ratio."""

    # First reserve the final test set, which is not used for model selection.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Then split the remaining data into training and validation sets.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        stratify=y_train_val,
        random_state=RANDOM_STATE,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


# ---------------------------------------------------------------------------
# Class imbalance handling
# ---------------------------------------------------------------------------

def rebalance_training_data(X, y, method):
    """Apply oversampling or undersampling only to the training data."""

    # Convert to arrays so sampling by integer index is straightforward.
    X_array = np.asarray(X)
    y_array = np.asarray(y)
    rng = np.random.default_rng(RANDOM_STATE)

    # Find index positions for both classes.
    negative_indices = np.where(y_array == 0)[0]
    positive_indices = np.where(y_array == 1)[0]

    # No sampling is used for the baseline condition.
    if method == "none":
        return X_array, y_array

    # Oversampling repeats minority seizure examples until both classes match.
    if method == "oversampling":
        sampled_positive = rng.choice(
            positive_indices,
            size=len(negative_indices),
            replace=True,
        )
        selected_indices = np.concatenate([negative_indices, sampled_positive])

    # Undersampling removes majority non-seizure examples until both classes match.
    elif method == "undersampling":
        sampled_negative = rng.choice(
            negative_indices,
            size=len(positive_indices),
            replace=False,
        )
        selected_indices = np.concatenate([sampled_negative, positive_indices])

    # Class weighting is handled inside LogisticRegression, so data is unchanged here.
    elif method == "class_weight":
        return X_array, y_array

    else:
        raise ValueError(f"Unknown imbalance method: {method}")

    # Shuffle the sampled data so classes are mixed before model fitting.
    rng.shuffle(selected_indices)
    return X_array[selected_indices], y_array[selected_indices]


# ---------------------------------------------------------------------------
# Model and pipeline definitions
# ---------------------------------------------------------------------------

def logistic_model(penalty="l2", C=1.0, class_weight=None, l1_ratio=None):
    """Create a logistic regression model with the correct solver for each penalty."""

    # This scikit-learn version uses l1_ratio to express the regularization mix.
    if penalty == "l1":
        regularization_mix = 1.0
    elif penalty == "l2":
        regularization_mix = 0.0
    elif penalty == "elasticnet":
        regularization_mix = l1_ratio
    elif penalty == "almost_none":
        regularization_mix = 0.0
    else:
        raise ValueError(f"Unsupported penalty: {penalty}")

    # L1 and L2 work well with liblinear for small and medium tabular datasets.
    if penalty in ["l1", "l2", "almost_none"]:
        return LogisticRegression(
            C=C,
            l1_ratio=regularization_mix,
            solver="liblinear",
            class_weight=class_weight,
            max_iter=3000,
            random_state=RANDOM_STATE,
        )

    # Elastic Net needs the saga solver because it mixes L1 and L2 penalties.
    if penalty == "elasticnet":
        return LogisticRegression(
            C=C,
            solver="saga",
            l1_ratio=regularization_mix,
            class_weight=class_weight,
            max_iter=2500,
            random_state=RANDOM_STATE,
        )


def build_pipeline(name, penalty="l2", C=1.0, class_weight=None, l1_ratio=None):
    """Build named preprocessing pipelines used in the assignment."""

    # Pipeline A follows: noise removal -> scaling -> feature selection -> model.
    if name == "pipeline_a_denoise_select":
        return Pipeline(
            steps=[
                ("denoise", MovingAverageDenoiser(window_size=5)),
                ("scale", StandardScaler()),
                ("select", SelectKBest(f_classif, k=40)),
                ("model", logistic_model(penalty, C, class_weight, l1_ratio)),
            ]
        )

    # Pipeline B follows: feature extraction -> scaling -> PCA -> model.
    if name == "pipeline_b_stats_pca":
        return Pipeline(
            steps=[
                ("features", StatisticalFeatureExtractor(segments=6)),
                ("scale", StandardScaler()),
                ("pca", PCA(n_components=8, random_state=RANDOM_STATE)),
                ("model", logistic_model(penalty, C, class_weight, l1_ratio)),
            ]
        )

    # The baseline uses raw EEG features with scaling and standard L2 logistic regression.
    if name == "baseline_scaled_logistic":
        return Pipeline(
            steps=[
                ("scale", StandardScaler()),
                ("model", logistic_model(penalty, C, class_weight, l1_ratio)),
            ]
        )

    # The underfitting setup uses too few selected features and very strong regularization.
    if name == "underfit_limited_features":
        return Pipeline(
            steps=[
                ("scale", StandardScaler()),
                ("select", SelectKBest(f_classif, k=5)),
                ("model", logistic_model("l2", C=0.001, class_weight=class_weight)),
            ]
        )

    # The overfitting setup creates many polynomial features with almost no regularization.
    if name == "overfit_polynomial":
        return Pipeline(
            steps=[
                ("scale", StandardScaler()),
                ("select", SelectKBest(f_classif, k=35)),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("model", logistic_model("almost_none", class_weight=class_weight)),
            ]
        )

    raise ValueError(f"Unknown pipeline: {name}")


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_model(model, X_train, y_train, X_eval, y_eval):
    """Fit a model and calculate metrics requested by the assignment."""

    # Use arrays consistently so sklearn does not warn about feature-name mismatch.
    X_eval_array = np.asarray(X_eval)

    # Train the full preprocessing pipeline and classifier.
    model.fit(X_train, y_train)

    # Class predictions are needed for accuracy, precision, recall, and F1-score.
    predictions = model.predict(X_eval_array)

    # Predicted probabilities are needed for precision-recall AUC.
    probabilities = model.predict_proba(X_eval_array)[:, 1]

    # Return the required metrics in dictionary form for easy table creation.
    return {
        "accuracy": accuracy_score(y_eval, predictions),
        "f1_score": f1_score(y_eval, predictions),
        "precision": precision_score(y_eval, predictions, zero_division=0),
        "recall": recall_score(y_eval, predictions, zero_division=0),
        "pr_auc": average_precision_score(y_eval, probabilities),
    }


def run_experiment(name, pipeline_name, imbalance_method, penalty, C, X_train, y_train, X_val, y_val, l1_ratio=None):
    """Train one experiment and return validation metrics."""

    # Class weighting is passed to the model instead of changing the data rows.
    class_weight = "balanced" if imbalance_method == "class_weight" else None

    # Create the requested preprocessing pipeline and logistic regression variant.
    model = build_pipeline(
        pipeline_name,
        penalty=penalty,
        C=C,
        class_weight=class_weight,
        l1_ratio=l1_ratio,
    )

    # Oversampling and undersampling are applied only to the training split.
    X_balanced, y_balanced = rebalance_training_data(X_train, y_train, imbalance_method)

    # Fit and score on validation data to compare approaches fairly.
    metrics = evaluate_model(model, X_balanced, y_balanced, X_val, y_val)

    # Include experiment settings beside the metrics for the results table.
    return {
        "experiment": name,
        "pipeline": pipeline_name,
        "imbalance_method": imbalance_method,
        "penalty": penalty,
        "C": C,
        "l1_ratio": l1_ratio if l1_ratio is not None else "",
        **metrics,
    }


def coefficient_sparsity(model):
    """Calculate the percentage of logistic regression coefficients that are zero."""

    # The final estimator is always named "model" inside these pipelines.
    coefficients = model.named_steps["model"].coef_.ravel()

    # L1 regularization can drive weak feature coefficients exactly to zero.
    zero_count = np.sum(np.isclose(coefficients, 0.0))
    return zero_count / len(coefficients) * 100


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_confusion_matrix(model, X_test, y_test):
    """Save a confusion matrix for the best final model."""

    predictions = model.predict(np.asarray(X_test))
    matrix = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-seizure", "Seizure"],
        yticklabels=["Non-seizure", "Seizure"],
    )
    plt.title("Confusion Matrix - Best Model")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix_best_model.png", dpi=160)
    plt.close()


def plot_pr_curve(model, X_test, y_test):
    """Save a precision-recall curve because the dataset is imbalanced."""

    plt.figure(figsize=(6, 4))
    PrecisionRecallDisplay.from_estimator(model, np.asarray(X_test), y_test)
    plt.title("Precision-Recall Curve - Best Model")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "pr_curve_best_model.png", dpi=160)
    plt.close()


def plot_learning_curve(model, X, y, filename, title):
    """Save training and validation learning curves."""

    train_sizes, train_scores, validation_scores = learning_curve(
        model,
        X,
        y,
        cv=3,
        scoring="f1",
        train_sizes=np.linspace(0.3, 1.0, 4),
        n_jobs=1,
    )

    # Average scores across folds to make the curve easier to read.
    train_mean = train_scores.mean(axis=1)
    validation_mean = validation_scores.mean(axis=1)

    plt.figure(figsize=(6, 4))
    plt.plot(train_sizes, train_mean, marker="o", label="Training F1")
    plt.plot(train_sizes, validation_mean, marker="o", label="Validation F1")
    plt.title(title)
    plt.xlabel("Training examples")
    plt.ylabel("F1-score")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=160)
    plt.close()


def plot_regularization_validation_curve(X, y):
    """Save a validation curve showing the effect of regularization strength."""

    # C is inverse regularization strength: small C means stronger regularization.
    C_values = np.logspace(-3, 1, 5)
    model = build_pipeline("pipeline_a_denoise_select", penalty="l2", C=1.0, class_weight="balanced")

    train_scores, validation_scores = validation_curve(
        model,
        X,
        y,
        param_name="model__C",
        param_range=C_values,
        cv=3,
        scoring="f1",
        n_jobs=1,
    )

    plt.figure(figsize=(6, 4))
    plt.semilogx(C_values, train_scores.mean(axis=1), marker="o", label="Training F1")
    plt.semilogx(C_values, validation_scores.mean(axis=1), marker="o", label="Validation F1")
    plt.title("Regularization Strength Validation Curve")
    plt.xlabel("C value (higher means weaker regularization)")
    plt.ylabel("F1-score")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "regularization_validation_curve.png", dpi=160)
    plt.close()


def make_curve_sample(X, y, max_rows=2500):
    """Create a smaller stratified sample for faster cross-validated plots."""

    # Learning and validation curves are explanatory, so a representative sample is enough.
    if len(y) <= max_rows:
        return X, y

    # The discarded split is not used; this only selects a balanced subset for plotting.
    X_sample, _, y_sample, _ = train_test_split(
        X,
        y,
        train_size=max_rows,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    return X_sample, y_sample


def plot_regularization_coefficients(sparsity_table):
    """Save a bar chart comparing coefficient sparsity for L1, L2, and Elastic Net."""

    plt.figure(figsize=(6, 4))
    sns.barplot(data=sparsity_table, x="penalty", y="zero_coefficient_percentage")
    plt.title("Feature Sparsity by Regularization")
    plt.xlabel("Regularization type")
    plt.ylabel("Zero coefficients (%)")
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "regularization_coefficients.png", dpi=160)
    plt.close()


# ---------------------------------------------------------------------------
# Main assignment workflow
# ---------------------------------------------------------------------------

def main():
    """Run the complete assignment workflow."""

    RESULTS_DIR.mkdir(exist_ok=True)

    # Load EEG features and binary seizure labels.
    _, X, y = load_dataset()
    save_dataset_summary(y)

    # Split data once so every experiment is compared on the same validation/test sets.
    X_train, X_val, X_test, y_train, y_val, y_test = make_splits(X, y)

    # These experiments cover baseline, two preprocessing pipelines, regularization,
    # and three imbalance handling strategies.
    experiments = [
        ("baseline_logistic", "baseline_scaled_logistic", "none", "l2", 1.0, None),
        ("pipeline_a_l2", "pipeline_a_denoise_select", "none", "l2", 1.0, None),
        ("pipeline_b_l2", "pipeline_b_stats_pca", "none", "l2", 1.0, None),
        ("pipeline_a_l1", "pipeline_a_denoise_select", "none", "l1", 0.5, None),
        ("pipeline_a_l2_regularized", "pipeline_a_denoise_select", "none", "l2", 0.5, None),
        ("pipeline_a_elastic_net", "pipeline_a_denoise_select", "none", "elasticnet", 0.5, 0.5),
        ("pipeline_a_oversampling", "pipeline_a_denoise_select", "oversampling", "l2", 0.5, None),
        ("pipeline_a_undersampling", "pipeline_a_denoise_select", "undersampling", "l2", 0.5, None),
        ("pipeline_a_class_weight", "pipeline_a_denoise_select", "class_weight", "l2", 0.5, None),
        ("underfitting_demo", "underfit_limited_features", "class_weight", "l2", 0.001, None),
        ("overfitting_demo", "overfit_polynomial", "class_weight", "almost_none", 1_000_000, None),
    ]

    # Run every experiment and collect validation results.
    rows = []
    for name, pipeline_name, imbalance_method, penalty, C, l1_ratio in experiments:
        print(f"Running {name}...")
        row = run_experiment(
            name,
            pipeline_name,
            imbalance_method,
            penalty,
            C,
            X_train,
            y_train,
            X_val,
            y_val,
            l1_ratio,
        )
        rows.append(row)

    # Save the main comparison table required by the assignment.
    results = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    results.to_csv(RESULTS_DIR / "model_results.csv", index=False)

    # Pick the strongest validation model by PR-AUC because PR-AUC is useful for imbalance.
    best_row = results.iloc[0]
    best_class_weight = "balanced" if best_row["imbalance_method"] == "class_weight" else None
    best_model = build_pipeline(
        best_row["pipeline"],
        penalty=best_row["penalty"],
        C=float(best_row["C"]),
        class_weight=best_class_weight,
        l1_ratio=float(best_row["l1_ratio"]) if best_row["l1_ratio"] != "" else None,
    )

    # Rebalance the training data the same way as the chosen validation experiment.
    X_best_train, y_best_train = rebalance_training_data(
        X_train,
        y_train,
        best_row["imbalance_method"],
    )

    # Fit the best model and evaluate once on the untouched test set.
    test_metrics = evaluate_model(best_model, X_best_train, y_best_train, X_test, y_test)
    test_table = pd.DataFrame([{**best_row.to_dict(), **{f"test_{k}": v for k, v in test_metrics.items()}}])
    test_table.to_csv(RESULTS_DIR / "best_model_test_results.csv", index=False)

    # Plot the best model's confusion matrix and precision-recall curve.
    plot_confusion_matrix(best_model, X_test, y_test)
    plot_pr_curve(best_model, X_test, y_test)

    # Create learning curves for underfitting and overfitting demonstrations.
    X_curve, y_curve = make_curve_sample(X_train, y_train, max_rows=2500)
    plot_learning_curve(
        build_pipeline("underfit_limited_features", class_weight="balanced"),
        X_curve,
        y_curve,
        "learning_curve_underfit.png",
        "Underfitting: Strong Regularization and Limited Features",
    )
    plot_learning_curve(
        build_pipeline("overfit_polynomial", class_weight="balanced"),
        X_curve,
        y_curve,
        "learning_curve_overfit.png",
        "Overfitting: High-Dimensional Features and Weak Regularization",
    )

    # Create the validation curve used to explain regularization strength.
    plot_regularization_validation_curve(X_curve, y_curve)

    # Fit L1, L2, and Elastic Net models to compare sparsity.
    sparsity_rows = []
    for penalty, C, l1_ratio in [("l1", 0.5, None), ("l2", 0.5, None), ("elasticnet", 0.5, 0.5)]:
        model = build_pipeline(
            "pipeline_a_denoise_select",
            penalty=penalty,
            C=C,
            class_weight="balanced",
            l1_ratio=l1_ratio,
        )
        model.fit(X_train, y_train)
        sparsity_rows.append(
            {
                "penalty": penalty,
                "zero_coefficient_percentage": coefficient_sparsity(model),
            }
        )

    # Save and plot sparsity results.
    sparsity_table = pd.DataFrame(sparsity_rows)
    sparsity_table.to_csv(RESULTS_DIR / "regularization_sparsity.csv", index=False)
    plot_regularization_coefficients(sparsity_table)

    # Print a concise summary so running the script gives immediate feedback.
    print("\nBest validation experiment:")
    print(best_row[["experiment", "pipeline", "imbalance_method", "penalty", "pr_auc", "f1_score"]])
    print("\nBest model test metrics:")
    for metric_name, metric_value in test_metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")
    print(f"\nResults saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
