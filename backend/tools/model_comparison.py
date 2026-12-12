"""Train the three project classifiers and evaluate phishing predictions."""

import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from backend.tools.dataset import LEGITIMATE_LABEL, PHISHING_LABEL

# the models we re gonna use
MODELS = {
    "gaussian_nb": GaussianNB,
    "decision_tree": DecisionTreeClassifier,
    "linear_svm": LinearSVC,
}

# each classifier has a default set of hyperparameters that we can override with a JSON file
DEFAULT_PARAMETERS = {
    "gaussian_nb": {"var_smoothing": 1e-9},
    "decision_tree": {"max_depth": None, "random_state": 42},
    "linear_svm": {"C": 1.0, "dual": False, "max_iter": 10_000, "random_state": 42},
}


def fit_and_predict(
    model_name: str,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    holdout_features: np.ndarray,
    parameters: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Fit one classifier using training labels and predict the shared holdout."""
    # add or override the parameters
    settings = DEFAULT_PARAMETERS[model_name] | (parameters or {})
    model = MODELS[model_name](**settings)  # create an instance of the model
    start = perf_counter()  # start a counter to measure the learning time of the model
    model.fit(train_features, train_labels)
    fit_seconds = perf_counter() - start

    start = (
        perf_counter()
    )  # start a counter to measure the prediction time of the model
    predictions = model.predict(holdout_features)
    predict_seconds = perf_counter() - start
    # return the predictions and a report of the model's parameters and timing
    return predictions, {
        "parameters": model.get_params(),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "runtime_seconds": fit_seconds + predict_seconds,
    }


# a function that wraps the fit_and_predict function and measures the peak memory usage of the process
def benchmark_model(
    model_name: str, features_path: Path, parameters: dict | None = None
) -> tuple[np.ndarray, dict]:
    """Run one fit in a fresh worker and measure peak process RSS."""
    # load the features and labels from the .npz file that was created by the preprocessing tools
    with np.load(features_path, allow_pickle=False) as data:
        train_features = data["train_features"]
        train_labels = data["train_labels"]
        holdout_features = data["holdout_features"]
    predictions, report = fit_and_predict(
        model_name, train_features, train_labels, holdout_features, parameters
    )
    report["peak_rss_mib"] = peak_worker_rss_mib()
    return predictions, report


def peak_worker_rss_mib() -> float:
    """Read the peak resident memory for the current worker image."""
    if sys.platform.startswith("linux"):
        # ru_maxrss can retain the parent process's RSS from before exec.
        try:
            with Path("/proc/self/status").open(encoding="utf-8") as status:
                for line in status:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) / 1024
        except OSError:
            pass
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


def evaluate_predictions(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Score the holdout using the dataset's phishing label as positive."""
    # this function takes two arrays of predicted and actual labels and compares the model's predictions against the real labels
    # and returns a dictionary with the accuracy, precision, recall, f1 score, and confusion matrix
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual,
        predicted,
        average="binary",
        pos_label=PHISHING_LABEL,
        zero_division=0,
    )
    matrix = confusion_matrix(
        actual, predicted, labels=[LEGITIMATE_LABEL, PHISHING_LABEL]
    )
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": matrix.tolist(),
    }
