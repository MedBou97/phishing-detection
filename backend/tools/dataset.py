"""Inspect PhiUSIIL and assign source rows to a shared train/holdout split."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

PHISHING_LABEL = 0
LEGITIMATE_LABEL = 1
TEXT_FIELDS = ("FILENAME", "URL", "Domain", "TLD", "Title")
# Use fields that describe the individual URL or page. Keep corpus-derived
# scores outside the allowlist until their provenance establishes safety.
TRAINING_FEATURES = (
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
    "LineOfCode",
    "LargestLineLength",
    "HasTitle",
    "HasFavicon",
    "Robots",
    "IsResponsive",
    "NoOfURLRedirect",
    "NoOfSelfRedirect",
    "HasDescription",
    "NoOfPopup",
    "NoOfiFrame",
    "HasExternalFormSubmit",
    "HasSocialNet",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasPasswordField",
    "Bank",
    "Pay",
    "Crypto",
    "HasCopyrightInfo",
    "NoOfImage",
    "NoOfCSS",
    "NoOfJS",
    "NoOfSelfRef",
    "NoOfEmptyRef",
    "NoOfExternalRef",
)

# These are features we dont want to use for training cause of data leakage.
# They are derived from the corpus and not the individual URL or page.
EXCLUDED_SCORES = (
    "URLSimilarityIndex",
    "CharContinuationRate",
    "TLDLegitimateProb",
    "URLCharProb",
    "DomainTitleMatchScore",
    "URLTitleMatchScore",
)
NUMERIC_FIELDS = (*TRAINING_FEATURES, *EXCLUDED_SCORES, "label")
EXPECTED_FIELDS = set(TEXT_FIELDS + NUMERIC_FIELDS)
HOLDOUT_FOLDS = 5


def normalized_hostname(url: str) -> str | None:
    """takes a URL input and uses Urlsplit to parse the URL and return the normalized hostname.
    Returns None if the URL is invalid.
    """
    try:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            return None
        if any(character.isspace() for character in parts.netloc):
            return None
        # Accessing port also validates its syntax and range.
        _ = parts.port
        host = parts.hostname.rstrip(".").encode("idna").decode("ascii").lower()
        return host.removeprefix("www.") or None
    except (ValueError, UnicodeError):
        return None


def class_counts(labels: pd.Series) -> dict[str, int]:
    """Return counts of each class label in a series."""
    return {
        "phishing": int(labels.eq(PHISHING_LABEL).sum()),
        "legitimate": int(labels.eq(LEGITIMATE_LABEL).sum()),
    }


def read_source(path: Path) -> tuple[pd.DataFrame, str]:
    """
    Read the CSV file, load the data into a pandas DataFrame with all columns as strings
    and compute the hash to ensure the integrity of the dataset. Validate the schema of the
    DataFrame to ensure that it contains all expected fields and no unexpected fields.
    """
    source = path.read_bytes()  # Read the CSV file as bytes to compute its SHA256 hash.
    source_digest = sha256(
        source
    ).hexdigest()  # compute the hash to ensure the integrity of the dataset
    # Read the CSV file into a pandas DataFrame, treating all columns as strings and preventing default NA values from being interpreted as NaN.
    frame = pd.read_csv(
        BytesIO(source), dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )
    missing = EXPECTED_FIELDS.difference(frame.columns)
    unexpected = set(frame.columns).difference(EXPECTED_FIELDS)
    if missing or unexpected:
        raise ValueError(
            f"PhiUSIIL schema mismatch. Missing: {sorted(missing)}. Unexpected: {sorted(unexpected)}."
        )

    return frame, source_digest


@dataclass
class SourceConversion:
    frame: pd.DataFrame
    invalid_training_rows: pd.Series
    missing_training_values: dict[str, int]
    malformed_numeric_values: int


def convert_source(raw: pd.DataFrame) -> SourceConversion:
    """Normalize source types and identify malformed numeric values for filtering."""
    frame = raw.copy(deep=False)
    invalid_training_rows = pd.Series(False, index=raw.index)
    missing_training_values = {}
    malformed_numeric_values = 0
    for name in TEXT_FIELDS:
        value = raw[name].str.strip()
        frame[name] = value.mask(value.eq(""))

    for name in NUMERIC_FIELDS:
        value = raw[name].str.strip()
        missing = value.isna() | value.eq("")
        numeric = pd.to_numeric(value.mask(missing), errors="coerce")
        malformed = ~missing & (
            numeric.isna() | numeric.isin((float("inf"), float("-inf")))
        )
        frame[name] = numeric.mask(malformed)
        malformed_numeric_values += int(malformed.sum())
        if name in TRAINING_FEATURES:
            invalid_training_rows |= malformed
            missing_training_values[name] = int(missing.sum())

    return SourceConversion(
        frame, invalid_training_rows, missing_training_values, malformed_numeric_values
    )


def column_type_counts(frame: pd.DataFrame) -> dict[str, int]:
    """Count pandas integer, floating-point and text columns."""
    return {
        "int": len(frame.select_dtypes(include="integer").columns),
        "float": len(frame.select_dtypes(include="floating").columns),
        "text": len(frame.select_dtypes(include=["string", "object"]).columns),
    }


def inspect_and_split(path: Path, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """
    Call split_source function that is responsible for inspecting the source CSV and assign each row
    to a train or holdout partition in a DataFrame called assignments.
    Return the assignments and a summary of the inspection and split,
    """
    frame, source_digest = read_source(path)
    return split_source(convert_source(frame), source_digest, path.name, seed)


def split_source(
    source: SourceConversion,
    source_digest: str,
    source_name: str,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Filter and split a dataset snapshot already loaded by transformation."""
    frame = source.frame
    urls = frame["URL"]
    hosts = urls.map(normalized_hostname, na_action="ignore")
    labels = frame["label"]
    valid_labels = labels.isin((PHISHING_LABEL, LEGITIMATE_LABEL))
    invalid_features = source.invalid_training_rows
    valid = valid_labels & hosts.notna() & ~invalid_features

    # create a DataFrame (table) with three columns: url, hostname, and label
    clean = pd.DataFrame(
        {
            "url": urls[valid],
            "hostname": hosts[valid],
            "label": labels[valid].astype(int),
        }
    )
    conflicts = (
        clean.groupby("url", sort=False)["label"].transform("nunique").gt(1)
    )  # mark rows as conflicts if they have the same URL but different labels
    clean = clean.loc[
        ~conflicts
    ]  # remove the conflicting rows from the clean DataFrame
    duplicates = clean[
        "url"
    ].duplicated()  # mark rows as duplicates if they have the same URL and same label as a previous row
    clean = clean.loc[~duplicates]  # remove the duplicate rows from the clean DataFrame

    # group by label (class) and count the number of unique hostnames in each class, if any class has less than HOLDOUT_FOLDS unique hostnames, raise an error
    groups_per_class = clean.groupby("label")["hostname"].nunique()
    if any(
        groups_per_class.get(label, 0) < HOLDOUT_FOLDS
        for label in (PHISHING_LABEL, LEGITIMATE_LABEL)
    ):
        raise ValueError(
            "Each class needs at least five distinct hostname groups for the holdout split."
        )

    # Use StratifiedGroupKFold to split the clean DataFrame into train and holdout sets, ensuring that each set has a similar distribution of classes and that no hostname appears in both sets to preven model overfitting. The first fold is used for the holdout set.
    splitter = StratifiedGroupKFold(
        n_splits=HOLDOUT_FOLDS, shuffle=True, random_state=seed
    )
    train_positions, holdout_positions = next(
        splitter.split(clean, clean["label"], clean["hostname"])
    )
    train = clean.iloc[train_positions]
    holdout = clean.iloc[holdout_positions]
    if train["label"].nunique() != 2 or holdout["label"].nunique() != 2:
        raise ValueError(
            "The grouped split must contain both classes in each partition."
        )

    # create a series [source_row(original_index), partition(train/holdout)] to identify which rows belong to the train and holdout sets, with the index being the source row number from the original DataFrame
    assignments = pd.Series("train", index=clean.index, name="partition")
    assignments.loc[holdout.index] = "holdout"
    assignments.index.name = "source_row"
    summary = {
        "source_file": source_name,
        "source_sha256": source_digest,
        "source_rows": len(frame),
        "source_feature_columns": len(frame.columns)
        - 2,  # Label and FILENAME are outside the UCI count.
        "source_class_counts": class_counts(labels),
        "excluded_rows": {
            "invalid": int((~valid).sum()),
            "conflicting_url_labels": int(conflicts.sum()),
            "duplicate_url": int(duplicates.sum()),
        },
        "invalid_row_checks": {
            "label": int((~valid_labels).sum()),
            "url": int(hosts.isna().sum()),
            "malformed_training_feature": int(invalid_features.sum()),
        },
        "missing_training_values_in_source": source.missing_training_values,
        "training_features": list(TRAINING_FEATURES),
        "excluded_scores": list(EXCLUDED_SCORES),
        "excluded_text_fields": list(TEXT_FIELDS),
        "positive_label": PHISHING_LABEL,
        "split": {
            "method": "StratifiedGroupKFold, first fold, normalized URL hostname",
            "seed": seed,
            "folds": HOLDOUT_FOLDS,
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
            "train_rows": len(train),
            "holdout_rows": len(holdout),
            "holdout_fraction": len(holdout) / len(clean),
            "train_class_counts": class_counts(train["label"]),
            "holdout_class_counts": class_counts(holdout["label"]),
            "train_hostnames": int(train["hostname"].nunique()),
            "holdout_hostnames": int(holdout["hostname"].nunique()),
        },
    }
    return assignments.reset_index(), summary
