import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.model_selection import (
    cross_validate, StratifiedKFold, KFold
)
from sklearn.base import clone
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import (
    precision_score, recall_score, f1_score, mean_absolute_error
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestRegressor, ExtraTreesRegressor,
    GradientBoostingRegressor
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import (
    LogisticRegression, LinearRegression, Ridge, Lasso
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, mean_squared_error, r2_score, confusion_matrix
)

import ast
import re
import operator
import os
import json
import requests

try:
    from huggingface_hub import InferenceClient
except ImportError:
    InferenceClient = None

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import warnings

warnings.filterwarnings("ignore")


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Automated Data Science System",
    page_icon="",
    layout="wide"
)


# ============================================================
# SESSION STATE
# ============================================================

if "df" not in st.session_state:
    st.session_state.df = None

if "original_df" not in st.session_state:
    st.session_state.original_df = None

if "file_name" not in st.session_state:
    st.session_state.file_name = None

if "clean_issues" not in st.session_state:
    st.session_state.clean_issues = None

if "clean_summary" not in st.session_state:
    st.session_state.clean_summary = None

if "calc_col_result" not in st.session_state:
    st.session_state.calc_col_result = None
    st.session_state.ai_eda_summary = None

if "ai_eda_summary" not in st.session_state:
    st.session_state.ai_eda_summary = None

if "ai_provider" not in st.session_state:
    st.session_state.ai_provider = "Groq"

if "ai_api_keys" not in st.session_state:
    st.session_state.ai_api_keys = {
        "Groq": os.getenv("GROQ_API_KEY", ""),
    }

if "ai_model" not in st.session_state:
    st.session_state.ai_model = "openai/gpt-oss-120b"

# Target & problem-type detection (read later by any ML module).
# target_selection_mode / target_manual_column are widget-backed
# (set via their `key=` in the UI), so they persist across
# reruns on their own. The rest are recalculated every run from
# whichever column is currently active.
if "target_selection_mode" not in st.session_state:
    st.session_state.target_selection_mode = "Automatic"

if "target_manual_column" not in st.session_state:
    st.session_state.target_manual_column = None

if "target_auto_column" not in st.session_state:
    st.session_state.target_auto_column = None

if "target_active_column" not in st.session_state:
    st.session_state.target_active_column = None

if "target_problem_type" not in st.session_state:
    st.session_state.target_problem_type = None

if "target_analysis" not in st.session_state:
    st.session_state.target_analysis = None

if "target_info" not in st.session_state:
    st.session_state.target_info = None

# Train/Test pipeline results (Target & Modeling tab only).
if "trained_models" not in st.session_state:
    st.session_state.trained_models = {}

if "predictions_store" not in st.session_state:
    st.session_state.predictions_store = {}

if "y_test" not in st.session_state:
    st.session_state.y_test = None

if "model_problem_type" not in st.session_state:
    st.session_state.model_problem_type = None

# Hyperparameter tuning results (best params per tuned model).
if "best_params_store" not in st.session_state:
    st.session_state.best_params_store = {}

# Preprocessed held-out test features, kept so trained models can be
# tuned and re-scored after the Train-Test pipeline has run.
if "X_test_dense" not in st.session_state:
    st.session_state.X_test_dense = None

# Post-training tuning outcomes per model (before vs tuned scores).
if "tuning_outcomes" not in st.session_state:
    st.session_state.tuning_outcomes = {}

# Cross-validation / leaderboard data. The training split and the
# fitted preprocessor are kept so CV can be re-run after training
# without touching the held-out test set.
if "cv_X_train" not in st.session_state:
    st.session_state.cv_X_train = None

if "cv_y_train" not in st.session_state:
    st.session_state.cv_y_train = None

if "cv_preprocessor" not in st.session_state:
    st.session_state.cv_preprocessor = None

if "cv_results" not in st.session_state:
    st.session_state.cv_results = {}

if "cv_config" not in st.session_state:
    st.session_state.cv_config = None


# ============================================================
# HELPER FUNCTIONS
# ============================================================

_TREE_ENSEMBLE_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 5, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}

_DECISION_TREE_GRID = {
    "max_depth": [None, 3, 5, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}

_GRADIENT_BOOSTING_GRID = {
    "n_estimators": [50, 100, 200],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "max_depth": [2, 3, 5],
    "subsample": [0.8, 1.0],
}

_KNN_GRID = {
    "n_neighbors": [3, 5, 7, 9, 11, 15],
    "weights": ["uniform", "distance"],
    "p": [1, 2],
}

PARAM_GRIDS = {
    # ---- Classification ----
    "Random Forest Classifier": _TREE_ENSEMBLE_GRID,
    "Extra Trees Classifier": _TREE_ENSEMBLE_GRID,
    "Decision Tree Classifier": {
        **_DECISION_TREE_GRID,
        "criterion": ["gini", "entropy"],
    },
    "Gradient Boosting Classifier": _GRADIENT_BOOSTING_GRID,
    "Logistic Regression": {
        "C": [0.01, 0.1, 1, 10, 100],
        "class_weight": [None, "balanced"],
    },
    "Support Vector Machine (SVM)": {
        "C": [0.1, 1, 10, 100],
        "kernel": ["rbf", "linear"],
        "gamma": ["scale", "auto"],
    },
    "K-Nearest Neighbors (KNN)": _KNN_GRID,
    "Gaussian Naive Bayes": {
        "var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5],
    },
    # ---- Regression ----
    "Random Forest Regressor": _TREE_ENSEMBLE_GRID,
    "Extra Trees Regressor": _TREE_ENSEMBLE_GRID,
    "Decision Tree Regressor": _DECISION_TREE_GRID,
    "Gradient Boosting Regressor": _GRADIENT_BOOSTING_GRID,
    "Linear Regression": {
        "fit_intercept": [True, False],
    },
    "Support Vector Regressor (SVR)": {
        "C": [0.1, 1, 10, 100],
        "kernel": ["rbf", "linear"],
        "gamma": ["scale", "auto"],
        "epsilon": [0.01, 0.1, 0.5],
    },
    "Ridge Regression": {
        "alpha": [0.01, 0.1, 1, 10, 100],
        "fit_intercept": [True, False],
    },
    "Lasso Regression": {
        "alpha": [0.0001, 0.001, 0.01, 0.1, 1, 10],
        "fit_intercept": [True, False],
    },
    "K-Nearest Neighbors (KNN) Regressor": _KNN_GRID,
}


CLASSIFICATION_METRICS = {
    "Accuracy": "accuracy",
    "Precision": "precision_weighted",
    "Recall": "recall_weighted",
    "F1 Score": "f1_weighted",
}

REGRESSION_METRICS = {
    "R2 Score": "r2",
    "RMSE": "neg_root_mean_squared_error",
    "MAE": "neg_mean_absolute_error",
}

# Metrics where a smaller value is better (used for ranking).
LOWER_IS_BETTER_METRICS = {"RMSE", "MAE"}


def get_metric_map(problem_type):

    """
    Returns {display name: sklearn scoring string} for the given
    problem type. The same names are used by the leaderboard and
    the cross-validation tables so the two always line up.
    """

    if problem_type == "Classification":
        return CLASSIFICATION_METRICS

    return REGRESSION_METRICS


def compute_test_metrics(problem_type, y_true, y_pred):

    """
    Test-set metrics for one model, keyed by display name.
    """

    if problem_type == "Classification":

        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(
                y_true, y_pred, average="weighted",
                zero_division=0
            ),
            "Recall": recall_score(
                y_true, y_pred, average="weighted",
                zero_division=0
            ),
            "F1 Score": f1_score(
                y_true, y_pred, average="weighted",
                zero_division=0
            ),
        }

    return {
        "R2 Score": r2_score(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": mean_absolute_error(y_true, y_pred),
    }


def _to_dense(data):

    """
    Densifies sparse output (e.g. from TF-IDF) so every model can
    be cross-validated, mirroring what the training step does.
    """

    return data.toarray() if hasattr(data, "toarray") else np.asarray(data)


def run_model_cross_validation(
    model, preprocessor, X, y, problem_type, n_folds
):

    """
    K-fold cross-validation for one trained model.

    The preprocessor and the model are cloned and wrapped in a
    single Pipeline, so imputing / scaling / encoding is re-fit
    inside every fold (no information leaks from the validation
    fold). Cloning keeps the model's hyperparameters, so a tuned
    model is cross-validated with its tuned parameters.

    Returns {"scores": {metric: np.ndarray of per-fold values},
             "fit_time": mean fit time in seconds}.
    """

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("to_dense", FunctionTransformer(_to_dense, accept_sparse=True)),
        ("model", clone(model)),
    ])

    if problem_type == "Classification":
        splitter = StratifiedKFold(
            n_splits=n_folds, shuffle=True, random_state=42
        )
    else:
        splitter = KFold(
            n_splits=n_folds, shuffle=True, random_state=42
        )

    metric_map = get_metric_map(problem_type)

    raw = cross_validate(
        pipeline, X, y,
        cv=splitter,
        scoring=dict(metric_map),
        n_jobs=-1,
        error_score="raise"
    )

    scores = {}

    for display_name, scoring_name in metric_map.items():

        values = np.asarray(raw["test_" + display_name], dtype=float)

        # sklearn reports error metrics negated; flip them back.
        if scoring_name.startswith("neg_"):
            values = -values

        scores[display_name] = values

    return {
        "scores": scores,
        "fit_time": float(np.mean(raw["fit_time"]))
    }


def reset_cleaning_state():

    """
    Invalidates cleaning/derived results that no longer apply
    once the working DataFrame changes (e.g. after an edit,
    a delete, a rename, or a new calculated column).
    """

    st.session_state.clean_issues = None
    st.session_state.clean_summary = None
    st.session_state.calc_col_result = None


def clean_missing_values(data, method):

    data = data.copy()

    if method == "Remove Rows":

        data = data.dropna()

    elif method == "Fill Numerical With Mean":

        numerical_columns = data.select_dtypes(
            include=np.number
        ).columns

        for column in numerical_columns:

            if data[column].isnull().sum() > 0:

                data[column] = data[column].fillna(
                    data[column].mean()
                )

    elif method == "Fill Numerical With Median":

        numerical_columns = data.select_dtypes(
            include=np.number
        ).columns

        for column in numerical_columns:

            if data[column].isnull().sum() > 0:

                data[column] = data[column].fillna(
                    data[column].median()
                )

    elif method == "Fill Missing With 0":

        data = data.fillna(0)

    elif method == "Fill With Most Frequent":

        for column in data.columns:

            if data[column].isnull().sum() > 0:

                mode_value = data[column].mode()

                if len(mode_value) > 0:

                    data[column] = data[column].fillna(
                        mode_value.iloc[0]
                    )

    elif method == "Automatic":

        for column in data.columns:

            if data[column].isnull().sum() == 0:
                continue

            if pd.api.types.is_numeric_dtype(
                data[column]
            ):

                data[column] = data[column].fillna(
                    data[column].median()
                )

            else:

                mode_value = data[column].mode()

                if len(mode_value) > 0:

                    data[column] = data[column].fillna(
                        mode_value.iloc[0]
                    )

                else:

                    data[column] = data[column].fillna(
                        "Unknown"
                    )

    return data


def handle_outliers(data, method):

    data = data.copy()

    numerical_columns = data.select_dtypes(
        include=np.number
    ).columns.tolist()

    if method == "Do Nothing":
        return data

    for column in numerical_columns:

        series = data[column]

        if series.dropna().empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        if method == "Remove Outlier Rows":

            data = data[
                (data[column] >= lower_bound) &
                (data[column] <= upper_bound)
            ]

        elif method == "Replace Outliers With Median":

            median_value = series.median()

            data[column] = np.where(
                (data[column] < lower_bound) |
                (data[column] > upper_bound),
                median_value,
                data[column]
            )

    return data.reset_index(drop=True)


# ============================================================
# AI-POWERED EDA NARRATION
# (Build a compact stats profile -> send to an LLM API ->
#  show a plain-language description of the EDA)
# ============================================================

# Groq uses its OpenAI-compatible Chat Completions API.
DEFAULT_MODELS = {
    "Hugging Face (Free)": "meta-llama/Llama-3.1-8B-Instruct",
    "Groq": "openai/gpt-oss-120b",
    "OpenAI": "gpt-4o-mini",
    "Anthropic (Claude)": "claude-sonnet-4-6",
}

API_ENDPOINTS = {
    "Groq": "https://api.groq.com/openai/v1/chat/completions",
    "OpenAI": "https://api.openai.com/v1/chat/completions",
    "Anthropic (Claude)": "https://api.anthropic.com/v1/messages",
}

PROVIDER_HELP = {
    "Hugging Face (Free)": (
        "Free. Get a token at https://huggingface.co/settings/tokens "
        "(a 'Read' token is enough), or put HF_TOKEN=your_token in a "
        ".env file next to this app so it's picked up automatically."
    ),
    "Groq": "Paid — requires a Groq API key.",
    "OpenAI": "Paid — requires a billed OpenAI API key.",
    "Anthropic (Claude)": "Paid — requires a billed Anthropic API key.",
}


def build_dataset_profile(df, numerical_columns, categorical_columns):

    """
    Builds a compact, text-only statistical profile of the
    DataFrame (shape, dtypes, missingness, numeric summary
    stats, skewness, top categories, correlated pairs,
    duplicate rows) to hand to an LLM as context, instead of
    sending the raw data itself.
    """

    lines = []

    lines.append(f"Rows: {len(df)}, Columns: {len(df.columns)}")

    duplicate_count = int(df.duplicated().sum())
    lines.append(f"Duplicate rows: {duplicate_count}")

    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if len(missing) > 0:

        lines.append("\nColumns with missing values (count, % of rows):")

        for column, count in missing.sort_values(ascending=False).items():

            pct = round(100 * count / len(df), 1) if len(df) else 0
            lines.append(f"- {column}: {count} ({pct}%)")

    else:

        lines.append("\nNo missing values in any column.")

    if numerical_columns:

        lines.append("\nNumerical column summary (mean, std, min, 50%, max, skew):")

        described = df[numerical_columns].describe().T

        for column in numerical_columns[:20]:

            try:

                skew_value = round(float(df[column].skew()), 2)

                row = described.loc[column]

                lines.append(
                    f"- {column}: mean={round(row['mean'], 2)}, "
                    f"std={round(row['std'], 2)}, min={round(row['min'], 2)}, "
                    f"median={round(row['50%'], 2)}, max={round(row['max'], 2)}, "
                    f"skew={skew_value}"
                )

            except Exception:
                continue

        outlier_notes = []

        for column in numerical_columns[:20]:

            bounds = iqr_bounds(df[column])

            if bounds is None:
                continue

            lower_bound, upper_bound = bounds

            outlier_count = int(
                ((df[column] < lower_bound) | (df[column] > upper_bound)).sum()
            )

            if outlier_count > 0:
                outlier_notes.append(f"{column} ({outlier_count} rows)")

        if outlier_notes:

            lines.append(
                "\nColumns with IQR-based outliers: "
                + ", ".join(outlier_notes)
            )

    if categorical_columns:

        lines.append("\nCategorical column top values (up to 10 columns):")

        for column in categorical_columns[:10]:

            value_counts = df[column].astype(str).value_counts().head(3)

            top_values = ", ".join(
                f"{index} ({count})" for index, count in value_counts.items()
            )

            lines.append(
                f"- {column}: {df[column].nunique()} unique values; "
                f"top: {top_values}"
            )

    if len(numerical_columns) >= 2:

        correlation = df[numerical_columns].corr(numeric_only=True)

        pairs = []

        for i, col_a in enumerate(correlation.columns):

            for col_b in correlation.columns[i + 1:]:

                r_value = correlation.loc[col_a, col_b]

                if pd.notnull(r_value) and abs(r_value) >= 0.5:
                    pairs.append((col_a, col_b, round(float(r_value), 2)))

        if pairs:

            pairs.sort(key=lambda item: abs(item[2]), reverse=True)

            lines.append("\nNotably correlated numerical pairs (|r| >= 0.5):")

            for col_a, col_b, r_value in pairs[:15]:
                lines.append(f"- {col_a} & {col_b}: r={r_value}")

    return "\n".join(lines)


def call_llm_api(provider, api_key, model, prompt):
    """
    Send the dataset profile to the selected AI provider.

    Groq and OpenAI use OpenAI-compatible chat completions.
    Anthropic uses its Messages API.
    Hugging Face uses InferenceClient.
    """

    if not api_key or not api_key.strip():
        raise ValueError(f"No API key was provided for {provider}.")

    api_key = api_key.strip()
    model = model.strip()

    system_prompt = (
        "You are a data analyst. You will be given a compact "
        "statistical profile of a dataset (not the raw rows). "
        "Write a clear, plain-language exploratory data analysis "
        "summary covering: overall shape/quality of the data, "
        "notable distributions or skew, missing-value patterns, "
        "outliers, interesting correlations, and 2-4 concrete "
        "recommendations for cleaning or modeling next steps. "
        "Use short paragraphs and bullet points. Do not invent "
        "numbers that are not present in the profile."
    )

    if provider == "Hugging Face (Free)":
        client = InferenceClient(
            provider="hf-inference",
            api_key=api_key,
        )

        response = client.chat_completion(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            max_tokens=800,
        )

        return response.choices[0].message.content.strip()

    if provider == "Anthropic (Claude)":
        response = requests.post(
            API_ENDPOINTS[provider],
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 1000,
                "system": system_prompt,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
            },
            timeout=60,
        )

        if response.status_code != 200:
            try:
                error_detail = response.json()
            except ValueError:
                error_detail = response.text[:500]
            raise RuntimeError(
                f"{provider} API error ({response.status_code}): "
                f"{error_detail}"
            )

        data = response.json()
        text_blocks = [
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        ]

        result = "\n".join(text_blocks).strip()
        if not result:
            raise RuntimeError("Anthropic returned an empty response.")
        return result

    if provider in ("Groq", "OpenAI"):
        response = requests.post(
            API_ENDPOINTS[provider],
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.4,
            },
            timeout=60,
        )

        if response.status_code != 200:
            try:
                error_detail = response.json()
            except ValueError:
                error_detail = response.text[:500]

            # Give a clear message for the common Groq
            # authentication mistake.
            if provider == "Groq" and response.status_code in (401, 403, 400):
                raise RuntimeError(
                    "Groq rejected the API key. Make sure you created the key "
                    "in the Groq Console, copied the complete gsk_... key, "
                    "and that AI Settings is using the Groq key rather than "
                    "a Hugging Face/OpenAI/xAI key. "
                    f"API response: {error_detail}"
                )

            raise RuntimeError(
                f"{provider} API error ({response.status_code}): "
                f"{error_detail}"
            )

        data = response.json()

        try:
            result = data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(
                f"{provider} returned an unexpected response: "
                f"{data}"
            )

        if not result:
            raise RuntimeError(f"{provider} returned an empty response.")

        return result

    raise ValueError(f"Unsupported AI provider: {provider}")


def generate_ai_eda_insights(df, numerical_columns, categorical_columns, provider, api_key, model):

    """
    Builds the dataset profile and asks the selected LLM
    provider to narrate it. Returns the narration text.
    """

    profile_text = build_dataset_profile(
        df, numerical_columns, categorical_columns
    )

    prompt = (
        "Here is the statistical profile of a dataset:\n\n"
        f"{profile_text}\n\n"
        "Write the EDA summary as described."
    )

    return call_llm_api(provider, api_key, model, prompt)



# ============================================================
# AUTOMATED CLEANING PIPELINE
# (Detect -> Recommend -> User Decides -> Apply -> Summary)
# ============================================================

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "is", "are", "was",
    "were", "be", "been", "being", "to", "of", "in", "on", "for",
    "with", "at", "by", "from", "as", "this", "that", "these",
    "those", "it", "its", "i", "you", "he", "she", "we", "they",
    "them", "his", "her", "their", "our", "your", "not", "no",
    "do", "does", "did", "so", "than", "then", "there", "here",
    "have", "has", "had", "will", "would", "can", "could", "should",
    "just", "about", "into", "over", "up", "down", "out", "off",
    "again", "very", "s", "t"
}


def iqr_bounds(series):

    """
    Returns (lower_bound, upper_bound) using the IQR method,
    or None if bounds cannot be computed.
    """

    clean_series = series.dropna()

    if clean_series.empty:
        return None

    q1 = clean_series.quantile(0.25)
    q3 = clean_series.quantile(0.75)

    iqr = q3 - q1

    if iqr == 0:
        return None

    return (q1 - 1.5 * iqr, q3 + 1.5 * iqr)


def detect_text_columns(df):

    """
    Heuristically detects free-text / NLP-style columns
    (as opposed to short categorical labels), based on
    average word count and character length.
    """

    text_columns = []

    for column in df.select_dtypes(include="object").columns:

        values = df[column].dropna().astype(str)

        if values.empty:
            continue

        avg_words = values.str.split().apply(len).mean()
        avg_length = values.str.len().mean()

        if avg_words >= 3 and avg_length >= 15:
            text_columns.append(column)

    return text_columns


def clean_text_series(series, steps):

    """
    Applies the chosen text-cleaning steps to a text
    Series and returns the cleaned Series.
    """

    cleaned = series.astype(str)

    if "Lowercase text" in steps:
        cleaned = cleaned.str.lower()

    if "Remove punctuation" in steps:
        cleaned = cleaned.str.replace(
            r"[^\w\s]", "", regex=True
        )

    if "Remove extra whitespace" in steps:
        cleaned = cleaned.str.strip()
        cleaned = cleaned.str.replace(
            r"\s+", " ", regex=True
        )

    if "Remove stopwords" in steps:
        cleaned = cleaned.apply(
            lambda text: " ".join(
                word for word in text.split()
                if word.lower() not in STOPWORDS
            )
        )

    return cleaned


def detect_cleaning_issues(df):

    """
    Scans the dataset for missing values, duplicate rows,
    outliers and messy text/NLP columns. Returns a list of
    issue dictionaries, each with a recommended action and
    a plain-language reason, so the user can accept, change
    or reject the fix before anything is applied.
    """

    issues = []
    total_rows = len(df)

    if total_rows == 0:
        return issues

    text_columns = detect_text_columns(df)

    # --------------------------------------------------
    # MISSING VALUES (per column)
    # --------------------------------------------------

    for column in df.columns:

        missing_count = int(df[column].isnull().sum())

        if missing_count == 0:
            continue

        pct = (missing_count / total_rows) * 100
        is_text = column in text_columns
        is_numeric = pd.api.types.is_numeric_dtype(df[column])

        if pct > 50:

            recommended = "Drop Column"
            reason = (
                f"{pct:.0f}% of values in '{column}' are missing "
                "— imputing that much data would mostly fabricate "
                "values, so dropping the column is safer."
            )
            options = [
                "Drop Column", "Drop Rows With Missing", "Do Nothing"
            ]

        elif is_text:

            recommended = "Fill With Placeholder"
            reason = (
                f"'{column}' looks like free text with "
                f"{missing_count} missing value(s). Filling with a "
                "placeholder avoids errors in later text/NLP "
                "processing without inventing content."
            )
            options = [
                "Fill With Placeholder", "Drop Rows With Missing",
                "Do Nothing"
            ]

        elif is_numeric:

            skew = df[column].skew()

            if pd.notna(skew) and abs(skew) > 1:

                recommended = "Fill With Median"
                reason = (
                    f"'{column}' has {missing_count} missing value(s) "
                    f"and is skewed (skew={skew:.2f}), so the median "
                    "is more robust than the mean."
                )

            else:

                recommended = "Fill With Mean"
                reason = (
                    f"'{column}' has {missing_count} missing value(s) "
                    "and looks roughly symmetric, so filling with the "
                    "mean preserves the overall average."
                )

            options = [
                "Fill With Mean", "Fill With Median", "Fill With 0",
                "Drop Rows With Missing", "Do Nothing"
            ]

        else:

            recommended = "Fill With Most Frequent"
            reason = (
                f"'{column}' is categorical with {missing_count} "
                "missing value(s); filling with the most frequent "
                "category preserves the existing distribution."
            )
            options = [
                "Fill With Most Frequent", "Drop Rows With Missing",
                "Do Nothing"
            ]

        issues.append({
            "id": f"missing::{column}",
            "category": "Missing Values",
            "column": column,
            "detail": (
                f"{missing_count} missing value(s) "
                f"({pct:.1f}% of rows)"
            ),
            "recommended_action": recommended,
            "reason": reason,
            "options": options,
        })

    # --------------------------------------------------
    # DUPLICATE ROWS (dataset-level)
    # --------------------------------------------------

    duplicate_count = int(df.duplicated().sum())

    if duplicate_count > 0:

        pct = (duplicate_count / total_rows) * 100

        issues.append({
            "id": "duplicates::__dataset__",
            "category": "Duplicates",
            "column": None,
            "detail": (
                f"{duplicate_count} duplicate row(s) "
                f"({pct:.1f}% of rows)"
            ),
            "recommended_action": "Remove Duplicate Rows",
            "reason": (
                "Exact duplicate rows add no new information and "
                "can bias a model by over-weighting repeated cases."
            ),
            "options": ["Remove Duplicate Rows", "Do Nothing"],
        })

    # --------------------------------------------------
    # OUTLIERS (per numeric column, IQR method)
    # --------------------------------------------------

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    for column in numerical_columns:

        bounds = iqr_bounds(df[column])

        if bounds is None:
            continue

        lower_bound, upper_bound = bounds

        outlier_mask = (
            (df[column] < lower_bound) |
            (df[column] > upper_bound)
        )

        outlier_count = int(outlier_mask.sum())

        if outlier_count == 0:
            continue

        pct = (outlier_count / total_rows) * 100

        if pct <= 1:

            recommended = "Remove Outlier Rows"
            reason = (
                f"Only {outlier_count} row(s) ({pct:.1f}%) in "
                f"'{column}' are extreme outliers — safe to drop "
                "without losing much data."
            )

        elif pct <= 10:

            recommended = "Replace Outliers With Median"
            reason = (
                f"{outlier_count} row(s) ({pct:.1f}%) in '{column}' "
                "are outliers — replacing them with the median keeps "
                "every row while reducing skew."
            )

        else:

            recommended = "Do Nothing"
            reason = (
                f"{pct:.1f}% of rows in '{column}' are flagged as "
                "outliers — that's a large share, likely natural "
                "spread rather than errors, so review manually "
                "before changing anything."
            )

        issues.append({
            "id": f"outliers::{column}",
            "category": "Outliers",
            "column": column,
            "detail": (
                f"{outlier_count} outlier value(s) ({pct:.1f}% of "
                "rows), detected using the IQR method"
            ),
            "recommended_action": recommended,
            "reason": reason,
            "options": [
                "Remove Outlier Rows", "Replace Outliers With Median",
                "Do Nothing"
            ],
        })

    # --------------------------------------------------
    # TEXT / NLP COLUMNS (formatting issues)
    # --------------------------------------------------

    for column in text_columns:

        values = df[column].dropna().astype(str)

        if values.empty:
            continue

        has_mixed_case = (values != values.str.lower()).any()
        has_punctuation = values.str.contains(
            r"[^\w\s]", regex=True
        ).any()
        has_extra_space = values.str.contains(
            r"^\s|\s$|\s{2,}", regex=True
        ).any()

        recommended_steps = []

        if has_mixed_case:
            recommended_steps.append("Lowercase text")

        if has_punctuation:
            recommended_steps.append("Remove punctuation")

        if has_extra_space:
            recommended_steps.append("Remove extra whitespace")

        if not recommended_steps:
            continue

        issues.append({
            "id": f"text::{column}",
            "category": "Text / NLP",
            "column": column,
            "detail": (
                f"'{column}' looks like free text and has "
                "inconsistent formatting"
                + (" (mixed case" if has_mixed_case else "")
                + (", punctuation" if has_punctuation else "")
                + (", extra whitespace)" if has_extra_space else ")")
            ),
            "recommended_action": recommended_steps,
            "reason": (
                "Standardizing text formatting reduces noisy "
                "variation (e.g. 'Good', 'good ', 'good!' being "
                "treated as different values) before analysis or "
                "further NLP processing."
            ),
            "options": [
                "Lowercase text", "Remove punctuation",
                "Remove extra whitespace", "Remove stopwords"
            ],
        })

    return issues


def apply_cleaning_decisions(df, issues, decisions):

    """
    Applies the user's accepted/changed decisions for each
    detected issue, in a fixed, predictable order. Returns
    the cleaned DataFrame plus a list of summary entries
    describing exactly what changed.
    """

    working = df.copy()
    summary = []

    issues_by_id = {issue["id"]: issue for issue in issues}

    # ---- Duplicates first (so later stats reflect unique rows) ----

    duplicate_issue = issues_by_id.get("duplicates::__dataset__")

    if duplicate_issue is not None:

        action = decisions.get(
            duplicate_issue["id"],
            duplicate_issue["recommended_action"]
        )

        if action == "Remove Duplicate Rows":

            before = len(working)

            working = (
                working.drop_duplicates().reset_index(drop=True)
            )

            removed = before - len(working)

            summary.append({
                "Category": "Duplicates",
                "Column": "-",
                "Action Applied": "Remove Duplicate Rows",
                "Effect": f"{removed} duplicate row(s) removed",
            })

    # ---- Missing values ----

    for issue in issues:

        if issue["category"] != "Missing Values":
            continue

        column = issue["column"]

        if column not in working.columns:
            continue

        action = decisions.get(issue["id"], issue["recommended_action"])

        if action == "Do Nothing":
            continue

        before_missing = int(working[column].isnull().sum())

        if before_missing == 0:
            continue

        if action == "Drop Column":

            working = working.drop(columns=[column])
            effect = f"Column dropped ({before_missing} missing)"

        elif action == "Drop Rows With Missing":

            working = working.dropna(
                subset=[column]
            ).reset_index(drop=True)

            effect = f"{before_missing} row(s) with missing dropped"

        elif action == "Fill With Mean":

            working[column] = working[column].fillna(
                working[column].mean()
            )
            effect = f"{before_missing} value(s) filled with mean"

        elif action == "Fill With Median":

            working[column] = working[column].fillna(
                working[column].median()
            )
            effect = f"{before_missing} value(s) filled with median"

        elif action == "Fill With 0":

            working[column] = working[column].fillna(0)
            effect = f"{before_missing} value(s) filled with 0"

        elif action == "Fill With Most Frequent":

            mode_value = working[column].mode()

            if len(mode_value) > 0:
                working[column] = working[column].fillna(
                    mode_value.iloc[0]
                )

            effect = (
                f"{before_missing} value(s) filled with most "
                "frequent category"
            )

        elif action == "Fill With Placeholder":

            working[column] = working[column].fillna("missing")
            effect = (
                f"{before_missing} value(s) filled with placeholder"
            )

        else:
            continue

        summary.append({
            "Category": "Missing Values",
            "Column": column,
            "Action Applied": action,
            "Effect": effect,
        })

    # ---- Outliers ----

    for issue in issues:

        if issue["category"] != "Outliers":
            continue

        column = issue["column"]

        if column not in working.columns:
            continue

        action = decisions.get(issue["id"], issue["recommended_action"])

        if action == "Do Nothing":
            continue

        bounds = iqr_bounds(working[column])

        if bounds is None:
            continue

        lower_bound, upper_bound = bounds

        outlier_mask = (
            (working[column] < lower_bound) |
            (working[column] > upper_bound)
        )

        outlier_count = int(outlier_mask.sum())

        if outlier_count == 0:
            continue

        if action == "Remove Outlier Rows":

            working = working[~outlier_mask].reset_index(drop=True)
            effect = f"{outlier_count} outlier row(s) removed"

        elif action == "Replace Outliers With Median":

            median_value = working[column].median()

            working[column] = np.where(
                outlier_mask, median_value, working[column]
            )
            effect = (
                f"{outlier_count} outlier value(s) replaced with "
                "median"
            )

        else:
            continue

        summary.append({
            "Category": "Outliers",
            "Column": column,
            "Action Applied": action,
            "Effect": effect,
        })

    # ---- Text / NLP ----

    for issue in issues:

        if issue["category"] != "Text / NLP":
            continue

        column = issue["column"]

        if column not in working.columns:
            continue

        steps = decisions.get(
            issue["id"], issue["recommended_action"]
        )

        if not steps:
            continue

        non_null_mask = working[column].notna()

        working.loc[non_null_mask, column] = clean_text_series(
            working.loc[non_null_mask, column], steps
        )

        summary.append({
            "Category": "Text / NLP",
            "Column": column,
            "Action Applied": ", ".join(steps),
            "Effect": (
                f"Reformatted {int(non_null_mask.sum())} text "
                "value(s)"
            ),
        })

    return working, summary


# ============================================================
# CALCULATED COLUMN FEATURE
# (Safe, AST-based arithmetic formula evaluation)
#
# Formulas are never passed to eval()/exec(). Instead:
#   1. Column names (which may contain spaces) are matched in
#      the raw formula text and swapped for safe placeholder
#      identifiers.
#   2. The placeholder formula is parsed with Python's `ast`
#      module.
#   3. Every node in the parsed tree is checked against a
#      strict whitelist (numbers, column placeholders, and the
#      arithmetic operators + - * / % ** and unary +/-). Any
#      function call, attribute access, subscript, comparison,
#      boolean logic, or other construct is rejected before any
#      evaluation happens.
#   4. Only after validation does a small recursive evaluator
#      walk the whitelisted tree and compute the result using
#      pandas Series arithmetic.
# This is the "ast whitelist" approach recommended for
# evaluating untrusted arithmetic expressions, since it can't
# execute arbitrary Python the way eval() can.
# ============================================================

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARYOPS = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# ast.walk() also visits the operator symbol nodes themselves
# (ast.Mult, ast.Add, ...), not just ast.BinOp/ast.UnaryOp, so
# the whitelist must include them too.
_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Name,
    ast.Load,
    ast.Constant,
    tuple(_ALLOWED_BINOPS.keys())
    + tuple(_ALLOWED_UNARYOPS.keys()),
)


def validate_calculated_column_name(name, existing_columns):

    """
    Validates a proposed name for a new calculated column.

    Returns (is_valid, cleaned_name, error_message). When
    is_valid is False, error_message explains why in
    beginner-friendly terms.
    """

    cleaned_name = name.strip() if name else ""

    if not cleaned_name:

        return False, cleaned_name, (
            "Please enter a name for the new column."
        )

    if cleaned_name in existing_columns:

        return False, cleaned_name, (
            f"A column named '{cleaned_name}' already exists. "
            "Choose a different name, or rename/delete the "
            "existing column first."
        )

    return True, cleaned_name, None


def _find_referenced_columns(formula, available_columns):

    """
    Finds which existing columns are referenced in the formula
    text and replaces each occurrence with a safe placeholder
    identifier (e.g. '__col_0__') that ast can parse, even when
    the column name itself contains spaces or punctuation.

    Longer column names are matched first, so a column like
    'Unit Price' is matched whole rather than being split into
    'Unit' and 'Price' if both also happen to be column names.

    Returns (placeholder_formula, column_map), where column_map
    maps each placeholder back to the original column name.
    """

    column_map = {}
    placeholder_formula = formula

    sorted_columns = sorted(
        available_columns, key=len, reverse=True
    )

    for index, column in enumerate(sorted_columns):

        placeholder = f"__col_{index}__"

        # Word-boundary-style match that also works for names
        # containing spaces: the match must not be preceded or
        # followed by another letter/digit/underscore.
        pattern = (
            r"(?<![A-Za-z0-9_])"
            + re.escape(column)
            + r"(?![A-Za-z0-9_])"
        )

        if re.search(pattern, placeholder_formula):

            placeholder_formula = re.sub(
                pattern, placeholder, placeholder_formula
            )

            column_map[placeholder] = column

    return placeholder_formula, column_map


def validate_formula(formula, available_columns):

    """
    Validates a formula string without evaluating it, using a
    strict ast-node whitelist.

    Returns (is_valid, error_message, parsed_ast, column_map).
    On success, parsed_ast and column_map are ready to be
    passed straight to the evaluator.
    """

    cleaned_formula = formula.strip() if formula else ""

    if not cleaned_formula:
        return False, "Please enter a formula.", None, None

    placeholder_formula, column_map = _find_referenced_columns(
        cleaned_formula, available_columns
    )

    if not column_map:

        return False, (
            "The formula doesn't reference any existing "
            "column. Use the exact column names shown below, "
            "e.g. 'Unit Price * Quantity'."
        ), None, None

    try:

        parsed = ast.parse(placeholder_formula, mode="eval")

    except SyntaxError:

        return False, (
            "The formula isn't valid. Check for typos, missing "
            "operators, or unmatched parentheses."
        ), None, None

    for node in ast.walk(parsed):

        if not isinstance(node, _ALLOWED_AST_NODES):

            return False, (
                "Only column names, numbers, and the operators "
                "+ - * / % ** ( ) are allowed. Function calls, "
                "attribute access, and other expressions are "
                "not supported."
            ), None, None

        if (
            isinstance(node, ast.BinOp)
            and type(node.op) not in _ALLOWED_BINOPS
        ):

            return False, (
                "Unsupported operator in formula. Supported "
                "operators are + - * / % ** ()."
            ), None, None

        if (
            isinstance(node, ast.UnaryOp)
            and type(node.op) not in _ALLOWED_UNARYOPS
        ):

            return False, (
                "Unsupported operator in formula. Supported "
                "operators are + - * / % ** ()."
            ), None, None

        if isinstance(
            node, ast.Constant
        ) and not isinstance(node.value, (int, float)):

            return False, (
                "Only numeric constants are allowed in the "
                "formula."
            ), None, None

        if (
            isinstance(node, ast.Name)
            and node.id not in column_map
        ):

            return False, (
                f"'{node.id}' is not a recognized column name. "
                "Check the spelling against the available "
                "columns listed below."
            ), None, None

    return True, None, parsed, column_map


def _eval_ast_node(node, series_map):

    """
    Recursively evaluates an already-whitelisted ast node using
    pandas Series looked up from series_map. No user-supplied
    text is ever passed to eval()/exec(); each operator here is
    an explicit, hard-coded Python function.
    """

    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, series_map)

    if isinstance(node, ast.Constant):
        return node.value

    if isinstance(node, ast.Name):
        return series_map[node.id]

    if isinstance(node, ast.BinOp):

        left = _eval_ast_node(node.left, series_map)
        right = _eval_ast_node(node.right, series_map)

        op_func = _ALLOWED_BINOPS[type(node.op)]

        with np.errstate(divide="ignore", invalid="ignore"):
            return op_func(left, right)

    if isinstance(node, ast.UnaryOp):

        operand = _eval_ast_node(node.operand, series_map)

        op_func = _ALLOWED_UNARYOPS[type(node.op)]

        return op_func(operand)

    raise ValueError("Unsupported expression.")


def evaluate_safe_formula(df, formula, available_columns):

    """
    Validates and safely evaluates a formula against df.

    Returns (result_series, warnings, error_message). On
    success, error_message is None. On failure, result_series
    is None and error_message explains what went wrong.
    """

    is_valid, error_message, parsed, column_map = (
        validate_formula(formula, available_columns)
    )

    if not is_valid:
        return None, [], error_message

    if len(df) == 0:
        return pd.Series(dtype="float64"), [], None

    warnings_list = []
    series_map = {}

    for placeholder, column in column_map.items():

        original_series = df[column]

        if pd.api.types.is_numeric_dtype(original_series):

            numeric_series = original_series

        else:

            numeric_series = pd.to_numeric(
                original_series, errors="coerce"
            )

            became_missing = (
                numeric_series.isnull()
                & original_series.notnull()
            ).sum()

            if became_missing > 0:

                return None, [], (
                    f"Column '{column}' contains non-numeric "
                    "values, so it can't be used in a "
                    "calculated column formula."
                )

        series_map[placeholder] = numeric_series

    try:

        result = _eval_ast_node(parsed, series_map)

    except ZeroDivisionError:

        return None, [], (
            "The formula involves division or modulo by zero "
            "and could not be evaluated."
        )

    except Exception as e:

        return None, [], f"Could not evaluate the formula: {e}"

    if not isinstance(result, pd.Series):

        # The formula evaluated to a single constant (e.g. it
        # only used literals) - broadcast it across all rows.
        result = pd.Series(
            [result] * len(df), index=df.index
        )

    inf_count = int(np.isinf(result).sum())

    if inf_count > 0:

        warnings_list.append(
            f"{inf_count} row(s) involved division by zero and "
            "were set to Inf/-Inf."
        )

    nan_count = int(result.isnull().sum())

    if nan_count > 0:

        warnings_list.append(
            f"{nan_count} row(s) produced an undefined result "
            "(e.g. missing input values or 0/0) and were set "
            "to NaN."
        )

    return result, warnings_list, None


def create_calculated_column(df, column_name, formula):

    """
    Validates the column name and formula, evaluates the
    formula safely, and appends the result as a new column.

    Returns (new_df, warnings, error). On success, error is
    None and new_df is a copy of df with the new column
    appended. On failure, new_df is None and error explains
    what went wrong.
    """

    available_columns = df.columns.tolist()

    is_name_valid, cleaned_name, name_error = (
        validate_calculated_column_name(
            column_name, available_columns
        )
    )

    if not is_name_valid:
        return None, [], name_error

    result, warnings_list, formula_error = (
        evaluate_safe_formula(df, formula, available_columns)
    )

    if formula_error:
        return None, [], formula_error

    new_df = df.copy()
    new_df[cleaned_name] = result

    return new_df, warnings_list, None


# ============================================================
# ADD COLUMN FEATURE — BLANK/DEFAULT COLUMN
# AND GUIDED FORMULA BUILDER
#
# The "Add Column" section offers two ways to create a column:
#   1. A blank column with a default value (add_blank_column).
#   2. A calculated column built from a guided column/operator/
#      column (or constant) picker (add_calculated_column_from
#      _builder), which avoids free-text formulas entirely for
#      users who prefer point-and-click.
#   3. An "Advanced Formula" mode for power users, which reuses
#      the existing safe AST-based create_calculated_column()
#      defined above rather than duplicating that logic.
# ============================================================

def validate_new_column_name(column_name, existing_columns):

    """
    Thin, descriptively-named wrapper around
    validate_calculated_column_name(), reused here so the
    "Add Column" helpers don't duplicate name-validation logic.
    """

    return validate_calculated_column_name(
        column_name, existing_columns
    )


def add_blank_column(df, column_name, value_type, raw_value):

    """
    Creates a new column filled with a single default value of
    the requested type ('Text', 'Number', or 'Boolean').

    Returns (new_df, warnings, error). On failure, new_df is
    None and error explains what went wrong.
    """

    is_valid, cleaned_name, name_error = validate_new_column_name(
        column_name, df.columns.tolist()
    )

    if not is_valid:
        return None, [], name_error

    if value_type == "Number":

        try:

            default_value = float(raw_value)

            # Store whole numbers as ints for a cleaner column.
            if default_value.is_integer():
                default_value = int(default_value)

        except (TypeError, ValueError):

            return None, [], (
                "Please enter a valid number for the default "
                "value."
            )

    elif value_type == "Boolean":

        default_value = bool(raw_value)

    else:

        default_value = (
            str(raw_value) if raw_value is not None else ""
        )

    new_df = df.copy()

    if len(new_df) == 0:
        new_df[cleaned_name] = pd.Series(dtype=object)
    else:
        new_df[cleaned_name] = default_value

    return new_df, [], None


# Operator symbols supported by the guided formula builder,
# mapped to real Python arithmetic functions. Kept identical to
# the operators supported by the advanced/free-text formula
# mode for consistency.
_BUILDER_OPERATORS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "%": operator.mod,
    "**": operator.pow,
}


def _resolve_builder_operand(df, operand):

    """
    Resolves one side of a guided-builder formula.

    operand is a dict: {"kind": "column", "value": <col name>}
    or {"kind": "constant", "value": <number>}.

    Returns (resolved, error). resolved is a numeric pandas
    Series for a column operand, or a plain float for a
    constant operand.
    """

    if operand["kind"] == "column":

        column = operand["value"]

        if column not in df.columns:

            return None, (
                f"Column '{column}' does not exist in the "
                "current dataset."
            )

        series = df[column]

        if pd.api.types.is_numeric_dtype(series):
            return series, None

        numeric_series = pd.to_numeric(series, errors="coerce")

        became_missing = (
            numeric_series.isnull() & series.notnull()
        ).sum()

        if became_missing > 0:

            return None, (
                f"Column '{column}' contains non-numeric "
                "values, so it can't be used in this "
                "calculation."
            )

        return numeric_series, None

    # Constant operand.
    try:
        return float(operand["value"]), None
    except (TypeError, ValueError):
        return None, "Please enter a valid numeric constant."


def calculate_column_from_operands(
    df, left_operand, operator_symbol, right_operand
):

    """
    Computes a result Series from two operands (each either a
    column or a constant) and an operator symbol, without
    building or parsing any formula text.

    Returns (result_series, warnings, error).
    """

    if operator_symbol not in _BUILDER_OPERATORS:

        return None, [], (
            "Unsupported operator. Supported operators are "
            "+ - * / % **."
        )

    left_value, left_error = _resolve_builder_operand(
        df, left_operand
    )

    if left_error:
        return None, [], left_error

    right_value, right_error = _resolve_builder_operand(
        df, right_operand
    )

    if right_error:
        return None, [], right_error

    if len(df) == 0:
        return pd.Series(dtype="float64"), [], None

    op_func = _BUILDER_OPERATORS[operator_symbol]

    try:

        with np.errstate(divide="ignore", invalid="ignore"):
            result = op_func(left_value, right_value)

    except Exception as e:

        return None, [], f"Could not compute the calculation: {e}"

    if not isinstance(result, pd.Series):

        result = pd.Series(
            [result] * len(df), index=df.index
        )

    warnings_list = []

    inf_count = int(np.isinf(result).sum())

    if inf_count > 0:

        warnings_list.append(
            f"{inf_count} row(s) involved division by zero and "
            "were set to Inf/-Inf."
        )

    nan_count = int(result.isnull().sum())

    if nan_count > 0:

        warnings_list.append(
            f"{nan_count} row(s) produced a missing/undefined "
            "result because the source columns contain missing "
            "values."
        )

    return result, warnings_list, None


def add_calculated_column_from_builder(
    df, column_name, left_operand, operator_symbol, right_operand
):

    """
    Validates the new column name and the two operands, then
    appends the calculated result as a new column.

    Returns (new_df, warnings, error).
    """

    is_name_valid, cleaned_name, name_error = (
        validate_new_column_name(column_name, df.columns.tolist())
    )

    if not is_name_valid:
        return None, [], name_error

    result, warnings_list, calc_error = (
        calculate_column_from_operands(
            df, left_operand, operator_symbol, right_operand
        )
    )

    if calc_error:
        return None, [], calc_error

    new_df = df.copy()
    new_df[cleaned_name] = result

    return new_df, warnings_list, None


# ============================================================
# DYNAMIC EDA — COLUMN TYPE DETECTION
# ============================================================
#
# The EDA tab below asks the user to pick one column (and,
# optionally, a second one for relationship analysis) and then
# automatically shows the visualizations that make sense for
# that column's data. detect_column_type() is the single place
# that decides what "kind" of column something is; every
# plotting function downstream trusts that classification.
# ============================================================

def _is_boolean_like_column(series):

    """
    True/False, Yes/No, Y/N, or 0/1 columns (as an actual bool
    dtype, or as a text/numeric column with only those values)
    are treated as boolean/categorical rather than numeric.
    """

    if pd.api.types.is_bool_dtype(series):
        return True

    values = series.dropna()

    if values.empty:
        return False

    normalized_values = {
        str(value).strip().lower() for value in values.unique()
    }

    boolean_tokens = {
        "true", "false", "yes", "no", "y", "n",
        "0", "1", "0.0", "1.0"
    }

    return (
        len(normalized_values) <= 2
        and normalized_values.issubset(boolean_tokens)
    )


def _is_year_like_column(series, column_name):

    """
    A numeric column named something like 'Year' or
    'Model_Year', with plausible calendar-year values, is
    treated as a time-related column for trend analysis.
    """

    if "year" not in str(column_name).lower():
        return False

    numeric_values = pd.to_numeric(
        series, errors="coerce"
    ).dropna()

    if numeric_values.empty:
        return False

    in_year_range = numeric_values.between(1800, 2100)

    is_whole_number = (
        numeric_values == numeric_values.round()
    )

    return (
        in_year_range.mean() >= 0.9
        and is_whole_number.mean() >= 0.9
    )


def _looks_like_datetime_strings(series, column_name):

    """
    Heuristically detects text columns that actually hold
    dates (e.g. 'Purchase_Date'), without misclassifying plain
    numeric-looking strings (like a bare '2015') as dates.
    """

    sample = series.dropna().astype(str).head(200)

    if sample.empty:
        return False

    name_hints_date = any(
        hint in str(column_name).lower()
        for hint in ["date", "time", "timestamp"]
    )

    # A column of pure digit strings (e.g. "2015") is much more
    # likely to be a year/ID than a date, unless its name says
    # otherwise.
    all_pure_digits = sample.str.fullmatch(r"\d+").all()

    if all_pure_digits and not name_hints_date:
        return False

    parsed = pd.to_datetime(sample, errors="coerce")
    success_rate = parsed.notnull().mean()

    required_rate = 0.7 if name_hints_date else 0.9

    return success_rate >= required_rate


def detect_column_type(df, column):

    """
    Classifies a column as one of:
      'boolean', 'datetime', 'numeric', 'text', 'categorical'

    Order matters: boolean and datetime/year checks run before
    the general numeric check, since a bool or a year column
    would otherwise also satisfy is_numeric_dtype().
    """

    series = df[column]

    if _is_boolean_like_column(series):
        return "boolean"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    if pd.api.types.is_numeric_dtype(series):

        if _is_year_like_column(series, column):
            return "datetime"

        return "numeric"

    non_null_values = series.dropna()

    if non_null_values.empty:
        return "categorical"

    # Numeric columns that were loaded/stored as text (e.g.
    # "1,200" or "$50000") still count as numeric.
    numeric_converted = pd.to_numeric(
        non_null_values, errors="coerce"
    )

    if numeric_converted.notnull().mean() >= 0.95:

        if _is_year_like_column(series, column):
            return "datetime"

        return "numeric"

    if _looks_like_datetime_strings(series, column):
        return "datetime"

    if column in detect_text_columns(df):
        return "text"

    return "categorical"


def _get_numeric_series(df, column):

    """
    Returns a numeric pandas Series for a column, coercing
    numeric-looking text to numbers and turning infinities into
    NaN so downstream plots never choke on them.
    """

    return pd.to_numeric(
        df[column], errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)


def get_column_summary(df, column):

    """
    Builds a dictionary of summary information for a column,
    tailored to its detected type. Always includes count,
    missing, unique, and type; adds type-specific keys on top.
    """

    series = df[column]
    col_type = detect_column_type(df, column)

    summary = {
        "type": col_type,
        "count": int(series.notnull().sum()),
        "missing": int(series.isnull().sum()),
        "unique": int(series.nunique(dropna=True)),
    }

    if col_type == "numeric":

        numeric_series = _get_numeric_series(
            df, column
        ).dropna()

        if not numeric_series.empty:

            summary.update({
                "mean": numeric_series.mean(),
                "median": numeric_series.median(),
                "std": numeric_series.std(),
                "min": numeric_series.min(),
                "max": numeric_series.max(),
            })

    elif col_type in ("categorical", "boolean"):

        counts = series.dropna().astype(str).value_counts()

        if not counts.empty:

            summary["most_frequent"] = counts.index[0]
            summary["most_frequent_count"] = int(
                counts.iloc[0]
            )

    elif col_type == "datetime":

        if _is_year_like_column(series, column):

            numeric_series = pd.to_numeric(
                series, errors="coerce"
            ).dropna()

            if not numeric_series.empty:

                summary["min_year"] = int(
                    numeric_series.min()
                )
                summary["max_year"] = int(
                    numeric_series.max()
                )

        else:

            datetime_series = pd.to_datetime(
                series, errors="coerce"
            ).dropna()

            if not datetime_series.empty:

                summary["min_date"] = datetime_series.min()
                summary["max_date"] = datetime_series.max()

    elif col_type == "text":

        text_series = series.dropna().astype(str)

        if not text_series.empty:

            summary["avg_length"] = (
                text_series.str.len().mean()
            )
            summary["avg_word_count"] = (
                text_series.str.split().apply(len).mean()
            )

    return summary


# ============================================================
# DYNAMIC EDA — PLOTTING FUNCTIONS
# ============================================================
#
# Each function below builds and returns Matplotlib figures
# (it never calls st.pyplot itself) plus a list of
# beginner-friendly warning strings for anything that couldn't
# be plotted. The Streamlit UI code renders the figures and
# warnings, and is responsible for calling plt.close() on them.
# ============================================================

def plot_numeric_visualizations(df, column):

    """
    Builds a histogram, box plot, and KDE (density) plot for a
    numeric column.

    Returns a dict with keys 'histogram', 'boxplot', 'kde'
    (each a Figure or None) and 'warnings' (a list of strings).
    """

    warnings_list = []

    result = {
        "histogram": None,
        "boxplot": None,
        "kde": None,
        "warnings": warnings_list,
    }

    series = _get_numeric_series(df, column).dropna()

    if series.empty:

        warnings_list.append(
            "There are not enough valid numeric values to "
            "generate this visualization."
        )

        return result

    if series.nunique() == 1:

        warnings_list.append(
            "This column contains only one unique value "
            f"({series.iloc[0]}), so distribution analysis is "
            "limited."
        )

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.histplot(series, ax=ax)

    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")

    result["histogram"] = fig

    fig2, ax2 = plt.subplots(figsize=(8, 3))

    sns.boxplot(x=series, ax=ax2)

    ax2.set_title(f"Box Plot of {column}")
    ax2.set_xlabel(column)

    result["boxplot"] = fig2

    if series.nunique() >= 2 and len(series) >= 2:

        try:

            fig3, ax3 = plt.subplots(figsize=(8, 4))

            sns.kdeplot(series, ax=ax3, fill=True)

            ax3.set_title(f"Density Plot of {column}")
            ax3.set_xlabel(column)
            ax3.set_ylabel("Density")

            result["kde"] = fig3

        except Exception:

            warnings_list.append(
                "The density plot could not be generated for "
                "this column."
            )

    else:

        warnings_list.append(
            "Not enough distinct values to generate a density "
            "plot."
        )

    return result


def plot_categorical_visualizations(df, column, top_n=10):

    """
    Builds a frequency bar chart and a percentage-distribution
    chart (pie for few categories, bar otherwise) for a
    categorical/boolean column.

    Returns a dict with keys 'bar', 'percentage',
    'total_categories', 'shown_categories', and 'warnings'.
    """

    warnings_list = []

    result = {
        "bar": None,
        "percentage": None,
        "total_categories": 0,
        "shown_categories": 0,
        "warnings": warnings_list,
    }

    series = df[column].dropna().astype(str)

    if series.empty:

        warnings_list.append(
            "There are not enough valid values to generate "
            "this visualization."
        )

        return result

    counts = series.value_counts()
    total_categories = int(counts.shape[0])

    result["total_categories"] = total_categories

    if total_categories == 1:

        warnings_list.append(
            "This column contains only one unique value "
            f"({counts.index[0]}), so distribution analysis is "
            "limited."
        )

    top_counts = counts.head(top_n)
    shown_categories = int(top_counts.shape[0])

    result["shown_categories"] = shown_categories

    if total_categories > top_n:

        warnings_list.append(
            f"This column contains {total_categories} "
            f"categories. Showing only the top {top_n} by "
            "frequency."
        )

    longest_label = (
        top_counts.index.astype(str).str.len().max()
    )

    use_horizontal = shown_categories > 6 or longest_label > 12

    bar_title = f"Count of Records by {column}"

    if total_categories > shown_categories:
        bar_title += f" (Top {shown_categories} of {total_categories})"

    if use_horizontal:

        fig, ax = plt.subplots(
            figsize=(8, max(3, shown_categories * 0.4))
        )

        top_counts.sort_values().plot(kind="barh", ax=ax)

        ax.set_xlabel("Count")
        ax.set_ylabel(column)

    else:

        fig, ax = plt.subplots(figsize=(9, 5))

        top_counts.plot(kind="bar", ax=ax)

        ax.set_xlabel(column)
        ax.set_ylabel("Count")

        ax.tick_params(axis="x", rotation=45)

    ax.set_title(bar_title)

    result["bar"] = fig

    percentages = (
        top_counts / series.shape[0] * 100
    ).round(2)

    if total_categories <= 6:

        fig2, ax2 = plt.subplots(figsize=(6, 6))

        percentages.plot(
            kind="pie", autopct="%1.1f%%", ax=ax2, ylabel=""
        )

        ax2.set_title(f"Percentage Distribution of {column}")

    else:

        fig2, ax2 = plt.subplots(figsize=(9, 5))

        percentages.plot(kind="bar", ax=ax2)

        ax2.set_title(
            f"Percentage Distribution of {column} "
            f"(Top {shown_categories})"
        )
        ax2.set_xlabel(column)
        ax2.set_ylabel("Percentage (%)")

        ax2.tick_params(axis="x", rotation=45)

    result["percentage"] = fig2

    return result


def _infer_datetime_freq(datetime_series):

    """
    Picks a sensible grouping period (Day/Month/Quarter/Year)
    for a "records over time" chart, based on the span of dates
    present.
    """

    span_days = (
        datetime_series.max() - datetime_series.min()
    ).days

    if span_days <= 60:
        return "D"

    if span_days <= 730:
        return "M"

    if span_days <= 365 * 8:
        return "Q"

    return "Y"


def plot_datetime_visualizations(
    df, column, numeric_column=None, aggregation="mean"
):

    """
    Builds a "records over time" line chart for a datetime or
    year-like column, and optionally a second line chart of a
    numeric column aggregated over the same time periods.

    Returns a dict with keys 'count_over_time',
    'numeric_trend', and 'warnings'.
    """

    warnings_list = []

    result = {
        "count_over_time": None,
        "numeric_trend": None,
        "warnings": warnings_list,
    }

    is_year_like = _is_year_like_column(df[column], column)

    if is_year_like:

        time_values = pd.to_numeric(
            df[column], errors="coerce"
        )

    else:

        time_values = pd.to_datetime(
            df[column], errors="coerce"
        )

    valid_time = time_values.dropna()

    if valid_time.empty:

        warnings_list.append(
            "There are not enough valid date/year values to "
            "generate this visualization."
        )

        return result

    if is_year_like:

        counts = (
            valid_time.astype(int)
            .value_counts()
            .sort_index()
        )

        x_labels = counts.index.astype(str)

    else:

        freq = _infer_datetime_freq(valid_time)

        counts = (
            valid_time.dt.to_period(freq)
            .value_counts()
            .sort_index()
        )

        x_labels = counts.index.astype(str)

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(x_labels, counts.values, marker="o")

    ax.set_title("Number of Records Over Time")
    ax.set_xlabel(column)
    ax.set_ylabel("Count")

    ax.tick_params(axis="x", rotation=45)

    result["count_over_time"] = fig

    if numeric_column:

        numeric_values = _get_numeric_series(
            df, numeric_column
        )

        combined = pd.DataFrame({
            "_time": time_values,
            "_value": numeric_values,
        }).dropna()

        if combined.empty:

            warnings_list.append(
                "There are not enough valid values to plot "
                f"{numeric_column} over {column}."
            )

        else:

            if is_year_like:

                grouped = (
                    combined
                    .assign(_time=combined["_time"].astype(int))
                    .groupby("_time")["_value"]
                    .agg(aggregation)
                    .sort_index()
                )

                x_labels_2 = grouped.index.astype(str)

            else:

                grouped = (
                    combined
                    .groupby(
                        combined["_time"].dt.to_period(freq)
                    )["_value"]
                    .agg(aggregation)
                    .sort_index()
                )

                x_labels_2 = grouped.index.astype(str)

            fig2, ax2 = plt.subplots(figsize=(10, 4))

            ax2.plot(
                x_labels_2,
                grouped.values,
                marker="o",
                color="darkorange"
            )

            ax2.set_title(
                f"{aggregation.title()} {numeric_column} "
                f"Over {column}"
            )
            ax2.set_xlabel(column)
            ax2.set_ylabel(
                f"{aggregation.title()} {numeric_column}"
            )

            ax2.tick_params(axis="x", rotation=45)

            result["numeric_trend"] = fig2

    return result


def plot_text_visualizations(df, column, top_n=10):

    """
    Builds text-length and word-count distribution charts for a
    free-text column, plus a table of the most frequent values.

    Returns a dict with keys 'length_hist', 'word_count_hist',
    'top_values' (a Series or None), 'unique_count',
    'missing_count', and 'warnings'.
    """

    warnings_list = []

    result = {
        "length_hist": None,
        "word_count_hist": None,
        "top_values": None,
        "unique_count": int(df[column].nunique(dropna=True)),
        "missing_count": int(df[column].isnull().sum()),
        "warnings": warnings_list,
    }

    series = df[column].dropna().astype(str)

    if series.empty:

        warnings_list.append(
            "There are not enough valid values to generate "
            "this visualization."
        )

        return result

    if result["unique_count"] > 50:

        warnings_list.append(
            "This column contains many unique text values. "
            "Showing only the top frequent values."
        )

    lengths = series.str.len()
    word_counts = series.str.split().apply(len)

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.histplot(lengths, ax=ax)

    ax.set_title(f"Text Length Distribution — {column}")
    ax.set_xlabel("Character Length")
    ax.set_ylabel("Frequency")

    result["length_hist"] = fig

    fig2, ax2 = plt.subplots(figsize=(8, 4))

    sns.histplot(word_counts, ax=ax2)

    ax2.set_title(f"Word Count Distribution — {column}")
    ax2.set_xlabel("Word Count")
    ax2.set_ylabel("Frequency")

    result["word_count_hist"] = fig2

    result["top_values"] = series.value_counts().head(top_n)

    return result


def plot_numeric_relationship(df, x_column, y_column):

    """
    Builds a scatter plot (with regression trend line) between
    two numeric columns and computes their correlation.

    Returns a dict with keys 'scatter', 'correlation'
    (a float or None), and 'warnings'.
    """

    warnings_list = []

    result = {
        "scatter": None,
        "correlation": None,
        "warnings": warnings_list,
    }

    plot_df = pd.DataFrame({
        x_column: _get_numeric_series(df, x_column),
        y_column: _get_numeric_series(df, y_column),
    }).dropna()

    if plot_df.shape[0] < 2:

        warnings_list.append(
            "There are not enough valid numeric values to "
            "generate this visualization."
        )

        return result

    result["correlation"] = float(
        plot_df[x_column].corr(plot_df[y_column])
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.regplot(
        data=plot_df,
        x=x_column,
        y=y_column,
        ax=ax,
        scatter_kws={"alpha": 0.6},
        line_kws={"color": "red"}
    )

    ax.set_title(f"{x_column} vs {y_column}")
    ax.set_xlabel(x_column)
    ax.set_ylabel(y_column)

    result["scatter"] = fig

    return result


def plot_categorical_numeric_relationship(
    df, cat_column, num_column, top_n=10
):

    """
    Builds a box plot, violin plot (when there aren't too many
    categories), and a bar chart of average values, for a
    numeric column grouped by a categorical column.

    Returns a dict with keys 'box', 'violin', 'bar_mean', and
    'warnings'.
    """

    warnings_list = []

    result = {
        "box": None,
        "violin": None,
        "bar_mean": None,
        "warnings": warnings_list,
    }

    plot_df = pd.DataFrame({
        cat_column: df[cat_column].astype(str),
        num_column: _get_numeric_series(df, num_column),
    }).dropna()

    if plot_df.empty:

        warnings_list.append(
            "There are not enough valid values to generate "
            "this visualization."
        )

        return result

    total_categories = plot_df[cat_column].nunique()

    top_categories = (
        plot_df[cat_column]
        .value_counts()
        .head(top_n)
        .index
    )

    filtered = plot_df[
        plot_df[cat_column].isin(top_categories)
    ]

    if total_categories > top_n:

        warnings_list.append(
            f"This column contains {total_categories} "
            f"categories. Showing only the top {top_n} by "
            "frequency."
        )

    order = (
        filtered
        .groupby(cat_column)[num_column]
        .median()
        .sort_values(ascending=False)
        .index
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.boxplot(
        data=filtered, x=cat_column, y=num_column,
        order=order, ax=ax
    )

    ax.set_title(f"{num_column} Distribution by {cat_column}")

    ax.tick_params(axis="x", rotation=45)

    result["box"] = fig

    if len(order) <= 10:

        fig2, ax2 = plt.subplots(figsize=(9, 5))

        sns.violinplot(
            data=filtered, x=cat_column, y=num_column,
            order=order, ax=ax2
        )

        ax2.set_title(
            f"{num_column} Distribution by {cat_column} "
            "(Violin)"
        )

        ax2.tick_params(axis="x", rotation=45)

        result["violin"] = fig2

    means = (
        filtered
        .groupby(cat_column)[num_column]
        .mean()
        .sort_values(ascending=False)
    )

    fig3, ax3 = plt.subplots(figsize=(9, 5))

    means.plot(kind="bar", ax=ax3)

    ax3.set_title(f"Average {num_column} by {cat_column}")
    ax3.set_xlabel(cat_column)
    ax3.set_ylabel(f"Average {num_column}")

    ax3.tick_params(axis="x", rotation=45)

    result["bar_mean"] = fig3

    return result


def plot_categorical_categorical_relationship(
    df, col_1, col_2, top_n=10
):

    """
    Builds a cross-tabulation heatmap between two categorical
    columns, limited to each column's most frequent categories.

    Returns a dict with keys 'heatmap' and 'warnings'.
    """

    warnings_list = []

    result = {"heatmap": None, "warnings": warnings_list}

    series_1 = df[col_1].dropna().astype(str)
    series_2 = df[col_2].dropna().astype(str)

    if series_1.empty or series_2.empty:

        warnings_list.append(
            "There are not enough valid values to generate "
            "this visualization."
        )

        return result

    top_1 = series_1.value_counts().head(top_n).index
    top_2 = series_2.value_counts().head(top_n).index

    filtered = df[
        df[col_1].astype(str).isin(top_1)
        & df[col_2].astype(str).isin(top_2)
    ]

    if (
        df[col_1].nunique() > top_n
        or df[col_2].nunique() > top_n
    ):

        warnings_list.append(
            f"Showing only the top {top_n} most frequent "
            "categories per column."
        )

    cross_tab = pd.crosstab(
        filtered[col_1].astype(str),
        filtered[col_2].astype(str)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.heatmap(
        cross_tab, annot=True, fmt="d", cmap="Blues", ax=ax
    )

    ax.set_title(f"{col_1} vs {col_2}")

    result["heatmap"] = fig

    return result


# ============================================================
# TARGET COLUMN & PROBLEM TYPE DETECTION
#
# Pipeline (recommendation only - nothing here modifies data):
#   detect_target_column()  -> ranks every column with
#                              calculate_target_score() and
#                              picks the most likely target.
#   analyze_target_column() -> profiles whichever column is
#                              the final target (auto or manual).
#   detect_problem_type()   -> Classification vs Regression.
#   generate_target_explanation() -> plain-language reason.
#
# All functions are pure (no Streamlit calls) so they can be
# reused later by an AutoML / model-training module.
# ============================================================

# Names that strongly suggest "this is what we predict".
_STRONG_TARGET_KEYWORDS = {
    "target", "label", "labels", "class", "outcome", "output",
    "diagnosis", "churn", "survived", "survival", "response",
    "species", "sentiment", "fraud", "approved", "approval",
    "attrition", "default", "dependent",
}

# Names that are often, but less reliably, prediction targets.
_MEDIUM_TARGET_KEYWORDS = {
    "price", "salary", "sales", "revenue", "profit", "cost",
    "status", "result", "results", "grade", "rating", "score",
    "purchased", "purchase", "quality", "converted", "readmitted",
    "cancelled", "canceled", "wage", "charges",
}

# Name tokens that indicate an identifier / row index.
_ID_NAME_TOKENS = {
    "id", "ids", "uuid", "guid", "sno", "idx", "serial",
    "srno", "rowid",
}


def _name_tokens(column_name):

    """
    Splits a column name into lowercase word tokens, handling
    snake_case, spaces, dots and camelCase
    (e.g. 'LoanStatus' -> ['loan', 'status']).
    """

    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(column_name))

    return re.findall(r"[a-z0-9]+", text.lower())


def _is_id_like_column(series, column_name):

    """
    Detects identifier/index columns from the column name and
    (for reasonably large data) from the values themselves.

    Returns (is_id_like, reason_or_None).
    """

    tokens = _name_tokens(column_name)

    if tokens:

        if tokens[0] == "unnamed":
            return True, "unnamed index column"

        if any(token in _ID_NAME_TOKENS for token in tokens):
            return True, f"name '{column_name}' looks like an ID"

        if tokens == ["index"]:
            return True, "name looks like a row index"

        if tokens[-2:] in (
            ["s", "no"], ["sr", "no"],
            ["serial", "no"], ["row", "no"]
        ):
            return True, f"name '{column_name}' looks like a serial number"

    values = series.dropna()

    # Value-based checks need enough rows to be meaningful.
    if len(values) < 20:
        return False, None

    unique_ratio = values.nunique() / len(values)

    if (
        pd.api.types.is_numeric_dtype(values)
        and not pd.api.types.is_bool_dtype(values)
        and unique_ratio >= 0.99
        and (values == values.round()).all()
    ):

        steps = np.diff(np.sort(values.unique()))

        if len(steps) > 0 and (steps == 1).all():
            return True, "values are a consecutive 1, 2, 3... sequence"

    if (
        not pd.api.types.is_numeric_dtype(values)
        and unique_ratio >= 0.95
    ):
        return True, "almost every value is unique (identifier-like)"

    return False, None


def _target_numeric_values(series):

    """
    Returns (numeric_values, stored_as_text). numeric_values is
    a non-null, finite numeric Series, or None when the column
    isn't numeric. Columns stored as numeric text ("12", "3.5")
    count as numeric when at least 95% of values convert.
    """

    if (
        pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_datetime64_any_dtype(series)
    ):
        return None, False

    non_null = series.dropna()

    if non_null.empty:
        return None, False

    if pd.api.types.is_numeric_dtype(series):

        values = non_null.replace([np.inf, -np.inf], np.nan).dropna()

        return (values if not values.empty else None), False

    try:
        converted = pd.to_numeric(non_null, errors="coerce")
    except (TypeError, ValueError):
        return None, False

    if converted.notnull().mean() >= 0.95:

        values = converted.dropna().replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        return (values if not values.empty else None), True

    return None, False


def _hashable_series(series):

    """
    Returns the series unchanged, or its string form when it
    holds unhashable values (e.g. lists/dicts from JSON), so
    nunique()/value_counts() can't crash target detection.
    """

    try:
        series.nunique()
        return series
    except TypeError:
        return series.astype(str)


def _class_limit(non_null_count):

    """
    Adaptive upper bound on how many distinct values a numeric
    column may have and still be considered class labels. It
    grows slowly with dataset size (sqrt scaling) and is capped
    at 20, instead of using one fixed threshold for all data.
    """

    return int(min(20, max(5, round(np.sqrt(non_null_count) / 2))))


def calculate_target_score(df, column, text_columns=None, is_last=False):

    """
    Scores how likely `column` is to be the target/output.
    Combines name keywords, data type, cardinality, missing
    values, ID-likeness and position into one number.

    Returns a dict with the column's profile, its total
    'score', and 'reasons' / 'cautions' (human-readable
    strings for positive / negative signals).
    """

    series = _hashable_series(df[column])

    n_rows = len(df)
    non_null = int(series.notnull().sum())
    unique = int(series.nunique(dropna=True))

    unique_pct = (unique / non_null * 100) if non_null else 0.0
    missing_pct = ((n_rows - non_null) / n_rows * 100) if n_rows else 0.0

    tokens = _name_tokens(column)

    is_id, id_reason = _is_id_like_column(series, column)
    is_boolean = _is_boolean_like_column(series)
    numeric_values, _ = _target_numeric_values(series)

    # Work out a simple "kind" for the column.
    if is_boolean:
        kind = "boolean"
    elif pd.api.types.is_datetime64_any_dtype(series) or (
        numeric_values is None
        and not pd.api.types.is_numeric_dtype(series)
        and _looks_like_datetime_strings(series, column)
    ):
        kind = "datetime"
    elif numeric_values is not None:
        kind = "numeric"
    elif text_columns is not None and column in text_columns:
        kind = "text"
    else:
        kind = "categorical"

    points = []

    # ---- Identifier / constant columns are never targets ----
    if is_id:
        points.append((-100, f"Looks like an ID/index ({id_reason})"))

    if unique <= 1:
        points.append((-100, "Contains a single constant value"))

    # ---- Column-name keywords ----
    strong_hits = [t for t in tokens if t in _STRONG_TARGET_KEYWORDS]
    medium_hits = [t for t in tokens if t in _MEDIUM_TARGET_KEYWORDS]

    if strong_hits or tokens == ["y"]:

        hit = strong_hits[0] if strong_hits else "y"

        points.append((
            45,
            f"Column name contains the target-like keyword '{hit}'"
        ))

    elif medium_hits:

        points.append((
            30,
            "Column name indicates a possible prediction target "
            f"('{medium_hits[0]}')"
        ))

    # ---- Data type / cardinality suitability ----
    if kind == "boolean":

        points.append((18, "Binary (two-value) column"))

    elif kind == "categorical":

        if unique == 2:
            points.append((18, "Categorical with 2 classes"))
        elif 3 <= unique <= 10:
            points.append((15, f"Categorical with {unique} classes"))
        elif 11 <= unique <= 20:
            points.append((8, f"Categorical with {unique} classes"))
        elif unique > 50:
            points.append((
                -25,
                f"Too many distinct categories ({unique:,}) for a "
                "typical target"
            ))

        if non_null >= 20 and unique_pct > 90:
            points.append((-30, "Almost every value is unique"))

    elif kind == "numeric":

        if _is_year_like_column(series, column):
            points.append((
                -15, "Looks like a calendar year (usually a feature)"
            ))
        else:
            points.append((12, "Numeric column suitable for prediction"))

    elif kind == "text":

        points.append((-40, "Free-text column"))

    elif kind == "datetime":

        points.append((-40, "Date/time column"))

    # ---- Missing values ----
    if missing_pct > 50:
        points.append((-40, f"{missing_pct:.0f}% of values are missing"))
    elif missing_pct > 20:
        points.append((-20, f"{missing_pct:.0f}% of values are missing"))
    elif missing_pct > 5:
        points.append((-8, f"{missing_pct:.0f}% of values are missing"))
    elif missing_pct > 0:
        points.append((-missing_pct * 0.5, f"{missing_pct:.1f}% missing values"))

    # ---- Position (weak signal) ----
    if is_last:
        points.append((8, "Last column (targets are often placed last)"))

    score = float(sum(value for value, _ in points))

    return {
        "column": column,
        "data_type": str(series.dtype),
        "kind": kind,
        "unique": unique,
        "unique_pct": unique_pct,
        "missing_pct": missing_pct,
        "is_id": is_id,
        "has_keyword": bool(strong_hits or medium_hits or tokens == ["y"]),
        "is_categorical": kind in ("categorical", "boolean"),
        "is_numeric": kind == "numeric",
        "score": score,
        "reasons": [text for value, text in points if value > 0],
        "cautions": [text for value, text in points if value < 0],
    }


def detect_target_column(df):

    """
    Ranks every column by likelihood of being the target.

    Returns a dict:
      target_column - best candidate (or None on error)
      confidence    - 'High' / 'Medium' / 'Low'
      score         - the winning score
      reasons       - why it was chosen (list of strings)
      cautions      - concerns about the choice (list of strings)
      ranking       - DataFrame of all columns, best first
      error         - message when detection isn't possible

    Confidence reflects both the winner's score and how far it
    is ahead of the runner-up. It is a recommendation, never a
    guarantee - the UI always lets the user override it.
    """

    result = {
        "target_column": None,
        "confidence": "Low",
        "score": 0.0,
        "reasons": [],
        "cautions": [],
        "ranking": pd.DataFrame(),
        "error": None,
    }

    if df is None or df.shape[1] == 0:
        result["error"] = "The dataset has no columns."
        return result

    if len(df) == 0:
        result["error"] = "The dataset has no rows."
        return result

    text_columns = detect_text_columns(df)
    last_column = df.columns[-1]

    candidates = [
        calculate_target_score(
            df, column, text_columns, is_last=(column == last_column)
        )
        for column in df.columns
    ]

    # Best score first; on ties prefer the later column.
    order = sorted(
        range(len(candidates)),
        key=lambda i: (-candidates[i]["score"], -i)
    )

    ranked = [candidates[i] for i in order]

    best = ranked[0]

    second_score = ranked[1]["score"] if len(ranked) > 1 else None
    gap = (best["score"] - second_score) if second_score is not None else 0

    if second_score is None or best["score"] < 25:
        confidence = "Low"
    elif best["score"] >= 45 and gap >= 15:
        confidence = "High"
    elif gap >= 5:
        confidence = "Medium"
    else:
        confidence = "Low"

    reasons = list(best["reasons"])

    if not best["is_id"]:
        reasons.append("Does not appear to be an ID column")

    cautions = list(best["cautions"])

    if len(df.columns) == 1:
        cautions.append(
            "Only one column exists, so there are no feature "
            "columns left to predict from."
        )

    if not best["has_keyword"]:
        cautions.append(
            "No target-like keyword in the column name - please "
            "verify this choice."
        )

    result.update({
        "target_column": best["column"],
        "confidence": confidence,
        "score": best["score"],
        "reasons": reasons,
        "cautions": cautions,
        "ranking": pd.DataFrame({
            "Column": [c["column"] for c in ranked],
            "Score": [round(c["score"], 1) for c in ranked],
            "Type": [c["kind"] for c in ranked],
            "Unique": [c["unique"] for c in ranked],
            "Missing %": [round(c["missing_pct"], 1) for c in ranked],
            "Looks like ID": [c["is_id"] for c in ranked],
        }),
    })

    return result


def analyze_target_column(df, target_column):

    """
    Profiles the chosen target column: data type, kind,
    cardinality, missing values, ID-likeness, and class counts.

    'unique_ratio' is unique values divided by NON-MISSING
    values, so missing rows don't distort it.
    """

    series = _hashable_series(df[target_column])

    n_rows = len(df)
    missing = int(series.isnull().sum())
    non_null = n_rows - missing
    unique = int(series.nunique(dropna=True))

    is_boolean = _is_boolean_like_column(series)
    numeric_values, stored_as_text = _target_numeric_values(series)

    is_datetime = (
        pd.api.types.is_datetime64_any_dtype(series)
        or (
            numeric_values is None
            and not is_boolean
            and not pd.api.types.is_numeric_dtype(series)
            and _looks_like_datetime_strings(series, target_column)
        )
    )

    if is_boolean:
        kind = "Boolean"
    elif is_datetime:
        kind = "Datetime"
    elif numeric_values is not None:
        kind = "Numeric"
    else:
        kind = "Categorical"

    integer_valued = bool(
        numeric_values is not None
        and (numeric_values == numeric_values.round()).all()
    )

    value_set = None

    if numeric_values is not None and unique <= 5:
        value_set = set(numeric_values.unique().tolist())

    is_id, id_reason = _is_id_like_column(series, target_column)

    # Class counts are cheap and useful whenever the column has
    # a manageable number of distinct values.
    class_counts = None
    min_class_count = None
    max_class_pct = None

    if 0 < unique <= 50 and non_null > 0:

        counts = series.dropna().value_counts()

        min_class_count = int(counts.min())
        max_class_pct = float(counts.max() / non_null * 100)

        class_counts = pd.DataFrame({
            "Class": counts.index.astype(str),
            "Count": counts.values,
            "Percent": (counts.values / non_null * 100).round(2),
        }).head(10)

    return {
        "target_column": target_column,
        "data_type": str(series.dtype),
        "kind": kind,
        "rows": n_rows,
        "non_null": non_null,
        "missing": missing,
        "missing_pct": (missing / n_rows * 100) if n_rows else 0.0,
        "unique": unique,
        "unique_ratio": (unique / non_null) if non_null else 0.0,
        "is_numeric": kind == "Numeric",
        "is_boolean": is_boolean,
        "is_datetime": kind == "Datetime",
        "integer_valued": integer_valued,
        "stored_as_text": stored_as_text,
        "value_set": value_set,
        "is_id_like": is_id,
        "id_reason": id_reason,
        "class_counts": class_counts,
        "min_class_count": min_class_count,
        "max_class_pct": max_class_pct,
    }


def detect_problem_type(df, target_column, analysis=None):

    """
    Decides Classification vs Regression for the target using
    dtype, cardinality, unique-value ratio and whether numeric
    values look like continuous measurements or class labels.

    Returns a dict with 'problem_type' ('Classification',
    'Regression' or 'Undetermined'), 'confidence', 'case'
    (an internal key used to pick the explanation text), and
    'warnings' (things to fix before model training).
    """

    if analysis is None:
        analysis = analyze_target_column(df, target_column)

    a = analysis

    warnings_list = []

    def finish(problem_type, confidence, case):

        # An ID-like column is rarely a sensible target, so never
        # report high confidence for one.
        if a["is_id_like"] and problem_type != "Undetermined":
            confidence = "Low"

        # Very small samples make any automatic guess unreliable.
        if 0 < a["non_null"] < 10 and problem_type != "Undetermined":

            confidence = "Low"

            warnings_list.append(
                f"Only {a['non_null']} non-missing rows - the "
                "detected problem type may be unreliable."
            )

        return {
            "problem_type": problem_type,
            "confidence": confidence,
            "case": case,
            "warnings": warnings_list,
        }

    if a["missing"] > 0:

        warnings_list.append(
            f"The target contains {a['missing']:,} missing values "
            f"({a['missing_pct']:.2f}%). They may need to be handled "
            "before model training."
        )

    if a["is_id_like"]:

        warnings_list.append(
            f"This column looks like an ID/index ({a['id_reason']}) "
            "and is not normally a good prediction target."
        )

    if a["non_null"] == 0:
        return finish("Undetermined", "Low", "all_missing")

    if a["unique"] <= 1:
        return finish("Undetermined", "Low", "constant")

    if a["is_datetime"]:
        return finish("Undetermined", "Low", "datetime")

    unique = a["unique"]
    ratio = a["unique_ratio"]
    limit = _class_limit(a["non_null"])

    # ---- Boolean / binary label sets ----
    is_binary_numeric = (
        a["is_numeric"]
        and unique == 2
        and a["value_set"] in ({0, 1}, {-1, 1}, {1, 2})
    )

    if a["is_boolean"] or is_binary_numeric:

        _add_class_warnings(a, warnings_list)

        return finish("Classification", "High", "binary")

    # ---- Text / categorical targets ----
    if a["kind"] == "Categorical":

        if unique > 50 or ratio > 0.5:

            warnings_list.append(
                f"This column has {unique:,} distinct categories, "
                "which is unusually many for a classification "
                "target. It may be free text or an identifier."
            )

            confidence = "Low"

        elif unique <= 10:
            confidence = "High"

        else:
            confidence = "Medium"

        _add_class_warnings(a, warnings_list)

        return finish("Classification", confidence, "categorical")

    # ---- Numeric targets ----
    if a["integer_valued"] and unique <= limit and ratio <= 0.2:

        confidence = "High" if unique <= 5 and ratio <= 0.1 else "Medium"

        if confidence == "Medium":

            warnings_list.append(
                "This numeric column has few whole-number values. "
                "If it is a count or ordinal quantity rather than "
                "class labels, choose Regression manually."
            )

        _add_class_warnings(a, warnings_list)

        return finish("Classification", confidence, "numeric_labels")

    if not a["integer_valued"] and unique <= limit:

        return finish("Regression", "Medium", "numeric_few_decimals")

    if unique > max(limit, 20) and ratio >= 0.05:
        return finish("Regression", "High", "numeric_continuous")

    return finish("Regression", "Medium", "numeric_continuous")


def _add_class_warnings(analysis, warnings_list):

    """Adds class-imbalance / rare-class warnings for classification."""

    min_count = analysis["min_class_count"]

    if min_count is None:
        return

    if min_count < 2:

        warnings_list.append(
            "Some classes have only 1 sample, which can break "
            "train/test splitting. Consider merging or removing them."
        )

    elif (
        analysis["unique"] <= 20
        and analysis["max_class_pct"] is not None
        and analysis["max_class_pct"] >= 90
    ):

        warnings_list.append(
            f"The target is highly imbalanced (the largest class is "
            f"{analysis['max_class_pct']:.1f}% of the data)."
        )


def generate_target_explanation(
    df, target_column, problem_type, analysis=None, problem=None
):

    """
    Builds a short, human-readable explanation of why the
    target was classified as Classification or Regression.
    """

    if analysis is None:
        analysis = analyze_target_column(df, target_column)

    if problem is None:
        problem = detect_problem_type(df, target_column, analysis)

    a = analysis
    name = f"`{target_column}`"
    case = problem["case"]

    class_labels = ""

    if a["class_counts"] is not None:

        labels = a["class_counts"]["Class"].tolist()[:6]

        class_labels = ", ".join(f"`{label}`" for label in labels)

        if a["unique"] > len(labels):
            class_labels += ", ..."

    if case == "all_missing":
        return f"The target column {name} contains only missing values, so no problem type can be determined."

    if case == "constant":
        return f"The target column {name} contains a single constant value, so there is nothing to predict."

    if case == "datetime":
        return f"The target column {name} holds dates/times, which is not a typical classification or regression target."

    if case == "binary":
        return (
            f"The target column {name} has exactly two possible values "
            f"({class_labels}). Two-class targets represent discrete "
            "outcomes, so this dataset is treated as a Classification "
            "problem."
        )

    if case == "categorical":

        if a["unique"] > 50 or a["unique_ratio"] > 0.5:
            return (
                f"The target column {name} is non-numeric, so it is "
                "treated as Classification. However it has "
                f"{a['unique']:,} distinct values, which is unusually "
                "many for class labels - please double-check the choice."
            )

        return (
            f"The target column {name} contains a small number of "
            f"discrete categories ({class_labels}). Therefore, this "
            "dataset is treated as a Classification problem."
        )

    if case == "numeric_labels":
        return (
            f"The target column {name} is numeric but contains only "
            f"{a['unique']} distinct whole-number values ({class_labels}) "
            f"repeated across {a['non_null']:,} rows. These values behave "
            "like class labels, so the dataset is treated as a "
            "Classification problem."
        )

    if case == "numeric_few_decimals":
        return (
            f"The target column {name} is numeric with decimal values "
            f"({a['unique']} distinct values). Decimal measurements "
            "usually represent a continuous quantity, so the dataset "
            "is treated as a Regression problem."
        )

    return (
        f"The target column {name} is numeric and contains "
        f"{'a relatively large number of' if problem['confidence'] == 'High' else 'a fair number of'} "
        f"unique values ({a['unique']:,} distinct values across "
        f"{a['non_null']:,} rows, unique ratio {a['unique_ratio'] * 100:.2f}%). "
        "This indicates that the target represents a continuous "
        "numerical value, so the dataset is treated as a Regression "
        "problem."
    )


def format_target_summary(analysis, problem):

    """Formats the aligned plain-text analysis summary."""

    a = analysis

    rows = [
        ("Target Column", str(a["target_column"])),
        ("Target Data Type", a["kind"]),
        ("Unique Values", f"{a['unique']:,}"),
    ]

    if problem["problem_type"] == "Classification" and a["class_counts"] is not None:

        classes = ", ".join(a["class_counts"]["Class"].tolist()[:6])

        if a["unique"] > 6:
            classes += ", ..."

        rows.append(("Classes", classes))

    rows += [
        ("Missing Values", f"{a['missing']:,} ({a['missing_pct']:.2f}%)"),
        ("Unique Ratio", f"{a['unique_ratio'] * 100:.2f}%"),
        ("Problem Type", problem["problem_type"]),
        ("Confidence", problem["confidence"]),
    ]

    return "\n".join(f"{label:<20} : {value}" for label, value in rows)


# ============================================================
# TITLE
# ============================================================

st.title(" Automated Data Cleaning & EDA System")

st.write(
    "Upload a dataset and automatically perform data "
    "cleaning and exploratory data analysis."
)

st.info(
    "This version is designed for general tabular datasets "
    "(CSV, Excel, or JSON)."
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header(" Dataset")

    uploaded_file = st.file_uploader(
        "Upload your CSV, Excel, or JSON file",
        type=["csv", "xlsx", "json"]
    )

    if st.button(
        " Reset Application",
        width="stretch"
    ):

        st.session_state.df = None
        st.session_state.original_df = None
        st.session_state.file_name = None

        reset_cleaning_state()

        st.rerun()


# ============================================================
# FILE READING HELPERS (CSV / XLSX / JSON, WITH ENCODING FALLBACK)
# ============================================================

def read_uploaded_csv(file):

    """
    Reads an uploaded CSV, trying common encodings in order.
    Returns (dataframe, note). Falls back to latin-1 last,
    since it can decode any byte sequence.
    """

    encodings_to_try = [
        "utf-8", "utf-8-sig", "cp1252", "latin-1"
    ]

    last_error = None

    for encoding in encodings_to_try:

        try:

            file.seek(0)

            dataframe = pd.read_csv(file, encoding=encoding)

            note = None

            if encoding != "utf-8":

                note = (
                    f"This file wasn't UTF-8 encoded, so it was "
                    f"read using **{encoding}** instead. "
                    "Double-check any special characters (accents, "
                    "symbols) look right."
                )

            return dataframe, note

        except UnicodeDecodeError as e:

            last_error = e
            continue

    file.seek(0)

    raise last_error


def read_uploaded_excel(file):

    """
    Reads an uploaded Excel (.xlsx) file. If the workbook has
    more than one sheet, only the first sheet is loaded and a
    note is returned so the user knows.
    """

    file.seek(0)

    excel_file = pd.ExcelFile(file, engine="openpyxl")

    sheet_names = excel_file.sheet_names

    dataframe = excel_file.parse(sheet_names[0])

    note = None

    if len(sheet_names) > 1:

        note = (
            f"This workbook has {len(sheet_names)} sheets — "
            f"only the first sheet, **'{sheet_names[0]}'**, "
            "was loaded."
        )

    return dataframe, note


def read_uploaded_json(file):

    """
    Reads an uploaded JSON file. Tries standard JSON first
    (a list of records or a dict of columns), then falls back
    to JSON Lines (one record per line).
    """

    try:

        file.seek(0)

        dataframe = pd.read_json(file)

        return dataframe, None

    except ValueError:

        file.seek(0)

        dataframe = pd.read_json(file, lines=True)

        return dataframe, None


def read_uploaded_file(file):

    """
    Dispatches to the right reader based on file extension.
    Returns (dataframe, note) where note is an optional
    string with something the user should know, or None.
    """

    file_extension = file.name.rsplit(".", 1)[-1].lower()

    if file_extension == "csv":
        return read_uploaded_csv(file)

    elif file_extension == "xlsx":
        return read_uploaded_excel(file)

    elif file_extension == "json":
        return read_uploaded_json(file)

    else:
        raise ValueError(
            f"Unsupported file type: .{file_extension}"
        )


# ============================================================
# LOAD DATASET
# ============================================================

# Fixed-position slot for one-off upload messages.
# These messages only exist on the single run that loads a new file.
# If they were rendered directly, they would push everything below
# them (including the tab bar) down by one element on that run and
# remove that offset on the next run. Streamlit identifies the tab
# bar by its position, so that shift makes it re-mount and fall back
# to the first tab ("Dataset") on the first click after an upload.
# st.empty() always occupies exactly one slot, with or without a
# message inside, so the tab bar keeps the same position on every
# rerun and the active tab is preserved.
upload_status = st.empty()

if uploaded_file is not None:

    # Load only when a new file is uploaded
    if (
        st.session_state.file_name
        != uploaded_file.name
    ):

        try:

            uploaded_df, note = read_uploaded_file(
                uploaded_file
            )

            if uploaded_df.empty:

                upload_status.error(
                    "The uploaded dataset is empty."
                )

            elif uploaded_df.shape[1] == 0:

                upload_status.error(
                    "The dataset has no columns."
                )

            else:

                st.session_state.df = (
                    uploaded_df.copy()
                )

                st.session_state.original_df = (
                    uploaded_df.copy()
                )

                st.session_state.file_name = (
                    uploaded_file.name
                )

                reset_cleaning_state()

                with upload_status.container():

                    st.success(
                        "Dataset uploaded successfully!"
                    )

                    if note:

                        st.info(note)

        except Exception as e:

            upload_status.error(
                f"Could not read the file: {e}"
            )


# ============================================================
# MAIN APPLICATION
# ============================================================

if st.session_state.df is not None:

    df = st.session_state.df

    # --------------------------------------------------------
    # DATASET SUMMARY
    # --------------------------------------------------------

    st.subheader(" Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Rows",
            df.shape[0]
        )

    with col2:
        st.metric(
            "Columns",
            df.shape[1]
        )

    with col3:
        st.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

    with col4:
        st.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

    st.divider()

    # ========================================================
    # TABS
    # ========================================================

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            " Dataset",
            " Edit & Clean",
            " Exploratory Data Analysis",
            " Target & Modeling",
        ]
    )

    # ========================================================
    # TAB 1 - DATA
    # ========================================================

    with tab1:

        st.header("Dataset")

        st.write(
            f"**File:** {st.session_state.file_name}"
        )

        st.subheader("Data Preview")

        st.dataframe(
            df,
            width="stretch",
            height=400
        )

        st.subheader("Column Information")

        info_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Data Type": [
                    str(dtype)
                    for dtype in df.dtypes
                ],
                "Missing Values": [
                    int(df[col].isnull().sum())
                    for col in df.columns
                ],
                "Unique Values": [
                    int(df[col].nunique())
                    for col in df.columns
                ]
            }
        )

        st.dataframe(
            info_df,
            width="stretch",
            hide_index=True
        )

        st.subheader("Statistical Summary")

        st.dataframe(
            df.describe(
                include="all"
            ).transpose(),
            width="stretch"
        )


    # ========================================================
    # TAB 2 - EDIT AND CLEAN
    # ========================================================

    with tab2:

        st.header("Edit & Clean Dataset")

        st.write(
            "You decide which changes should be made to "
            "your dataset."
        )

        # ----------------------------------------------------
        # EDIT CELLS
        # ----------------------------------------------------

        st.subheader(" Edit Data")

        edited_df = st.data_editor(
            df,
            width="stretch",
            num_rows="dynamic",
            key="data_editor"
        )

        if st.button(
            " Apply Cell/Row Edits",
            width="stretch"
        ):

            st.session_state.df = edited_df.copy()

            reset_cleaning_state()

            st.success(
                "Your changes have been applied."
            )

            st.rerun()


        st.divider()

        # ----------------------------------------------------
        # DELETE COLUMNS
        # ----------------------------------------------------

        st.subheader(" Delete Columns")

        columns_to_delete = st.multiselect(
            "Select columns to delete",
            options=df.columns.tolist()
        )

        if st.button(
            "Delete Selected Columns",
            width="stretch"
        ):

            if not columns_to_delete:

                st.warning(
                    "Please select at least one column."
                )

            else:

                new_df = df.drop(
                    columns=columns_to_delete
                )

                if new_df.shape[1] == 0:

                    st.error(
                        "You cannot delete all columns."
                    )

                else:

                    st.session_state.df = new_df

                    reset_cleaning_state()

                    st.success(
                        "Selected columns deleted."
                    )

                    st.rerun()


        st.divider()

        # ----------------------------------------------------
        # DELETE ROWS
        # ----------------------------------------------------

        st.subheader(" Delete Rows")

        st.write(
            "Enter row numbers separated by commas."
        )

        row_input = st.text_input(
            "Example: 0, 2, 5"
        )

        if st.button(
            "Delete Selected Rows",
            width="stretch"
        ):

            if not row_input.strip():

                st.warning(
                    "Please enter row numbers."
                )

            else:

                try:

                    row_numbers = [
                        int(x.strip())
                        for x in row_input.split(",")
                    ]

                    valid_rows = [
                        x for x in row_numbers
                        if 0 <= x < len(df)
                    ]

                    if not valid_rows:

                        st.warning(
                            "No valid row numbers found."
                        )

                    else:

                        new_df = df.drop(
                            index=valid_rows
                        ).reset_index(drop=True)

                        st.session_state.df = new_df

                        reset_cleaning_state()

                        st.success(
                            f"{len(valid_rows)} row(s) deleted."
                        )

                        st.rerun()

                except ValueError:

                    st.error(
                        "Enter row numbers like: 0, 2, 5"
                    )


        st.divider()

        # ----------------------------------------------------
        # RENAME COLUMNS
        # ----------------------------------------------------

        st.subheader(" Rename Column")

        selected_column = st.selectbox(
            "Select column",
            df.columns
        )

        new_column_name = st.text_input(
            "New column name"
        )

        if st.button(
            "Rename Column",
            width="stretch"
        ):

            if not new_column_name.strip():

                st.warning(
                    "Please enter a new name."
                )

            elif (
                new_column_name
                in df.columns
                and new_column_name
                != selected_column
            ):

                st.error(
                    "A column with that name already exists."
                )

            else:

                new_df = df.copy()

                new_df = new_df.rename(
                    columns={
                        selected_column:
                        new_column_name.strip()
                    }
                )

                st.session_state.df = new_df

                reset_cleaning_state()

                st.success(
                    "Column renamed successfully."
                )

                st.rerun()


        st.divider()

        # ----------------------------------------------------
        # ADD COLUMN
        # ----------------------------------------------------

        st.subheader("Add Column")

        st.write(
            "Add a new column to the dataset — either a blank "
            "column with a default value, or a column "
            "calculated from existing columns."
        )

        with st.expander("Available columns"):

            column_types = pd.DataFrame({
                "Column": df.columns,
                "Data Type": [
                    "Numerical"
                    if pd.api.types.is_numeric_dtype(df[col])
                    else "Non-numerical"
                    for col in df.columns
                ],
            })

            st.dataframe(
                column_types,
                width="stretch",
                hide_index=True
            )

        add_column_type = st.radio(
            "Choose column type",
            ["New Column", "Calculated Column"],
            horizontal=True,
            key="add_column_type"
        )

        # --------------------------------------------------
        # METHOD A: NEW / BLANK COLUMN
        # --------------------------------------------------

        if add_column_type == "New Column":

            st.caption(
                "Create a column filled with the same default "
                "value in every row."
            )

            new_blank_col_name = st.text_input(
                "New column name",
                placeholder="Status",
                key="new_blank_col_name"
            )

            blank_value_type = st.selectbox(
                "Default value type",
                ["Text", "Number", "Boolean"],
                key="new_blank_value_type"
            )

            if blank_value_type == "Text":

                blank_default_value = st.text_input(
                    "Default value",
                    placeholder="Pending",
                    key="new_blank_value_text"
                )

            elif blank_value_type == "Number":

                blank_default_value = st.number_input(
                    "Default value",
                    value=0.0,
                    key="new_blank_value_number"
                )

            else:

                blank_default_value = st.selectbox(
                    "Default value",
                    [True, False],
                    key="new_blank_value_bool"
                )

            if st.button(
                "Add Column",
                width="stretch",
                key="add_blank_column_button"
            ):

                new_df, add_warnings, add_error = (
                    add_blank_column(
                        df, new_blank_col_name, blank_value_type,
                        blank_default_value
                    )
                )

                if add_error:

                    st.error(add_error)

                else:

                    created_column_name = (
                        new_blank_col_name.strip()
                    )

                    st.session_state.df = new_df

                    reset_cleaning_state()

                    st.session_state.calc_col_result = {
                        "mode": "New Column",
                        "column": created_column_name,
                        "description": (
                            f"default value = "
                            f"{blank_default_value}"
                        ),
                        "warnings": add_warnings,
                        "preview": new_df[
                            [created_column_name]
                        ].head(5).to_dict(orient="split"),
                    }

                    st.rerun()

        # --------------------------------------------------
        # METHOD B: CALCULATED COLUMN
        # --------------------------------------------------

        else:

            formula_mode = st.radio(
                "Formula mode",
                ["Formula Builder", "Advanced Formula"],
                horizontal=True,
                key="calc_formula_mode"
            )

            # ----------------------------------------------
            # FORMULA BUILDER (guided, no typing required)
            # ----------------------------------------------

            if formula_mode == "Formula Builder":

                st.caption(
                    "Pick two operands (a column or a fixed "
                    "number) and an operator — no formula "
                    "typing required."
                )

                builder_col_name = st.text_input(
                    "New column name",
                    placeholder="Total Sales",
                    key="builder_col_name"
                )

                operand_col_1, operand_col_2, operand_col_3 = (
                    st.columns([2, 1, 2])
                )

                with operand_col_1:

                    left_kind = st.selectbox(
                        "First operand",
                        ["Column", "Constant"],
                        key="builder_left_kind"
                    )

                    if left_kind == "Column":

                        left_raw_value = st.selectbox(
                            "Value",
                            df.columns,
                            key="builder_left_column"
                        )

                    else:

                        left_raw_value = st.number_input(
                            "Value",
                            value=0.0,
                            key="builder_left_constant"
                        )

                with operand_col_2:

                    builder_operator = st.selectbox(
                        "Operator",
                        ["+", "-", "*", "/", "%", "**"],
                        key="builder_operator"
                    )

                with operand_col_3:

                    right_kind = st.selectbox(
                        "Second operand",
                        ["Column", "Constant"],
                        key="builder_right_kind"
                    )

                    if right_kind == "Column":

                        right_raw_value = st.selectbox(
                            "Value",
                            df.columns,
                            key="builder_right_column"
                        )

                    else:

                        right_raw_value = st.number_input(
                            "Value",
                            value=0.0,
                            key="builder_right_constant"
                        )

                left_operand = {
                    "kind": (
                        "column" if left_kind == "Column"
                        else "constant"
                    ),
                    "value": left_raw_value,
                }

                right_operand = {
                    "kind": (
                        "column" if right_kind == "Column"
                        else "constant"
                    ),
                    "value": right_raw_value,
                }

                formula_display = (
                    f"{left_raw_value} {builder_operator} "
                    f"{right_raw_value}"
                )

                st.write(
                    "**Formula:** "
                    f"{builder_col_name.strip() or 'New Column'}"
                    f" = {formula_display}"
                )

                # Live preview, computed before anything is
                # committed to the dataset.
                (
                    preview_result,
                    preview_warnings,
                    preview_error
                ) = calculate_column_from_operands(
                    df, left_operand, builder_operator,
                    right_operand
                )

                if preview_error:

                    st.warning(preview_error)

                elif preview_result is not None and len(df) > 0:

                    for warning_message in preview_warnings:
                        st.info(warning_message)

                    st.write("Preview (first 5 rows):")

                    preview_df = pd.DataFrame(index=df.index)

                    if left_kind == "Column":
                        preview_df[str(left_raw_value)] = (
                            df[left_raw_value]
                        )

                    if right_kind == "Column":
                        preview_df[str(right_raw_value)] = (
                            df[right_raw_value]
                        )

                    result_column_label = (
                        builder_col_name.strip() or "Result"
                    )

                    preview_df[result_column_label] = (
                        preview_result
                    )

                    st.dataframe(
                        preview_df.head(5),
                        width="stretch",
                        hide_index=True
                    )

                if st.button(
                    "Add Calculated Column",
                    width="stretch",
                    key="add_builder_column_button"
                ):

                    new_df, calc_warnings, calc_error = (
                        add_calculated_column_from_builder(
                            df, builder_col_name, left_operand,
                            builder_operator, right_operand
                        )
                    )

                    if calc_error:

                        st.error(calc_error)

                    else:

                        created_column_name = (
                            builder_col_name.strip()
                        )

                        st.session_state.df = new_df

                        reset_cleaning_state()

                        st.session_state.calc_col_result = {
                            "mode": "Calculated Column",
                            "column": created_column_name,
                            "description": formula_display,
                            "warnings": calc_warnings,
                            "preview": new_df[
                                [created_column_name]
                            ].head(5).to_dict(orient="split"),
                        }

                        st.rerun()

            # ----------------------------------------------
            # ADVANCED FORMULA (free text, AST-safe)
            # ----------------------------------------------

            else:

                st.info(
                    "For advanced users: type a full formula "
                    "using column names, numbers, and the "
                    "operators `+` `-` `*` `/` `%` `**` and "
                    "parentheses `()`. Reference columns by "
                    "their exact name (spaces are fine), e.g. "
                    "`Unit Price * Quantity`, "
                    "`(Sales - Cost) / Sales`."
                )

                calc_col_name_input = st.text_input(
                    "New column name",
                    placeholder="Total Sales",
                    key="calc_col_name_input"
                )

                calc_formula_input = st.text_input(
                    "Formula",
                    placeholder="Unit Price * Quantity",
                    key="calc_formula_input"
                )

                if st.button(
                    "Create Calculated Column",
                    width="stretch",
                    key="add_advanced_column_button"
                ):

                    new_df, calc_warnings, calc_error = (
                        create_calculated_column(
                            df, calc_col_name_input,
                            calc_formula_input
                        )
                    )

                    if calc_error:

                        st.error(calc_error)

                    else:

                        created_column_name = (
                            calc_col_name_input.strip()
                        )

                        st.session_state.df = new_df

                        reset_cleaning_state()

                        st.session_state.calc_col_result = {
                            "mode": "Calculated Column",
                            "column": created_column_name,
                            "description": (
                                calc_formula_input.strip()
                            ),
                            "warnings": calc_warnings,
                            "preview": new_df[
                                [created_column_name]
                            ].head(5).to_dict(orient="split"),
                        }

                        st.rerun()

        # --------------------------------------------------
        # ADD COLUMN RESULT (shown after creation)
        # --------------------------------------------------

        if st.session_state.calc_col_result is not None:

            calc_result = st.session_state.calc_col_result

            st.success(
                f"Column '{calc_result['column']}' added "
                f"successfully ({calc_result['mode']}: "
                f"{calc_result['description']})."
            )

            for warning_message in calc_result["warnings"]:
                st.warning(warning_message)

            preview_data = calc_result["preview"]

            st.write("Preview of the new column (first rows):")

            st.dataframe(
                pd.DataFrame(
                    preview_data["data"],
                    columns=preview_data["columns"]
                ),
                width="stretch",
                hide_index=True
            )

            if st.button(
                "Dismiss Preview",
                width="stretch",
                key="dismiss_calc_col_preview"
            ):

                st.session_state.calc_col_result = None

                st.rerun()

        st.divider()

        # ----------------------------------------------------
        # AUTOMATED CLEANING
        # Detect -> Recommend -> User Decides -> Apply -> Summary
        # ----------------------------------------------------

        st.subheader(" Automated Cleaning")

        st.write(
            "Scan the dataset for missing values, duplicates, "
            "outliers and messy text/NLP columns. Each finding "
            "comes with a recommended fix and the reason behind "
            "it — nothing is changed until you approve it."
        )

        detect_col, clear_col = st.columns([3, 1])

        with detect_col:

            run_detection = st.button(
                " Detect Issues",
                width="stretch"
            )

        with clear_col:

            clear_results = st.button(
                "Clear",
                width="stretch"
            )

        if run_detection:

            st.session_state.clean_issues = detect_cleaning_issues(
                df
            )
            st.session_state.clean_summary = None

        if clear_results:

            reset_cleaning_state()

        issues = st.session_state.clean_issues

        if issues is not None:

            if len(issues) == 0:

                st.success(
                    "No missing values, duplicates, outliers or "
                    "messy text columns were detected. "
                )

            else:

                st.info(
                    f"Found **{len(issues)}** issue(s). Review the "
                    "recommendation for each, adjust it if you "
                    "disagree, then apply the ones you approve."
                )

                categories = []

                for issue in issues:

                    if issue["category"] not in categories:
                        categories.append(issue["category"])

                category_icons = {
                    "Missing Values": "🔧",
                    "Duplicates": "🔁",
                    "Outliers": "📦",
                    "Text / NLP": "📝",
                }

                decisions = {}

                for category in categories:

                    st.markdown(
                        f"**{category_icons.get(category, '•')} "
                        f"{category}**"
                    )

                    category_issues = [
                        issue for issue in issues
                        if issue["category"] == category
                    ]

                    for issue in category_issues:

                        label = (
                            issue["column"]
                            if issue["column"]
                            else "Whole dataset"
                        )

                        with st.expander(
                            f"{label} — {issue['detail']}",
                            expanded=True
                        ):

                            st.caption(
                                f" Recommended: "
                                f"**"
                                f"{issue['recommended_action'] if isinstance(issue['recommended_action'], str) else ', '.join(issue['recommended_action'])}"
                                f"**  \n{issue['reason']}"
                            )

                            widget_key = f"decision__{issue['id']}"

                            if issue["category"] == "Text / NLP":

                                choice = st.multiselect(
                                    "Text-cleaning steps to apply",
                                    options=issue["options"],
                                    default=issue[
                                        "recommended_action"
                                    ],
                                    key=widget_key
                                )

                            else:

                                default_index = issue["options"].index(
                                    issue["recommended_action"]
                                )

                                choice = st.selectbox(
                                    "Action",
                                    options=issue["options"],
                                    index=default_index,
                                    key=widget_key
                                )

                            decisions[issue["id"]] = choice

                    st.write("")

                if st.button(
                    " Apply Selected Changes",
                    width="stretch",
                    type="primary"
                ):

                    cleaned_df, summary = apply_cleaning_decisions(
                        df, issues, decisions
                    )

                    before_shape = df.shape
                    after_shape = cleaned_df.shape

                    st.session_state.df = cleaned_df

                    st.session_state.clean_issues = None

                    st.session_state.clean_summary = {
                        "before_shape": before_shape,
                        "after_shape": after_shape,
                        "changes": summary,
                    }

                    st.success(
                        "Approved changes have been applied."
                    )

                    st.rerun()

        # ----------------------------------------------------
        # CLEANING SUMMARY (shown after Apply)
        # ----------------------------------------------------

        if st.session_state.clean_summary is not None:

            st.divider()

            st.subheader(" Cleaning Summary")

            summary_data = st.session_state.clean_summary

            before_rows, before_cols = summary_data["before_shape"]
            after_rows, after_cols = summary_data["after_shape"]

            sum_col1, sum_col2 = st.columns(2)

            with sum_col1:

                st.metric(
                    "Rows",
                    after_rows,
                    delta=after_rows - before_rows
                )

            with sum_col2:

                st.metric(
                    "Columns",
                    after_cols,
                    delta=after_cols - before_cols
                )

            if summary_data["changes"]:

                st.dataframe(
                    pd.DataFrame(summary_data["changes"]),
                    width="stretch",
                    hide_index=True
                )

            else:

                st.info(
                    "No changes were applied — every issue was "
                    "left as-is."
                )

            if st.button(
                "Dismiss Summary",
                width="stretch"
            ):

                st.session_state.clean_summary = None

                st.rerun()


        st.divider()

        # ----------------------------------------------------
        # RESET DATA
        # ----------------------------------------------------

        st.subheader(" Reset Dataset")

        st.write(
            "This restores the dataset to the original "
            "uploaded version."
        )

        if st.button(
            "Reset to Original Dataset",
            width="stretch"
        ):

            st.session_state.df = (
                st.session_state.original_df.copy()
            )

            reset_cleaning_state()

            st.success(
                "Dataset restored to the original version."
            )

            st.rerun()


        st.divider()

        # ----------------------------------------------------
        # DOWNLOAD CLEAN DATA
        # ----------------------------------------------------

        st.subheader(" Download Dataset")

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label=" Download Current/Cleaned CSV",
            data=csv_data,
            file_name="cleaned_data.csv",
            mime="text/csv",
            width="stretch"
        )


    # ========================================================
    # TAB 3 - EDA
    # ========================================================

    with tab3:

        st.header(" Exploratory Data Analysis")

        # ----------------------------------------------------
        # BASIC INFORMATION
        # ----------------------------------------------------

        st.subheader("Dataset Overview")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Rows",
                len(df)
            )

        with col2:

            st.metric(
                "Columns",
                len(df.columns)
            )

        with col3:

            st.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )


        numerical_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = df.select_dtypes(
            exclude=np.number
        ).columns.tolist()

        st.divider()

        # ----------------------------------------------------
        # AI-GENERATED EDA INSIGHTS
        # ----------------------------------------------------

        st.subheader(" AI-Generated Insights")
        st.caption(
            "Send a compact statistical summary of this dataset "
            "(not the raw rows) to Groq and get a plain-language "
            "description of the EDA."
        )

        with st.expander("AI Settings", expanded=False):
            st.text_input(
                "Provider",
                value="Groq",
                disabled=True,
                key="ai_provider_display",
            )

            st.text_input(
                "Model",
                value=st.session_state.ai_model,
                key="ai_model_input",
                help="Groq model used for EDA narration.",
            )
            st.session_state.ai_model = "openai/gpt-oss-120b"

            api_key = st.text_input(
                "Groq API Key",
                value=st.session_state.ai_api_keys.get("Groq", ""),
                type="password",
                key="api_key_input__Groq",
                help=(
                    "Set GROQ_API_KEY in your environment or .env file. "
                    "The key is used only for the current Streamlit session."
                ),
            )
            st.session_state.ai_api_keys["Groq"] = api_key

            if not api_key:
                st.info(
                    "Set GROQ_API_KEY in your .env file or enter your "
                    "Groq key above."
                )

        generate_col, clear_col = st.columns([3, 1])

        with generate_col:
            generate_clicked = st.button(
                "Generate AI Insights",
                width="stretch",
                key="generate_ai_insights_button",
            )

        with clear_col:
            if st.button(
                "Clear",
                width="stretch",
                key="clear_ai_insights_button",
            ):
                st.session_state.ai_eda_summary = None

        if generate_clicked:
            selected_api_key = st.session_state.ai_api_keys.get("Groq", "")

            if not selected_api_key or not selected_api_key.strip():
                st.warning(
                    "Enter a Groq API key in AI Settings or set "
                    "GROQ_API_KEY in your .env file."
                )
            else:
                with st.spinner("Analyzing dataset with Groq AI..."):
                    try:
                        st.session_state.ai_eda_summary = (
                            generate_ai_eda_insights(
                                df,
                                numerical_columns,
                                categorical_columns,
                                "Groq",
                                selected_api_key.strip(),
                                "openai/gpt-oss-120b",
                            )
                        )
                    except Exception as error:
                        st.session_state.ai_eda_summary = None
                        st.error(f"AI request failed: {error}")

        if st.session_state.ai_eda_summary:
            st.markdown(st.session_state.ai_eda_summary)

        st.divider()

        # ----------------------------------------------------
        # MISSING VALUES OVERVIEW
        # (dataset-level, not tied to a single selected column)
        # ----------------------------------------------------

        missing_data = (
            df.isnull()
            .sum()
            .sort_values(ascending=False)
        )

        missing_data = missing_data[missing_data > 0]

        if len(missing_data) > 0:

            with st.expander(" Missing Values by Column"):

                fig, ax = plt.subplots(figsize=(9, 4))

                missing_data.plot(kind="bar", ax=ax)

                ax.set_title("Missing Values by Column")
                ax.set_xlabel("Column")
                ax.set_ylabel("Missing Values")

                ax.tick_params(axis="x", rotation=45)

                st.pyplot(fig)

                plt.close(fig)

        st.divider()

        eda_tab1, eda_tab2 = st.tabs(
            [
                " Explore a Column",
                " Multivariate"
            ]
        )

        # ----------------------------------------------------
        # EXPLORE A COLUMN
        # (dynamic, type-aware visualizations that update as
        # soon as the user picks a different column, plus an
        # optional second-column relationship analysis)
        # ----------------------------------------------------

        with eda_tab1:

            st.caption(
                "Pick a column and the visualizations below "
                "will automatically adapt to its data type."
            )

            explore_column = st.selectbox(
                "Select a column to analyze",
                df.columns,
                key="explore_column"
            )

            explore_type = detect_column_type(
                df, explore_column
            )

            type_labels = {
                "numeric": "Numerical",
                "categorical": "Categorical",
                "datetime": "Date / Time",
                "boolean": "Boolean",
                "text": "Free Text",
            }

            st.info(
                "Detected type: **"
                + type_labels.get(
                    explore_type, explore_type.title()
                )
                + "**"
            )

            # --------------------------------------------
            # COLUMN INFORMATION / SUMMARY
            # --------------------------------------------

            st.subheader(" Column Information")

            summary = get_column_summary(df, explore_column)

            summary_col1, summary_col2, summary_col3 = (
                st.columns(3)
            )

            with summary_col1:

                st.metric(
                    "Non-Missing Values", summary["count"]
                )

            with summary_col2:

                st.metric(
                    "Missing Values", summary["missing"]
                )

            with summary_col3:

                st.metric("Unique Values", summary["unique"])

            if explore_type == "numeric" and "mean" in summary:

                stat_cols = st.columns(5)

                with stat_cols[0]:
                    st.metric(
                        "Mean", f"{summary['mean']:.2f}"
                    )

                with stat_cols[1]:
                    st.metric(
                        "Median", f"{summary['median']:.2f}"
                    )

                with stat_cols[2]:
                    st.metric(
                        "Std Dev", f"{summary['std']:.2f}"
                    )

                with stat_cols[3]:
                    st.metric(
                        "Min", f"{summary['min']:.2f}"
                    )

                with stat_cols[4]:
                    st.metric(
                        "Max", f"{summary['max']:.2f}"
                    )

            elif (
                explore_type in ("categorical", "boolean")
                and "most_frequent" in summary
            ):

                st.write(
                    "Most frequent value: **"
                    f"{summary['most_frequent']}** "
                    f"({summary['most_frequent_count']} "
                    "records)"
                )

            elif explore_type == "datetime":

                if "min_year" in summary:

                    st.write(
                        f"Year range: **{summary['min_year']}"
                        f" – {summary['max_year']}**"
                    )

                elif "min_date" in summary:

                    st.write(
                        "Date range: **"
                        f"{summary['min_date'].date()} – "
                        f"{summary['max_date'].date()}**"
                    )

            elif explore_type == "text" and "avg_length" in summary:

                st.write(
                    "Average length: **"
                    f"{summary['avg_length']:.1f} characters"
                    "** | Average word count: **"
                    f"{summary['avg_word_count']:.1f} words**"
                )

            st.divider()

            # --------------------------------------------
            # RECOMMENDED VISUALIZATIONS
            # --------------------------------------------

            st.subheader(" Recommended Visualizations")

            if explore_type == "numeric":

                viz = plot_numeric_visualizations(
                    df, explore_column
                )

                for warning_message in viz["warnings"]:
                    st.warning(warning_message)

                viz_col1, viz_col2 = st.columns(2)

                with viz_col1:

                    if viz["histogram"] is not None:
                        st.pyplot(viz["histogram"])
                        plt.close(viz["histogram"])

                with viz_col2:

                    if viz["boxplot"] is not None:
                        st.pyplot(viz["boxplot"])
                        plt.close(viz["boxplot"])

                if viz["kde"] is not None:
                    st.pyplot(viz["kde"])
                    plt.close(viz["kde"])

            elif explore_type in ("categorical", "boolean"):

                viz = plot_categorical_visualizations(
                    df, explore_column
                )

                for warning_message in viz["warnings"]:
                    st.warning(warning_message)

                viz_col1, viz_col2 = st.columns(2)

                with viz_col1:

                    if viz["bar"] is not None:
                        st.pyplot(viz["bar"])
                        plt.close(viz["bar"])

                with viz_col2:

                    if viz["percentage"] is not None:
                        st.pyplot(viz["percentage"])
                        plt.close(viz["percentage"])

            elif explore_type == "datetime":

                viz = plot_datetime_visualizations(
                    df, explore_column
                )

                for warning_message in viz["warnings"]:
                    st.warning(warning_message)

                if viz["count_over_time"] is not None:
                    st.pyplot(viz["count_over_time"])
                    plt.close(viz["count_over_time"])

            elif explore_type == "text":

                viz = plot_text_visualizations(
                    df, explore_column
                )

                for warning_message in viz["warnings"]:
                    st.warning(warning_message)

                viz_col1, viz_col2 = st.columns(2)

                with viz_col1:

                    if viz["length_hist"] is not None:
                        st.pyplot(viz["length_hist"])
                        plt.close(viz["length_hist"])

                with viz_col2:

                    if viz["word_count_hist"] is not None:
                        st.pyplot(viz["word_count_hist"])
                        plt.close(viz["word_count_hist"])

                if viz["top_values"] is not None:

                    st.write(
                        f"Top {len(viz['top_values'])} most "
                        "frequent values:"
                    )

                    st.dataframe(
                        viz["top_values"].rename("Count"),
                        width="stretch"
                    )

            st.divider()

            # --------------------------------------------
            # OPTIONAL RELATIONSHIP ANALYSIS
            # --------------------------------------------

            st.subheader(" Optional Relationship Analysis")

            if explore_type == "numeric":

                other_numeric_options = ["None"] + [
                    c for c in numerical_columns
                    if c != explore_column
                ]

                second_numeric = st.selectbox(
                    "Compare against a second numerical "
                    "column",
                    other_numeric_options,
                    key="explore_second_numeric"
                )

                if second_numeric != "None":

                    rel = plot_numeric_relationship(
                        df, explore_column, second_numeric
                    )

                    for warning_message in rel["warnings"]:
                        st.warning(warning_message)

                    if rel["scatter"] is not None:

                        if rel["correlation"] is not None:

                            st.metric(
                                "Correlation Coefficient",
                                f"{rel['correlation']:.3f}"
                            )

                        st.pyplot(rel["scatter"])
                        plt.close(rel["scatter"])

                else:

                    st.caption(
                        "Select a second numerical column to "
                        "see a scatter plot and correlation."
                    )

            elif explore_type in ("categorical", "boolean"):

                relationship_type = st.radio(
                    "Compare against",
                    [
                        "A numerical column",
                        "Another categorical column"
                    ],
                    key="explore_cat_rel_type",
                    horizontal=True
                )

                if relationship_type == "A numerical column":

                    if numerical_columns:

                        second_numeric = st.selectbox(
                            "Numerical column",
                            numerical_columns,
                            key="explore_cat_numeric"
                        )

                        rel = (
                            plot_categorical_numeric_relationship(
                                df, explore_column,
                                second_numeric
                            )
                        )

                        for warning_message in rel["warnings"]:
                            st.warning(warning_message)

                        if rel["box"] is not None:
                            st.pyplot(rel["box"])
                            plt.close(rel["box"])

                        if rel["bar_mean"] is not None:
                            st.pyplot(rel["bar_mean"])
                            plt.close(rel["bar_mean"])

                        if rel["violin"] is not None:
                            st.pyplot(rel["violin"])
                            plt.close(rel["violin"])

                    else:

                        st.info(
                            "No numerical columns are "
                            "available for this comparison."
                        )

                else:

                    other_categorical_options = [
                        c for c in categorical_columns
                        if c != explore_column
                    ]

                    if other_categorical_options:

                        second_categorical = st.selectbox(
                            "Categorical column",
                            other_categorical_options,
                            key="explore_cat_cat"
                        )

                        rel = (
                            plot_categorical_categorical_relationship(
                                df, explore_column,
                                second_categorical
                            )
                        )

                        for warning_message in rel["warnings"]:
                            st.warning(warning_message)

                        if rel["heatmap"] is not None:
                            st.pyplot(rel["heatmap"])
                            plt.close(rel["heatmap"])

                    else:

                        st.info(
                            "No other categorical columns are "
                            "available for this comparison."
                        )

            elif explore_type == "datetime":

                if numerical_columns:

                    trend_numeric = st.selectbox(
                        "Track a numerical column over time "
                        "(optional)",
                        ["None"] + numerical_columns,
                        key="explore_datetime_numeric"
                    )

                    aggregation_choice = st.selectbox(
                        "Aggregation method",
                        ["mean", "sum", "median", "count"],
                        key="explore_datetime_agg"
                    )

                    if trend_numeric != "None":

                        rel = plot_datetime_visualizations(
                            df, explore_column,
                            numeric_column=trend_numeric,
                            aggregation=aggregation_choice
                        )

                        for warning_message in rel["warnings"]:
                            st.warning(warning_message)

                        if rel["numeric_trend"] is not None:
                            st.pyplot(rel["numeric_trend"])
                            plt.close(rel["numeric_trend"])

                    else:

                        st.caption(
                            "Select a numerical column to see "
                            "its trend over time."
                        )

                else:

                    st.info(
                        "No numerical columns are available "
                        "for trend analysis."
                    )

            else:

                st.caption(
                    "Relationship analysis isn't available "
                    "for free-text columns."
                )

        # ----------------------------------------------------
        # MULTIVARIATE ANALYSIS
        # ----------------------------------------------------

        with eda_tab2:

            st.caption(
                "Look at relationships among three or more "
                "columns at once."
            )

            st.subheader(" Correlation Matrix")

            numeric_data = df.select_dtypes(
                include=np.number
            )

            if numeric_data.shape[1] >= 2:

                correlation = numeric_data.corr()

                fig, ax = plt.subplots(
                    figsize=(10, 6)
                )

                sns.heatmap(
                    correlation,
                    annot=True,
                    cmap="coolwarm",
                    ax=ax
                )

                ax.set_title(
                    "Correlation Matrix"
                )

                st.pyplot(fig)

                plt.close(fig)

            else:

                st.info(
                    "At least two numerical columns are "
                    "required."
                )


            st.divider()

            st.subheader(" Pairplot")

            if len(numerical_columns) >= 2:

                default_pairplot_cols = numerical_columns[:4]

                pairplot_columns = st.multiselect(
                    "Numerical columns to include",
                    numerical_columns,
                    default=default_pairplot_cols,
                    key="pairplot_columns"
                )

                hue_options = ["None"] + categorical_columns

                hue_choice = st.selectbox(
                    "Color by (optional)",
                    hue_options,
                    key="pairplot_hue"
                )

                if len(pairplot_columns) >= 2:

                    if st.button(
                        "Generate Pairplot",
                        width="stretch"
                    ):

                        if hue_choice != "None":

                            pair_grid = sns.pairplot(
                                df,
                                vars=pairplot_columns,
                                hue=hue_choice
                            )

                        else:

                            pair_grid = sns.pairplot(
                                df[pairplot_columns]
                            )

                        st.pyplot(pair_grid.fig)

                        plt.close(pair_grid.fig)

                else:

                    st.info(
                        "Select at least two numerical "
                        "columns."
                    )

            else:

                st.info(
                    "At least two numerical columns are "
                    "required for a pairplot."
                )


            st.divider()

            st.subheader(" Grouped Averages")

            if categorical_columns and numerical_columns:

                group_column = st.selectbox(
                    "Group by",
                    categorical_columns,
                    key="grouped_avg_col"
                )

                default_group_metrics = numerical_columns

                group_metrics = st.multiselect(
                    "Numerical columns to average",
                    numerical_columns,
                    default=default_group_metrics,
                    key="grouped_avg_metrics"
                )

                if (
                    group_metrics
                    and df[group_column].nunique() <= 30
                ):

                    grouped_means = (
                        df
                        .groupby(group_column)[group_metrics]
                        .mean()
                    )

                    fig, ax = plt.subplots(
                        figsize=(10, 6)
                    )

                    sns.heatmap(
                        grouped_means,
                        annot=True,
                        cmap="YlGnBu",
                        ax=ax
                    )

                    ax.set_title(
                        "Average of Numerical Columns "
                        f"Grouped by {group_column}"
                    )

                    st.pyplot(fig)

                    plt.close(fig)

                elif not group_metrics:

                    st.info(
                        "Select at least one numerical column "
                        "to average."
                    )

                else:

                    st.info(
                        f"'{group_column}' has too many unique "
                        "values to group by clearly. Choose a "
                        "column with fewer categories."
                    )

            else:

                st.info(
                    "At least one categorical and one "
                    "numerical column are required for this "
                    "analysis."
                )


    # ========================================================
    # TAB 4 - TARGET & PROBLEM TYPE DETECTION
    # (recommendation only; never modifies st.session_state.df)
    # ========================================================

    with tab4:

        st.header("Target Column & Problem Type Detection")

        st.caption(
            "The system recommends which column to predict and "
            "whether that is a Classification or Regression "
            "problem. You can keep that recommendation or choose "
            "your own target column - your data is never modified "
            "here."
        )

        if df.shape[1] == 0 or len(df) == 0:

            st.error(
                "The dataset has no rows or no columns, so a "
                "target cannot be detected."
            )

        else:

            # --------------------------------------------------
            # 1-2. AUTOMATIC DETECTION (always shown, regardless
            # of the selection mode, so the user can compare it
            # against their own choice).
            # --------------------------------------------------

            detection = detect_target_column(df)

            detected_target = detection["target_column"]

            st.session_state.target_auto_column = detected_target

            st.subheader("1. Automatically Detected Target Column")

            st.markdown(
                f"**Automatically Detected Target Column:** "
                f"`{detected_target}`"
            )

            st.markdown(
                f"**Detection Confidence:** {detection['confidence']}"
            )

            st.markdown("**Reason:**")

            for reason in detection["reasons"]:
                st.markdown(f"- {reason}")

            for caution in detection["cautions"]:
                st.warning(caution)

            st.caption(
                "Automatic detection is a best guess and can be "
                "wrong - the system does not assume it is always "
                "correct."
            )

            with st.expander("See how all columns were ranked"):

                st.dataframe(
                    detection["ranking"],
                    width="stretch",
                    hide_index=True
                )

            st.divider()

            # --------------------------------------------------
            # 3-4. SELECTION MODE + MANUAL DROPDOWN
            # --------------------------------------------------

            st.subheader("2. Choose Target Selection Mode")

            # Keep the manually selected column valid: if it was
            # never set, or no longer exists (deleted, renamed,
            # or a new dataset was uploaded), fall back to the
            # automatic recommendation so the dropdown below
            # always has a legal starting value.
            manual_was_invalid = (
                st.session_state.target_manual_column is not None
                and st.session_state.target_manual_column
                not in df.columns
            )

            if (
                st.session_state.target_manual_column is None
                or manual_was_invalid
            ):
                st.session_state.target_manual_column = detected_target

            selection_mode = st.radio(
                "How should the target column be chosen?",
                ["Automatic", "Manual"],
                key="target_selection_mode",
                horizontal=True,
                help=(
                    "Automatic: use the system's recommended "
                    "target column. Manual: choose your own "
                    "target column from a dropdown."
                )
            )

            if selection_mode == "Manual":

                if manual_was_invalid:

                    st.info(
                        "Your previous manual target selection is "
                        "no longer available in this dataset (the "
                        "column may have been deleted, renamed, "
                        "or a new dataset was uploaded). Defaulting "
                        "to the automatically detected target - "
                        "choose a different one below if needed."
                    )

                st.markdown("**Choose Your Target Column:**")

                manual_target = st.selectbox(
                    "Target column",
                    df.columns.tolist(),
                    key="target_manual_column",
                    label_visibility="collapsed"
                )

                active_target = manual_target

            else:

                active_target = detected_target

                st.caption(
                    "Using the system's recommendation: "
                    f"`{detected_target}`. Switch to Manual to "
                    "choose a different target column (your last "
                    "manual choice, if any, is remembered)."
                )

            st.divider()

            # --------------------------------------------------
            # 5. FINAL SELECTED TARGET
            # --------------------------------------------------

            st.subheader("3. Final Selected Target")

            is_manual_active = (
                selection_mode == "Manual"
                and active_target != detected_target
            )

            if is_manual_active:

                st.markdown(
                    f"**Active Target (used for analysis):** "
                    f"`{active_target}` — manually selected, "
                    f"overriding the automatic recommendation "
                    f"(`{detected_target}`)."
                )

            else:

                st.markdown(
                    f"**Active Target (used for analysis):** "
                    f"`{active_target}` — matches the automatic "
                    "recommendation."
                )

            # --------------------------------------------------
            # 6-7. PROBLEM TYPE + STATISTICS FOR THE FINAL TARGET
            # --------------------------------------------------

            analysis = analyze_target_column(df, active_target)

            problem = detect_problem_type(df, active_target, analysis)

            explanation = generate_target_explanation(
                df, active_target, problem["problem_type"],
                analysis, problem
            )

            # Session state, kept in sync with whichever column
            # is actually active, for a later AutoML module.
            st.session_state.target_active_column = active_target
            st.session_state.target_problem_type = problem["problem_type"]
            st.session_state.target_analysis = analysis

            st.session_state.target_info = {
                "target_column": active_target,
                "problem_type": problem["problem_type"],
                "confidence": problem["confidence"],
                "target_analysis": analysis,
                "selection_mode": selection_mode,
                "auto_detected_column": detected_target,
                "manually_selected": is_manual_active,
            }

            st.subheader("4. Classification / Regression Result")

            metric_row_1 = st.columns(4)

            with metric_row_1[0]:
                st.metric("Target Column", str(active_target))

            with metric_row_1[1]:
                st.metric("Problem Type", problem["problem_type"])

            with metric_row_1[2]:
                st.metric("Confidence", problem["confidence"])

            with metric_row_1[3]:
                st.metric("Target Data Type", analysis["data_type"])

            metric_row_2 = st.columns(4)

            with metric_row_2[0]:
                st.metric("Unique Values", f"{analysis['unique']:,}")

            with metric_row_2[1]:
                st.metric("Rows", f"{analysis['rows']:,}")

            with metric_row_2[2]:
                st.metric(
                    "Unique Ratio",
                    f"{analysis['unique_ratio'] * 100:.2f}%"
                )

            with metric_row_2[3]:
                st.metric(
                    "Missing Values",
                    f"{analysis['missing']:,} "
                    f"({analysis['missing_pct']:.2f}%)"
                )

            st.markdown("**Reason**")

            st.info(explanation)

            # --------------------------------------------------
            # 8. WARNINGS
            # --------------------------------------------------

            for warning_message in problem["warnings"]:
                st.warning(warning_message)

            if (
                problem["problem_type"] == "Classification"
                and analysis["class_counts"] is not None
            ):

                with st.expander("Class distribution"):

                    st.dataframe(
                        analysis["class_counts"],
                        width="stretch",
                        hide_index=True
                    )

            st.subheader("Analysis Summary")

            st.code(
                format_target_summary(analysis, problem),
                language=None
            )

            if problem["problem_type"] == "Classification":

                st.caption(
                    "Suggested model families: Logistic Regression, "
                    "Decision Tree, Random Forest, XGBoost, etc. "
                    "(model training is not part of this step)."
                )

            elif problem["problem_type"] == "Regression":

                st.caption(
                    "Suggested model families: Linear Regression, "
                    "Decision Tree Regressor, Random Forest "
                    "Regressor, XGBoost Regressor, etc. (model "
                    "training is not part of this step)."
                )

            # -----------------------------------------------
            # MACHINE LEARNING MODEL SELECTION
            # -----------------------------------------------

            st.divider()

            st.subheader("Machine Learning Model Selection")

            st.caption(
                "Choose one or more algorithms to train on the "
                "target column selected above. The choice is "
                "stored in the session state so a training "
                "module can read it."
            )

            prob_type_options = ["Classification", "Regression"]

            try:
                prob_default_idx = prob_type_options.index(
                    problem["problem_type"]
                )
            except ValueError:
                prob_default_idx = 0

            selected_problem_type = st.selectbox(
                "Problem Type:",
                options=prob_type_options,
                index=prob_default_idx,
                key="selected_problem_type",
                help=(
                    "Automatically determined from the target "
                    "column's data type and unique values. "
                    "Override it here if the detection is wrong."
                )
            )

            if selected_problem_type == "Classification":

                model_options = [
                    "Random Forest Classifier",
                    "Extra Trees Classifier",
                    "Decision Tree Classifier",
                    "Gradient Boosting Classifier",
                    "Logistic Regression",
                    "Support Vector Machine (SVM)",
                    "K-Nearest Neighbors (KNN)",
                    "Gaussian Naive Bayes"
                ]

            else:

                model_options = [
                    "Random Forest Regressor",
                    "Extra Trees Regressor",
                    "Decision Tree Regressor",
                    "Gradient Boosting Regressor",
                    "Linear Regression",
                    "Support Vector Regressor (SVR)",
                    "Ridge Regression",
                    "Lasso Regression",
                    "K-Nearest Neighbors (KNN) Regressor"
                ]

            if "selected_models" not in st.session_state:
                st.session_state.selected_models = []

            if not any(
                model in model_options
                for model in st.session_state.selected_models
            ):
                st.session_state.selected_models = (
                    model_options[:1]
                )

            selected_models = st.multiselect(
                "Select Model(s):",
                options=model_options,
                key="selected_models"
            )

            # Saved for a future model-training / evaluation tab.
            # The variable in scope here is `active_target`
            # (the manually chosen column in Manual mode, or the
            # automatic recommendation otherwise).
            st.session_state.selected_target = active_target

            # The problem-type dropdown above can override the
            # detected value, so keep the stored problem type in
            # sync with what the user actually chose.
            st.session_state.target_problem_type = (
                selected_problem_type
            )

            if selected_models:

                st.success(
                    f"Ready for **{selected_problem_type}** "
                    f"modeling with: **{', '.join(selected_models)}**"
                )

            else:

                st.warning(
                    "Please select at least one machine learning "
                    "model to proceed."
                )

            # -------------------------------------------
            # TRAIN / TEST PIPELINE
            # Uses the target column and problem type
            # resolved above - no re-asking the user.
            # -------------------------------------------

            st.divider()

            submit_clicked = st.button(
                " Submit & Run Train-Test Pipeline",
                type="primary",
                key="submit_pipeline_btn",
                disabled=not selected_models
            )

            if submit_clicked:

                try:

                    with st.spinner(
                        "Processing data, training models, "
                        "and testing..."
                    ):

                        X = df.drop(columns=[active_target])
                        if isinstance(X, pd.Series):
                            X = X.to_frame()
                        y = df[active_target]

                        numeric_cols = X.select_dtypes(
                            include=["int64", "float64",
                                     "int32", "float32"]
                        ).columns.tolist()

                        categorical_cols = X.select_dtypes(
                            include=["object", "category", "bool"]
                        ).columns.tolist()

                        text_cols = []

                        for col in categorical_cols.copy():

                            if X[col].dtype == "object":

                                avg_len = (
                                    X[col].astype(str)
                                    .str.len().mean()
                                )

                                unique_ratio = (
                                    X[col].nunique() / len(X)
                                    if len(X) > 0 else 0
                                )

                                if (
                                    avg_len > 30
                                    or (
                                        unique_ratio > 0.5
                                        and X[col].nunique() > 10
                                    )
                                ):
                                    text_cols.append(col)
                                    categorical_cols.remove(col)

                        transformers = []

                        if numeric_cols:
                            transformers.append((
                                "num",
                                Pipeline([
                                    ("imputer", SimpleImputer(
                                        strategy="median"
                                    )),
                                    ("scaler", StandardScaler())
                                ]),
                                numeric_cols
                            ))

                        if categorical_cols:
                            transformers.append((
                                "cat",
                                Pipeline([
                                    ("imputer", SimpleImputer(
                                        strategy="constant",
                                        fill_value="missing"
                                    )),
                                    ("onehot", OneHotEncoder(
                                        handle_unknown="ignore",
                                        sparse_output=False
                                    ))
                                ]),
                                categorical_cols
                            ))

                        if text_cols:

                            for t_col in text_cols:

                                transformers.append((
                                    "text_" + t_col,
                                    Pipeline([
                                        ("imputer", SimpleImputer(
                                            strategy="constant",
                                            fill_value=""
                                        )),
                                        ("tfidf", TfidfVectorizer(
                                            max_features=1000,
                                            stop_words="english"
                                        ))
                                    ]),
                                    t_col
                                ))

                        preprocessor = ColumnTransformer(
                            transformers=transformers,
                            remainder="drop"
                        )

                        X_train, X_test, y_train, y_test = (
                            train_test_split(
                                X, y, test_size=0.2,
                                random_state=42
                            )
                        )

                        X_train_processed = (
                            preprocessor.fit_transform(X_train)
                        )
                        X_test_processed = preprocessor.transform(
                            X_test
                        )

                        X_train_dense = (
                            X_train_processed.toarray()
                            if hasattr(X_train_processed, "toarray")
                            else np.array(X_train_processed)
                        )
                        X_test_dense = (
                            X_test_processed.toarray()
                            if hasattr(X_test_processed, "toarray")
                            else np.array(X_test_processed)
                        )

                        model_builders = {
                            "Random Forest Classifier":
                                lambda: RandomForestClassifier(
                                    random_state=42),
                            "Extra Trees Classifier":
                                lambda: ExtraTreesClassifier(
                                    random_state=42),
                            "Decision Tree Classifier":
                                lambda: DecisionTreeClassifier(
                                    random_state=42),
                            "Gradient Boosting Classifier":
                                lambda: GradientBoostingClassifier(
                                    random_state=42),
                            "Logistic Regression":
                                lambda: LogisticRegression(
                                    random_state=42, max_iter=1000),
                            "Support Vector Machine (SVM)":
                                lambda: SVC(random_state=42),
                            "K-Nearest Neighbors (KNN)":
                                lambda: KNeighborsClassifier(),
                            "Gaussian Naive Bayes":
                                lambda: GaussianNB(),
                            "Random Forest Regressor":
                                lambda: RandomForestRegressor(
                                    random_state=42),
                            "Extra Trees Regressor":
                                lambda: ExtraTreesRegressor(
                                    random_state=42),
                            "Decision Tree Regressor":
                                lambda: DecisionTreeRegressor(
                                    random_state=42),
                            "Gradient Boosting Regressor":
                                lambda: GradientBoostingRegressor(
                                    random_state=42),
                            "Linear Regression":
                                lambda: LinearRegression(),
                            "Support Vector Regressor (SVR)":
                                lambda: SVR(),
                            "Ridge Regression":
                                lambda: Ridge(random_state=42),
                            "Lasso Regression":
                                lambda: Lasso(random_state=42),
                            "K-Nearest Neighbors (KNN) Regressor":
                                lambda: KNeighborsRegressor(),
                        }

                        trained_models = {}
                        results_summary = []
                        predictions_store = {}
                        skipped_models = []

                        for model_name in selected_models:

                            builder = model_builders.get(model_name)

                            if builder is None:
                                skipped_models.append(model_name)
                                continue

                            model = builder()

                            model.fit(X_train_dense, y_train)

                            y_pred = model.predict(X_test_dense)

                            trained_models[model_name] = model
                            predictions_store[model_name] = y_pred

                            if selected_problem_type == "Classification":

                                acc = accuracy_score(y_test, y_pred)

                                results_summary.append({
                                    "Model": model_name,
                                    "Accuracy": round(acc, 4)
                                })

                            else:

                                rmse = np.sqrt(
                                    mean_squared_error(y_test, y_pred)
                                )
                                r2 = r2_score(y_test, y_pred)

                                results_summary.append({
                                    "Model": model_name,
                                    "RMSE": round(rmse, 4),
                                    "R2 Score": round(r2, 4)
                                })

                        st.session_state.trained_models = trained_models
                        st.session_state.predictions_store = (
                            predictions_store
                        )
                        st.session_state.y_test = y_test
                        st.session_state.cv_X_train = X_train
                        st.session_state.cv_y_train = y_train
                        st.session_state.cv_preprocessor = preprocessor
                        st.session_state.X_test_dense = X_test_dense
                        st.session_state.best_params_store = {}
                        st.session_state.tuning_outcomes = {}
                        st.session_state.cv_results = {}
                        st.session_state.cv_config = None
                        st.session_state.model_problem_type = (
                            selected_problem_type
                        )

                    if skipped_models:

                        st.warning(
                            "No training implementation available "
                            "yet for: " + ", ".join(skipped_models)
                        )

                    if trained_models:

                        st.success(
                            " Models trained and tested "
                            "successfully!"
                        )

                        st.markdown("###  Performance Summary")

                        st.dataframe(
                            pd.DataFrame(results_summary),
                            use_container_width=True
                        )

                        st.info(
                            "Next: use the **Hyperparameter Tuning** "
                            "section below to improve these models."
                        )

                    else:

                        st.error(
                            "None of the selected models could be "
                            "trained."
                        )

                except Exception as e:

                    st.error(f"Error during training pipeline: {e}")

            # -------------------------------------------
            # HYPERPARAMETER TUNING (after training)
            # Tunes the already-trained models using the
            # training split only. The test set is used just
            # to report the before / after comparison.
            # -------------------------------------------

            if st.session_state.trained_models:

                st.divider()

                st.subheader("Hyperparameter Tuning")

                st.caption(
                    "Search for better hyperparameters for the models "
                    "trained above. The search uses cross-validation on "
                    "the training split only; the test set is only used "
                    "to show how each model changed."
                )

                tune_problem_type = st.session_state.model_problem_type

                tunable_models = [
                    name
                    for name in st.session_state.trained_models
                    if PARAM_GRIDS.get(name)
                ]

                if not tunable_models:

                    st.info(
                        "None of the trained models have a tunable "
                        "search space."
                    )

                else:

                    # Drop selections left over from an earlier run
                    # whose models no longer exist.
                    if "tune_models_multiselect" not in st.session_state:
                        st.session_state.tune_models_multiselect = (
                            list(tunable_models)
                        )
                    else:
                        st.session_state.tune_models_multiselect = [
                            m
                            for m in st.session_state.tune_models_multiselect
                            if m in tunable_models
                        ]

                    tune_selected = st.multiselect(
                        "Models to tune:",
                        options=tunable_models,
                        key="tune_models_multiselect"
                    )

                    tune_col1, tune_col2 = st.columns(2)

                    with tune_col1:

                        tune_method = st.radio(
                            "Search Method:",
                            options=[
                                "Randomized Search",
                                "Grid Search"
                            ],
                            key="post_tuning_method_radio",
                            help=(
                                "Randomized Search tries a fixed number "
                                "of random combinations (faster). Grid "
                                "Search tries every combination "
                                "(slower, exhaustive)."
                            )
                        )

                        tune_cv = st.slider(
                            "Cross-Validation Folds:",
                            min_value=2,
                            max_value=10,
                            value=3,
                            key="post_tuning_cv_slider"
                        )

                    with tune_col2:

                        tune_metric_map = get_metric_map(
                            tune_problem_type
                        )

                        tune_metric_name = st.selectbox(
                            "Scoring Metric:",
                            options=list(tune_metric_map.keys()),
                            key="post_tuning_scoring_" + tune_problem_type
                        )

                        tune_scoring = tune_metric_map[tune_metric_name]

                        tune_n_iter = 10

                        if tune_method == "Randomized Search":

                            tune_n_iter = st.slider(
                                "Number of Random Combinations:",
                                min_value=5,
                                max_value=100,
                                value=10,
                                step=5,
                                key="post_tuning_n_iter_slider"
                            )

                    # Rough size of the search, so long runs are not
                    # a surprise.
                    total_fits = 0

                    for m_name in tune_selected:

                        combos = int(np.prod([
                            len(v) for v in PARAM_GRIDS[m_name].values()
                        ]))

                        if tune_method == "Randomized Search":
                            combos = min(combos, tune_n_iter)

                        total_fits += combos * tune_cv

                    if tune_selected:

                        st.caption(
                            f"About {total_fits} model fits "
                            f"({tune_method.lower()}, {tune_cv}-fold CV). "
                            "More models, folds or combinations take "
                            "longer."
                        )

                    with st.expander("View search space for selected models"):

                        for m_name in tune_selected:

                            st.markdown(f"**{m_name}**")
                            st.json({
                                k: [str(v) for v in vals]
                                for k, vals in PARAM_GRIDS[m_name].items()
                            })

                    run_tuning = st.button(
                        " Run Hyperparameter Tuning",
                        type="primary",
                        key="run_tuning_btn",
                        disabled=not tune_selected
                    )

                    if run_tuning:

                        X_tune_raw = st.session_state.cv_X_train
                        y_tune = st.session_state.cv_y_train
                        tune_prep = st.session_state.cv_preprocessor
                        X_test_tune = st.session_state.X_test_dense

                        if (
                            X_tune_raw is None
                            or y_tune is None
                            or tune_prep is None
                            or X_test_tune is None
                        ):

                            st.error(
                                "Training data not found. Please run "
                                "the Train-Test pipeline again."
                            )

                        else:

                            X_tune = _to_dense(
                                tune_prep.transform(X_tune_raw)
                            )

                            new_outcomes = dict(
                                st.session_state.tuning_outcomes
                            )

                            tune_failures = []

                            tune_progress = st.progress(0.0)

                            for t_idx, t_name in enumerate(
                                tune_selected, start=1
                            ):

                                tune_progress.progress(
                                    (t_idx - 1) / len(tune_selected),
                                    text=f"Tuning {t_name}..."
                                )

                                try:

                                    base_estimator = clone(
                                        st.session_state
                                        .trained_models[t_name]
                                    )

                                    if tune_method == "Grid Search":

                                        search = GridSearchCV(
                                            estimator=base_estimator,
                                            param_grid=PARAM_GRIDS[t_name],
                                            scoring=tune_scoring,
                                            cv=tune_cv,
                                            n_jobs=-1
                                        )

                                    else:

                                        search = RandomizedSearchCV(
                                            estimator=base_estimator,
                                            param_distributions=(
                                                PARAM_GRIDS[t_name]
                                            ),
                                            n_iter=min(
                                                tune_n_iter,
                                                int(np.prod([
                                                    len(v) for v in
                                                    PARAM_GRIDS[t_name]
                                                    .values()
                                                ]))
                                            ),
                                            scoring=tune_scoring,
                                            cv=tune_cv,
                                            n_jobs=-1,
                                            random_state=42
                                        )

                                    search.fit(X_tune, y_tune)

                                    # best_estimator_ is already refit
                                    # on the full training split.
                                    tuned_model = search.best_estimator_

                                    tuned_pred = tuned_model.predict(
                                        X_test_tune
                                    )

                                    best_cv_score = search.best_score_

                                    if str(tune_scoring).startswith("neg_"):
                                        best_cv_score = -best_cv_score

                                    new_outcomes[t_name] = {
                                        "best_params": search.best_params_,
                                        "best_cv_score": float(
                                            best_cv_score
                                        ),
                                        "scoring": tune_metric_name,
                                        "before": compute_test_metrics(
                                            tune_problem_type,
                                            st.session_state.y_test,
                                            st.session_state
                                            .predictions_store[t_name]
                                        ),
                                        "after": compute_test_metrics(
                                            tune_problem_type,
                                            st.session_state.y_test,
                                            tuned_pred
                                        ),
                                        "tuned_model": tuned_model,
                                        "tuned_pred": tuned_pred,
                                        "applied": False,
                                    }

                                except Exception as tune_error:

                                    tune_failures.append(
                                        f"{t_name}: {tune_error}"
                                    )

                            tune_progress.empty()

                            st.session_state.tuning_outcomes = new_outcomes

                            # Offer the improved models by default.
                            st.session_state.pop(
                                "apply_tuned_multiselect", None
                            )

                            if tune_failures:

                                st.warning(
                                    "Tuning failed for the models below "
                                    "(they were left unchanged):\n\n"
                                    + "\n\n".join(tune_failures)
                                )

                    # ---- Results (kept across reruns) ----

                    tune_outcomes = {
                        n: o
                        for n, o in st.session_state.tuning_outcomes.items()
                        if n in st.session_state.trained_models
                    }

                    if tune_outcomes:

                        st.markdown("#### Tuning Results")

                        if tune_problem_type == "Classification":
                            tune_show_metrics = ["Accuracy", "F1 Score"]
                        else:
                            tune_show_metrics = ["R2 Score", "RMSE"]

                        tune_rows = []

                        for n, o in tune_outcomes.items():

                            row = {"Model": n}

                            for mt in tune_show_metrics:

                                row[f"{mt} (before)"] = round(
                                    o["before"][mt], 4
                                )
                                row[f"{mt} (tuned)"] = round(
                                    o["after"][mt], 4
                                )

                            row[f"Best CV {o['scoring']}"] = round(
                                o["best_cv_score"], 4
                            )
                            row["Best Parameters"] = str(o["best_params"])
                            row["Status"] = (
                                "Applied" if o["applied"] else "Not applied"
                            )

                            tune_rows.append(row)

                        st.dataframe(
                            pd.DataFrame(tune_rows),
                            width="stretch"
                        )

                        pending_models = [
                            n for n, o in tune_outcomes.items()
                            if not o["applied"]
                        ]

                        if pending_models:

                            primary_metric = tune_show_metrics[0]

                            if "apply_tuned_multiselect" not in (
                                st.session_state
                            ):
                                st.session_state.apply_tuned_multiselect = [
                                    n for n in pending_models
                                    if tune_outcomes[n]["after"][
                                        primary_metric
                                    ] > tune_outcomes[n]["before"][
                                        primary_metric
                                    ]
                                ]
                            else:
                                st.session_state.apply_tuned_multiselect = [
                                    n
                                    for n in (
                                        st.session_state
                                        .apply_tuned_multiselect
                                    )
                                    if n in pending_models
                                ]

                            st.caption(
                                "Applying a tuned model replaces the "
                                "current one, so the Prediction Diagram, "
                                "Cross-Validation and Leaderboard below "
                                "use the tuned version. Models that "
                                f"improved {primary_metric} are "
                                "pre-selected."
                            )

                            apply_choice = st.multiselect(
                                "Use the tuned version of:",
                                options=pending_models,
                                key="apply_tuned_multiselect"
                            )

                            if st.button(
                                "Apply Selected Tuned Models",
                                key="apply_tuned_btn",
                                disabled=not apply_choice
                            ):

                                for n in apply_choice:

                                    o = st.session_state.tuning_outcomes[n]

                                    st.session_state.trained_models[n] = (
                                        o["tuned_model"]
                                    )
                                    st.session_state.predictions_store[n] = (
                                        o["tuned_pred"]
                                    )
                                    st.session_state.best_params_store[n] = (
                                        o["best_params"]
                                    )
                                    o["applied"] = True

                                # Models changed, so earlier CV scores
                                # no longer match them.
                                st.session_state.cv_results = {}
                                st.session_state.cv_config = None

                                st.rerun()

            # -------------------------------------------
            # PREDICTION DIAGRAM (shown after training)
            # -------------------------------------------

            if st.session_state.trained_models:

                st.divider()

                st.subheader("Prediction Diagram")

                chosen_viz = st.selectbox(
                    "Select Model to Visualize",
                    options=list(
                        st.session_state.trained_models.keys()
                    ),
                    key="viz_model_selectbox"
                )

                y_test_val = st.session_state.y_test
                y_pred_val = (
                    st.session_state.predictions_store[chosen_viz]
                )
                prob_type_val = st.session_state.model_problem_type

                fig, ax = plt.subplots(figsize=(8, 4.5))

                if prob_type_val == "Regression":

                    ax.scatter(
                        y_test_val, y_pred_val, alpha=0.7,
                        color="teal", edgecolors="k"
                    )

                    min_v = min(min(y_test_val), min(y_pred_val))
                    max_v = max(max(y_test_val), max(y_pred_val))

                    ax.plot(
                        [min_v, max_v], [min_v, max_v],
                        color="red", linestyle="--", lw=2,
                        label="Ideal Fit"
                    )

                    ax.set_xlabel("Actual Values")
                    ax.set_ylabel("Predicted Values")
                    ax.set_title(
                        f"Actual vs Predicted — {chosen_viz}"
                    )
                    ax.legend()

                else:

                    cm = confusion_matrix(y_test_val, y_pred_val)

                    sns.heatmap(
                        cm, annot=True, fmt="d", cmap="Blues",
                        ax=ax
                    )

                    ax.set_xlabel("Predicted Label")
                    ax.set_ylabel("True Label")
                    ax.set_title(
                        f"Confusion Matrix — {chosen_viz}"
                    )

                st.pyplot(fig)

                plt.close(fig)

            # -------------------------------------------
            # CROSS-VALIDATION
            # Runs on the training split only; the test set
            # stays untouched.
            # -------------------------------------------

            if st.session_state.trained_models:

                st.divider()

                st.subheader("Cross-Validation")

                cv_problem_type = st.session_state.model_problem_type
                cv_metric_map = get_metric_map(cv_problem_type)
                cv_trained_names = list(
                    st.session_state.trained_models.keys()
                )

                cv_col1, cv_col2 = st.columns([1, 2])

                with cv_col1:

                    cv_folds = st.slider(
                        "Number of Folds (K):",
                        min_value=2,
                        max_value=10,
                        value=5,
                        key="cv_folds_slider",
                        help=(
                            "The training data is split into K parts. "
                            "Each model is trained K times, each time "
                            "validating on a different part."
                        )
                    )

                with cv_col2:

                    cv_selected_models = st.multiselect(
                        "Models to cross-validate:",
                        options=cv_trained_names,
                        default=cv_trained_names
                    )

                run_cv_clicked = st.button(
                    " Run Cross-Validation",
                    type="primary",
                    key="run_cv_btn",
                    disabled=not cv_selected_models
                )

                if run_cv_clicked:

                    X_cv = st.session_state.cv_X_train
                    y_cv = st.session_state.cv_y_train
                    prep_cv = st.session_state.cv_preprocessor

                    if X_cv is None or y_cv is None or prep_cv is None:

                        st.error(
                            "Training data not found. Please run the "
                            "Train-Test pipeline again."
                        )

                    else:

                        if cv_problem_type == "Classification":
                            max_folds = int(
                                pd.Series(y_cv).value_counts().min()
                            )
                            fold_limit_msg = (
                                "The smallest class in the training "
                                f"data has only {max_folds} sample(s), "
                                "so K cannot be larger than that."
                            )
                        else:
                            max_folds = len(y_cv)
                            fold_limit_msg = (
                                "K cannot be larger than the number "
                                "of training rows."
                            )

                        if cv_folds > max_folds:

                            st.error(
                                f"Cannot use K = {cv_folds}. "
                                + fold_limit_msg
                                + " Lower the number of folds."
                            )

                        else:

                            new_cv_results = {}
                            cv_failures = []

                            cv_progress = st.progress(
                                0.0, text="Starting cross-validation..."
                            )

                            for cv_idx, cv_name in enumerate(
                                cv_selected_models
                            ):

                                cv_progress.progress(
                                    cv_idx / len(cv_selected_models),
                                    text=f"Cross-validating {cv_name}..."
                                )

                                try:

                                    new_cv_results[cv_name] = (
                                        run_model_cross_validation(
                                            st.session_state
                                            .trained_models[cv_name],
                                            prep_cv, X_cv, y_cv,
                                            cv_problem_type, cv_folds
                                        )
                                    )

                                except Exception as cv_error:

                                    cv_failures.append(
                                        f"{cv_name}: {cv_error}"
                                    )

                            cv_progress.empty()

                            st.session_state.cv_results = new_cv_results
                            st.session_state.cv_config = {
                                "folds": cv_folds,
                                "problem_type": cv_problem_type
                            }

                            if cv_failures:

                                st.warning(
                                    "Cross-validation failed for:\n\n"
                                    + "\n\n".join(cv_failures)
                                )

                cv_config = st.session_state.cv_config
                cv_results = st.session_state.cv_results

                cv_available = bool(
                    cv_results
                    and cv_config
                    and cv_config["problem_type"] == cv_problem_type
                )

                if cv_available:

                    st.markdown(
                        f"###  Cross-Validation Results "
                        f"({cv_config['folds']}-fold)"
                    )

                    cv_rows = []

                    for cv_name, cv_res in cv_results.items():

                        cv_row = {"Model": cv_name}

                        for metric_name in cv_metric_map:

                            fold_vals = cv_res["scores"][metric_name]

                            cv_row[metric_name] = (
                                f"{fold_vals.mean():.4f} "
                                f"\u00b1 {fold_vals.std():.4f}"
                            )

                        cv_row["Avg Fit Time (s)"] = round(
                            cv_res["fit_time"], 3
                        )

                        cv_rows.append(cv_row)

                    st.dataframe(
                        pd.DataFrame(cv_rows),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.caption(
                        "Values are mean \u00b1 standard deviation "
                        "across folds. A small standard deviation "
                        "means the model performs consistently."
                    )

                    plot_metric = st.selectbox(
                        "Metric to plot (fold-by-fold):",
                        options=list(cv_metric_map.keys()),
                        key="cv_plot_metric_" + cv_problem_type
                    )

                    fig, ax = plt.subplots(
                        figsize=(8, max(3.5, 0.55 * len(cv_results)))
                    )

                    box_df = pd.DataFrame([
                        {"Model": n, plot_metric: v}
                        for n, res in cv_results.items()
                        for v in res["scores"][plot_metric]
                    ])

                    sns.boxplot(
                        data=box_df,
                        x=plot_metric,
                        y="Model",
                        color="lightseagreen",
                        ax=ax
                    )

                    ax.set_title(
                        f"{plot_metric} across "
                        f"{cv_config['folds']} folds"
                    )

                    st.pyplot(fig)

                    plt.close(fig)

            # -------------------------------------------
            # MODEL COMPARISON & LEADERBOARD
            # -------------------------------------------

            if st.session_state.trained_models:

                st.divider()

                st.subheader("Model Comparison & Leaderboard")

                lb_problem_type = st.session_state.model_problem_type
                lb_metric_map = get_metric_map(lb_problem_type)
                lb_metric_names = list(lb_metric_map.keys())

                lb_col1, lb_col2 = st.columns(2)

                with lb_col1:

                    rank_metric = st.selectbox(
                        "Rank models by:",
                        options=lb_metric_names,
                        key="lb_rank_metric_" + lb_problem_type
                    )

                with lb_col2:

                    basis_options = ["Test Set"]

                    if cv_available:
                        basis_options.append("Cross-Validation")

                    rank_basis = st.radio(
                        "Ranking basis:",
                        options=basis_options,
                        horizontal=True,
                        key="lb_rank_basis_" + str(len(basis_options)),
                        help=(
                            "Test Set uses the held-out 20% split. "
                            "Cross-Validation uses the mean score "
                            "across folds (run it above first)."
                        )
                    )

                lb_rows = []

                for lb_name in st.session_state.trained_models:

                    lb_metrics = compute_test_metrics(
                        lb_problem_type,
                        st.session_state.y_test,
                        st.session_state.predictions_store[lb_name]
                    )

                    lb_row = {"Model": lb_name}
                    lb_row.update(lb_metrics)

                    if cv_available:

                        cv_entry = cv_results.get(lb_name)

                        if cv_entry is not None:
                            cv_vals = cv_entry["scores"][rank_metric]
                            lb_row[f"CV {rank_metric} (mean)"] = (
                                float(cv_vals.mean())
                            )
                            lb_row[f"CV {rank_metric} (std)"] = (
                                float(cv_vals.std())
                            )
                        else:
                            lb_row[f"CV {rank_metric} (mean)"] = np.nan
                            lb_row[f"CV {rank_metric} (std)"] = np.nan

                    lb_rows.append(lb_row)

                leaderboard = pd.DataFrame(lb_rows)

                if rank_basis == "Cross-Validation":
                    sort_col = f"CV {rank_metric} (mean)"
                else:
                    sort_col = rank_metric

                leaderboard = leaderboard.sort_values(
                    by=sort_col,
                    ascending=(rank_metric in LOWER_IS_BETTER_METRICS),
                    na_position="last"
                ).reset_index(drop=True)

                leaderboard.insert(
                    0, "Rank", range(1, len(leaderboard) + 1)
                )

                top_row = leaderboard.iloc[0]

                st.success(
                    f"Best model by {rank_metric} "
                    f"({rank_basis}): **{top_row['Model']}** "
                    f"({top_row[sort_col]:.4f})"
                )

                number_cols = [
                    c for c in leaderboard.columns
                    if c not in ("Rank", "Model")
                ]

                best_style = (
                    "background-color: #1f7a4d; color: white; "
                    "font-weight: bold"
                )

                styled_lb = leaderboard.style.format(
                    {c: "{:.4f}" for c in number_cols},
                    na_rep="-"
                )

                higher_cols = [
                    c for c in number_cols
                    if c not in LOWER_IS_BETTER_METRICS
                    and not c.endswith("(std)")
                    and not any(
                        c == f"CV {m} (mean)"
                        for m in LOWER_IS_BETTER_METRICS
                    )
                ]

                lower_cols = [
                    c for c in number_cols
                    if c in LOWER_IS_BETTER_METRICS
                    or any(
                        c == f"CV {m} (mean)"
                        for m in LOWER_IS_BETTER_METRICS
                    )
                    or c.endswith("(std)")
                ]

                if higher_cols:
                    styled_lb = styled_lb.highlight_max(
                        subset=higher_cols, props=best_style
                    )

                if lower_cols:
                    styled_lb = styled_lb.highlight_min(
                        subset=lower_cols, props=best_style
                    )

                st.dataframe(
                    styled_lb,
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Green cells mark the best value in each column "
                    "(highest for Accuracy / Precision / Recall / F1 / "
                    "R2, lowest for RMSE / MAE / CV std)."
                )

                # ---- comparison chart ----

                chart_df = leaderboard.dropna(subset=[sort_col])

                fig, ax = plt.subplots(
                    figsize=(8, max(3.5, 0.55 * len(chart_df)))
                )

                err_values = None

                if rank_basis == "Cross-Validation":
                    err_values = chart_df[
                        f"CV {rank_metric} (std)"
                    ].values

                bars = ax.barh(
                    chart_df["Model"],
                    chart_df[sort_col],
                    xerr=err_values,
                    color="teal",
                    edgecolor="k",
                    capsize=3
                )

                ax.invert_yaxis()
                ax.set_xlabel(f"{rank_metric} ({rank_basis})")
                ax.set_title(f"Model Comparison — {rank_metric}")

                for bar, val in zip(bars, chart_df[sort_col]):
                    ax.text(
                        bar.get_width(),
                        bar.get_y() + bar.get_height() / 2,
                        f" {val:.3f}",
                        va="center",
                        fontsize=8
                    )

                st.pyplot(fig)

                plt.close(fig)

                st.download_button(
                    " Download Leaderboard (CSV)",
                    data=leaderboard.to_csv(index=False).encode("utf-8"),
                    file_name="model_leaderboard.csv",
                    mime="text/csv",
                    key="download_leaderboard_btn"
                )


# ============================================================
# NO DATA MESSAGE
# ============================================================

else:

    st.markdown(
        """
        ##  Welcome!

        Start by uploading a **dataset** (CSV, Excel, or
        JSON) from the sidebar.

        ### The system can then:

         **Understand Data**

        View rows, columns, data types, missing values
        and statistics.

         **Clean Data**

        Edit cells, delete rows, delete columns,
        rename columns, and run automated detection of
        missing values, duplicates, outliers and messy
        text/NLP columns — with recommendations you
        review before anything is applied.

         **Perform EDA**

        Generate distributions, categorical charts,
        correlation matrices, boxplots and missing-value
        visualizations.

         **Download**

        Download your edited and cleaned dataset as CSV.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Automated Data Science System | "
    "Python + Pandas + Streamlit"
)