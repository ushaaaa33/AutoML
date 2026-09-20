import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import ast
import re
import operator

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


# ============================================================
# HELPER FUNCTIONS
# ============================================================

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
        use_container_width=True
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

                st.error(
                    "The uploaded dataset is empty."
                )

            elif uploaded_df.shape[1] == 0:

                st.error(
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

                st.success(
                    "Dataset uploaded successfully!"
                )

                if note:

                    st.info(note)

        except Exception as e:

            st.error(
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

    tab1, tab2, tab3 = st.tabs(
        [
            "Data",
            " Edit & Clean",
            " EDA"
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
            use_container_width=True,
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
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Statistical Summary")

        st.dataframe(
            df.describe(
                include="all"
            ).transpose(),
            use_container_width=True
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
            use_container_width=True,
            num_rows="dynamic",
            key="data_editor"
        )

        if st.button(
            " Apply Cell/Row Edits",
            use_container_width=True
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
            use_container_width=True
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
            use_container_width=True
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
            use_container_width=True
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
        # CALCULATED COLUMN
        # ----------------------------------------------------

        st.subheader(" Calculated Column")

        st.write(
            "Create a new column using a formula based on "
            "existing numerical columns."
        )

        st.info(
            "Reference columns by their exact name (spaces are "
            "fine). Supported operators: `+`  `-`  `*`  `/`  "
            "`%`  `**`  and parentheses `()`. Examples: "
            "`Unit Price * Quantity`, `Revenue - Cost`, "
            "`(Sales - Cost) / Sales`."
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
                use_container_width=True,
                hide_index=True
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
            use_container_width=True
        ):

            new_df, calc_warnings, calc_error = (
                create_calculated_column(
                    df, calc_col_name_input, calc_formula_input
                )
            )

            if calc_error:

                st.error(calc_error)

            else:

                created_column_name = calc_col_name_input.strip()

                st.session_state.df = new_df

                reset_cleaning_state()

                st.session_state.calc_col_result = {
                    "column": created_column_name,
                    "formula": calc_formula_input.strip(),
                    "warnings": calc_warnings,
                    "preview": new_df[
                        [created_column_name]
                    ].head(5).to_dict(orient="split"),
                }

                st.rerun()

        # ----------------------------------------------------
        # CALCULATED COLUMN RESULT (shown after creation)
        # ----------------------------------------------------

        if st.session_state.calc_col_result is not None:

            calc_result = st.session_state.calc_col_result

            st.success(
                f"Column '{calc_result['column']}' created "
                f"successfully using: {calc_result['formula']}"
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
                use_container_width=True,
                hide_index=True
            )

            if st.button(
                "Dismiss Preview",
                use_container_width=True,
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
                use_container_width=True
            )

        with clear_col:

            clear_results = st.button(
                "Clear",
                use_container_width=True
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
                    use_container_width=True,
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
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "No changes were applied — every issue was "
                    "left as-is."
                )

            if st.button(
                "Dismiss Summary",
                use_container_width=True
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
            use_container_width=True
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
            use_container_width=True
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

        eda_tab1, eda_tab2, eda_tab3 = st.tabs(
            [
                " Univariate",
                " Bivariate",
                " Multivariate"
            ]
        )

        # ----------------------------------------------------
        # UNIVARIATE ANALYSIS
        # ----------------------------------------------------

        with eda_tab1:

            st.caption(
                "Look at one column at a time — its "
                "distribution, spread, and outliers."
            )

            st.subheader("Numerical Columns")

            if numerical_columns:

                selected_numeric = st.selectbox(
                    "Select numerical column",
                    numerical_columns,
                    key="uni_numeric_col"
                )

                fig, ax = plt.subplots(
                    figsize=(8, 4)
                )

                sns.histplot(
                    df[selected_numeric].dropna(),
                    kde=True,
                    ax=ax
                )

                ax.set_title(
                    f"Distribution of {selected_numeric}"
                )

                ax.set_xlabel(
                    selected_numeric
                )

                ax.set_ylabel(
                    "Frequency"
                )

                st.pyplot(fig)

                plt.close(fig)

                stats_series = df[selected_numeric].dropna()

                stats_table = pd.DataFrame({
                    "Statistic": [
                        "Mean", "Median", "Std Dev",
                        "Skewness", "Kurtosis"
                    ],
                    "Value": [
                        stats_series.mean(),
                        stats_series.median(),
                        stats_series.std(),
                        stats_series.skew(),
                        stats_series.kurt()
                    ]
                })

                st.dataframe(
                    stats_table,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "No numerical columns available."
                )


            st.divider()

            st.subheader(" Categorical Columns")

            if categorical_columns:

                selected_categorical = st.selectbox(
                    "Select categorical column",
                    categorical_columns,
                    key="uni_categorical_col"
                )

                counts = (
                    df[selected_categorical]
                    .astype(str)
                    .value_counts()
                    .head(15)
                )

                fig, ax = plt.subplots(
                    figsize=(9, 5)
                )

                counts.plot(
                    kind="bar",
                    ax=ax
                )

                ax.set_title(
                    f"Distribution of {selected_categorical}"
                )

                ax.set_xlabel(
                    selected_categorical
                )

                ax.set_ylabel(
                    "Count"
                )

                plt.xticks(
                    rotation=45
                )

                st.pyplot(fig)

                plt.close(fig)

            else:

                st.info(
                    "No categorical columns available."
                )


            st.divider()

            st.subheader(" Outlier Visualization")

            if numerical_columns:

                selected_box_column = st.selectbox(
                    "Select column for boxplot",
                    numerical_columns,
                    key="boxplot_column"
                )

                fig, ax = plt.subplots(
                    figsize=(8, 3)
                )

                sns.boxplot(
                    x=df[selected_box_column],
                    ax=ax
                )

                ax.set_title(
                    f"Boxplot of {selected_box_column}"
                )

                st.pyplot(fig)

                plt.close(fig)

            else:

                st.info(
                    "No numerical columns available."
                )


            st.divider()

            st.subheader(" Missing Values")

            missing_data = (
                df.isnull()
                .sum()
                .sort_values(
                    ascending=False
                )
            )

            missing_data = missing_data[
                missing_data > 0
            ]

            if len(missing_data) > 0:

                fig, ax = plt.subplots(
                    figsize=(9, 4)
                )

                missing_data.plot(
                    kind="bar",
                    ax=ax
                )

                ax.set_title(
                    "Missing Values by Column"
                )

                ax.set_xlabel(
                    "Column"
                )

                ax.set_ylabel(
                    "Missing Values"
                )

                plt.xticks(
                    rotation=45
                )

                st.pyplot(fig)

                plt.close(fig)

            else:

                st.success(
                    "There are no missing values."
                )

        # ----------------------------------------------------
        # BIVARIATE ANALYSIS
        # ----------------------------------------------------

        with eda_tab2:

            st.caption(
                "Look at the relationship between two columns "
                "at a time."
            )

            st.subheader(" Numerical vs Numerical")

            if len(numerical_columns) >= 2:

                biv_col1, biv_col2 = st.columns(2)

                with biv_col1:

                    x_column = st.selectbox(
                        "X-axis",
                        numerical_columns,
                        key="biv_num_x"
                    )

                with biv_col2:

                    y_options = [
                        col for col in numerical_columns
                        if col != x_column
                    ]

                    y_column = st.selectbox(
                        "Y-axis",
                        y_options,
                        key="biv_num_y"
                    )

                fig, ax = plt.subplots(
                    figsize=(8, 5)
                )

                sns.scatterplot(
                    data=df,
                    x=x_column,
                    y=y_column,
                    ax=ax
                )

                ax.set_title(
                    f"{x_column} vs {y_column}"
                )

                st.pyplot(fig)

                plt.close(fig)

            else:

                st.info(
                    "At least two numerical columns are "
                    "required for this analysis."
                )


            st.divider()

            st.subheader(" Categorical vs Numerical")

            if categorical_columns and numerical_columns:

                biv_col3, biv_col4 = st.columns(2)

                with biv_col3:

                    cat_column = st.selectbox(
                        "Categorical column",
                        categorical_columns,
                        key="biv_cat_col"
                    )

                with biv_col4:

                    num_column = st.selectbox(
                        "Numerical column",
                        numerical_columns,
                        key="biv_num_col"
                    )

                top_categories = (
                    df[cat_column]
                    .astype(str)
                    .value_counts()
                    .head(10)
                    .index
                )

                filtered_df = df[
                    df[cat_column].astype(str).isin(
                        top_categories
                    )
                ]

                fig, ax = plt.subplots(
                    figsize=(9, 5)
                )

                sns.boxplot(
                    data=filtered_df,
                    x=cat_column,
                    y=num_column,
                    ax=ax
                )

                ax.set_title(
                    f"{num_column} by {cat_column}"
                )

                plt.xticks(
                    rotation=45
                )

                st.pyplot(fig)

                plt.close(fig)

                if df[cat_column].nunique() > 10:

                    st.caption(
                        "Showing the top 10 most frequent "
                        "categories."
                    )

            else:

                st.info(
                    "At least one categorical and one "
                    "numerical column are required for this "
                    "analysis."
                )


            st.divider()

            st.subheader(" Categorical vs Categorical")

            if len(categorical_columns) >= 2:

                biv_col5, biv_col6 = st.columns(2)

                with biv_col5:

                    cat_col_1 = st.selectbox(
                        "First categorical column",
                        categorical_columns,
                        key="biv_cat_1"
                    )

                with biv_col6:

                    cat_options_2 = [
                        col for col in categorical_columns
                        if col != cat_col_1
                    ]

                    cat_col_2 = st.selectbox(
                        "Second categorical column",
                        cat_options_2,
                        key="biv_cat_2"
                    )

                top_1 = (
                    df[cat_col_1]
                    .astype(str)
                    .value_counts()
                    .head(10)
                    .index
                )

                top_2 = (
                    df[cat_col_2]
                    .astype(str)
                    .value_counts()
                    .head(10)
                    .index
                )

                filtered_df = df[
                    df[cat_col_1].astype(str).isin(top_1) &
                    df[cat_col_2].astype(str).isin(top_2)
                ]

                cross_tab = pd.crosstab(
                    filtered_df[cat_col_1],
                    filtered_df[cat_col_2]
                )

                fig, ax = plt.subplots(
                    figsize=(9, 5)
                )

                sns.heatmap(
                    cross_tab,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    ax=ax
                )

                ax.set_title(
                    f"{cat_col_1} vs {cat_col_2}"
                )

                st.pyplot(fig)

                plt.close(fig)

                if (
                    df[cat_col_1].nunique() > 10
                    or df[cat_col_2].nunique() > 10
                ):

                    st.caption(
                        "Showing the top 10 most frequent "
                        "categories per column."
                    )

            else:

                st.info(
                    "At least two categorical columns are "
                    "required for this analysis."
                )

        # ----------------------------------------------------
        # MULTIVARIATE ANALYSIS
        # ----------------------------------------------------

        with eda_tab3:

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
                        use_container_width=True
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