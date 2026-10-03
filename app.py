"""Multiple Correspondence Analysis (MCA) Web Application."""

import csv
import io
import json
import logging
import os
import warnings

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from scipy import linalg, sparse
from werkzeug.exceptions import HTTPException

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB
app.json.sort_keys = False

logger = logging.getLogger(__name__)

SEPARATORS = {"tab": "\t", "comma": ",", "semicolon": ";", "space": r"\s+"}
MISSING_LABEL = "(欠損)"
MAX_COMPONENTS = 50
# The Burt matrix is K x K and dense, so cap K to keep memory/time bounded.
MAX_CATEGORIES = 3000
EIGEN_TOL = 1e-10


class InputError(ValueError):
    """An error caused by user input; its message is safe to show to the user."""


@app.route("/")
def index():
    return render_template("index.html")


def decode_bytes(raw: bytes) -> str:
    """Decode uploaded bytes, falling back to CP932 (Shift_JIS) for Excel-exported CSVs."""
    for encoding in ("utf-8-sig", "cp932"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise InputError("文字コードを判別できません。UTF-8 または Shift_JIS で保存してください。")


def parse_input_data(text: str, separator: str) -> pd.DataFrame:
    """Parse pasted text or CSV content into a DataFrame of stripped strings."""
    sep = SEPARATORS.get(separator, ",")
    try:
        with warnings.catch_warnings():
            # With index_col=False pandas only *warns* and drops extra fields; make it fatal.
            warnings.simplefilter("error", pd.errors.ParserWarning)
            df = pd.read_csv(
                io.StringIO(text.strip()),
                sep=sep,
                engine="python" if sep == r"\s+" else "c",
                dtype=str,
                keep_default_na=False,
                index_col=False,
                skip_blank_lines=True,
            )
    except (pd.errors.ParserError, pd.errors.ParserWarning) as e:
        raise InputError(f"データの形式が不正です（ヘッダーより列数が多い行があります）: {e}") from e
    except pd.errors.EmptyDataError as e:
        raise InputError("データが空です。") from e
    except csv.Error as e:
        raise InputError(f"データの形式が不正です: {e}") from e

    df.columns = [str(c).strip() for c in df.columns]
    # Short rows come back as NaN even with keep_default_na=False; treat them as empty cells.
    return df.fillna("").apply(lambda s: s.str.strip())


def _parse_n_components(raw) -> int:
    if raw is None or raw == "":
        return 5
    try:
        value = int(float(raw))
    except (TypeError, ValueError, OverflowError):
        raise InputError("次元数は整数で指定してください。")
    if value < 2:
        raise InputError("次元数は2以上を指定してください。")
    return min(value, MAX_COMPONENTS)


def _resolve_columns(df: pd.DataFrame, columns_raw, indices_raw) -> list[str]:
    """Resolve selected columns from indices (preferred) or names; dedupe, keep order."""
    all_cols = list(df.columns)

    def load(raw):
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                raise InputError("列指定の形式が不正です。")
        if not isinstance(raw, list):
            raise InputError("列指定はリストで指定してください。")
        return raw

    if indices_raw not in (None, "", []):
        indices = load(indices_raw)
        if not all(isinstance(i, int) and not isinstance(i, bool) for i in indices):
            raise InputError("列番号は整数で指定してください。")
        bad = [i for i in indices if not 0 <= i < len(all_cols)]
        if bad:
            raise InputError(
                f"列番号が範囲外です: {bad}（データは{len(all_cols)}列）。区切り文字を確認してください。"
            )
        selected = [all_cols[i] for i in indices]
    elif columns_raw not in (None, "", []):
        names = load(columns_raw)
        if not all(isinstance(c, str) for c in names):
            raise InputError("列名は文字列で指定してください。")
        names = [c.strip() for c in names]
        missing = [c for c in names if c not in all_cols]
        if missing:
            raise InputError(f"存在しない列: {', '.join(missing)}")
        selected = names
    else:
        selected = all_cols

    return list(dict.fromkeys(selected))


def _build_indicator(subset: pd.DataFrame):
    """Return the sparse indicator matrix Z plus per-category variable/value metadata."""
    n, n_vars = subset.shape
    codes, variables, values, offset = [], [], [], 0
    for col in subset.columns:
        cat = pd.Categorical(subset[col])
        codes.append(cat.codes.astype(np.int64) + offset)
        variables.extend([col] * len(cat.categories))
        values.extend(str(v) for v in cat.categories)
        offset += len(cat.categories)
    cols = np.concatenate(codes)
    rows = np.tile(np.arange(n), n_vars)
    z = sparse.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(n, offset))
    return z, variables, values


def run_mca(df: pd.DataFrame, n_components: int, columns: list[str]) -> dict:
    """Run an exact MCA via eigendecomposition of the Burt matrix.

    With indicator matrix Z (n x K), J variables and column masses c = colsum(Z) / (nJ),
    the principal inertias are the eigenvalues of
        M = D_c^-1/2 (Z'Z / (nJ^2)) D_c^-1/2 - sqrt(c) sqrt(c)'.
    Column principal coordinates are G = D_c^-1/2 V L^1/2 and row principal coordinates
    are F = (Z / J) D_c^-1/2 V (the trivial direction sqrt(c) is orthogonal to V).
    """
    warnings = []
    subset = df[columns].replace("", MISSING_LABEL)

    n_missing = int((subset == MISSING_LABEL).to_numpy().sum())
    if n_missing:
        warnings.append(f"欠損セル{n_missing}個を「{MISSING_LABEL}」カテゴリとして扱いました。")

    nunique = subset.nunique()
    constant = [c for c in subset.columns if nunique[c] < 2]
    if constant:
        warnings.append(f"値が1種類しかない列を除外しました: {', '.join(constant)}")
        subset = subset.drop(columns=constant)

    n, n_vars = subset.shape
    if n_vars < 2:
        raise InputError("2種類以上の値を持つ列が2列以上必要です。")

    n_categories = int(nunique[subset.columns].sum())
    if n_categories > MAX_CATEGORIES:
        worst = nunique[subset.columns].sort_values(ascending=False).head(3)
        detail = ", ".join(f"{c}({v})" for c, v in worst.items())
        raise InputError(
            f"カテゴリ数が多すぎます（{n_categories} > {MAX_CATEGORIES}）。"
            f"ID列など値の種類が多い列を除外してください。多い列: {detail}"
        )

    z, variables, values = _build_indicator(subset)
    col_sums = np.asarray(z.sum(axis=0)).ravel()
    masses = col_sums / (n * n_vars)
    inv_sqrt_m = 1.0 / np.sqrt(masses)

    # Scale the sparse indicator before forming the Burt matrix to avoid dense K x K temporaries.
    z_scaled = z @ sparse.diags(inv_sqrt_m / (n_vars * np.sqrt(n)))
    m = (z_scaled.T @ z_scaled).toarray()
    sqrt_m = np.sqrt(masses)
    m -= sqrt_m[:, None] * sqrt_m[None, :]

    # Only the leading eigenpairs are needed; MCA has at most K - J non-trivial axes.
    n_components = min(n_components, n_categories - n_vars, n - 1)
    k = max(n_components, 1)
    eigvals, eigvecs = linalg.eigh(
        m, subset_by_index=[n_categories - k, n_categories - 1], overwrite_a=True, check_finite=False
    )
    eigvals, eigvecs = eigvals[::-1], eigvecs[:, ::-1]

    n_components = int((eigvals > EIGEN_TOL).sum())
    if n_components < 2:
        raise InputError("データの多様性が不足しており、2次元以上の解析ができません。行数やカテゴリを増やしてください。")

    eigvals = eigvals[:n_components]
    eigvecs = eigvecs[:, :n_components]
    # Deterministic sign: largest-magnitude loading of each axis is positive.
    signs = np.sign(eigvecs[np.abs(eigvecs).argmax(axis=0), np.arange(n_components)])
    eigvecs = eigvecs * np.where(signs == 0, 1, signs)

    std_cols = eigvecs * inv_sqrt_m[:, None]
    col_coords = std_cols * np.sqrt(eigvals)
    row_coords = np.asarray(z @ std_cols) / n_vars
    contributions = masses[:, None] * col_coords**2 / eigvals

    total_inertia = n_categories / n_vars - 1
    explained = eigvals / total_inertia * 100

    def as_list(arr):
        return np.round(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), 6).tolist()

    return {
        "dims": [f"Dim{i + 1}" for i in range(n_components)],
        "n_components": n_components,
        "eigenvalues": as_list(eigvals),
        "explained_inertia": as_list(explained),
        "cumulative_inertia": as_list(np.cumsum(explained)),
        "total_inertia": round(float(total_inertia), 6),
        "rows": {
            "labels": [str(i + 1) for i in range(n)],
            "coords": as_list(row_coords),
        },
        "categories": {
            "labels": [f"{var}: {val}" for var, val in zip(variables, values)],
            "variables": variables,
            "values": values,
            "coords": as_list(col_coords),
            "contributions": as_list(contributions),
        },
        "used_columns": list(subset.columns),
        "warnings": warnings,
    }


def _read_request():
    """Extract (text, separator, columns, column_indices, n_components) from the request."""
    if request.files or (request.content_type or "").startswith("multipart/"):
        file = request.files.get("file")
        if not file or not file.filename:
            raise InputError("ファイルが選択されていません。")
        form = request.form
        return (
            decode_bytes(file.read()),
            form.get("separator", "comma"),
            form.get("columns"),
            form.get("column_indices"),
            form.get("n_components"),
        )

    data = request.get_json(silent=True)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise InputError("リクエストの形式が不正です。")
    text = data.get("text", "")
    if not isinstance(text, str):
        raise InputError("データはテキストで送信してください。")
    return (
        text,
        data.get("separator", "comma"),
        data.get("columns"),
        data.get("column_indices"),
        data.get("n_components"),
    )


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Analyze data with MCA."""
    try:
        text, separator, columns_raw, indices_raw, n_components_raw = _read_request()
        if not text.strip():
            raise InputError("データが入力されていません。")

        n_components = _parse_n_components(n_components_raw)
        df = parse_input_data(text, separator)

        if len(df.columns) < 2:
            raise InputError("2列以上のデータが必要です。区切り文字を確認してください。")
        if len(df) < 3:
            raise InputError("3行以上のデータが必要です。")

        columns = _resolve_columns(df, columns_raw, indices_raw)
        if len(columns) < 2:
            raise InputError("分析する列を2列以上選択してください。")

        result = run_mca(df, n_components, columns)
        result["columns"] = list(df.columns)
        result["shape"] = [int(df.shape[0]), int(df.shape[1])]
        return jsonify(result)

    except InputError as e:
        return jsonify({"error": str(e)}), 400
    except HTTPException:
        raise
    except Exception:
        logger.exception("Unexpected error during analysis")
        return jsonify({"error": "解析中に予期しないエラーが発生しました。"}), 500


@app.errorhandler(413)
def too_large(_e):
    limit_mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
    return jsonify({"error": f"データが大きすぎます（上限 {limit_mb}MB）。"}), 413


@app.route("/api/sample", methods=["GET"])
def sample_data():
    """Return sample data for demonstration."""
    sample = """性別,年代,飲料,運動習慣
男性,20代,コーヒー,毎日
女性,30代,紅茶,週3回
男性,40代,コーヒー,週1回
女性,20代,ジュース,毎日
男性,30代,水,週3回
女性,40代,紅茶,しない
男性,20代,ジュース,毎日
女性,30代,コーヒー,週1回
男性,40代,水,しない
女性,20代,紅茶,週3回
男性,30代,コーヒー,毎日
女性,40代,水,しない
男性,20代,ジュース,週3回
女性,30代,紅茶,週1回
男性,40代,コーヒー,しない
女性,20代,ジュース,毎日
男性,30代,水,週3回
女性,40代,紅茶,週1回
男性,20代,コーヒー,毎日
女性,30代,ジュース,週1回"""
    return jsonify({"data": sample})


if __name__ == "__main__":
    app.run(
        debug=os.environ.get("FLASK_DEBUG") == "1",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
    )
