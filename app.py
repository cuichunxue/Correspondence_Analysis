"""Multiple Correspondence Analysis (MCA) Web Application."""

import io
import json
import traceback

import numpy as np
import pandas as pd
import prince
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB


@app.route("/")
def index():
    return render_template("index.html")


def parse_input_data(text: str, separator: str) -> pd.DataFrame:
    """Parse pasted text or CSV content into a DataFrame."""
    sep_map = {"tab": "\t", "comma": ",", "semicolon": ";", "space": r"\s+"}
    sep = sep_map.get(separator, ",")

    df = pd.read_csv(
        io.StringIO(text.strip()),
        sep=sep,
        engine="python" if sep == r"\s+" else "c",
    )
    return df


def run_mca(df: pd.DataFrame, n_components: int, columns: list[str]) -> dict:
    """Run MCA and return results as JSON-serializable dict."""
    subset = df[columns].copy()

    # Convert all columns to string (categorical)
    for col in subset.columns:
        subset[col] = subset[col].astype(str)

    n_components = min(n_components, len(subset.columns) - 1, len(subset) - 1)
    if n_components < 2:
        n_components = 2

    mca = prince.MCA(n_components=n_components, random_state=42)
    mca = mca.fit(subset)

    # Row coordinates
    row_coords = mca.row_coordinates(subset)
    row_coords.columns = [f"Dim{i+1}" for i in range(row_coords.shape[1])]

    # Column coordinates
    col_coords = mca.column_coordinates(subset)
    col_coords.columns = [f"Dim{i+1}" for i in range(col_coords.shape[1])]

    # Eigenvalues and explained inertia
    eigenvalues = list(mca.eigenvalues_)
    explained_inertia = list(mca.percentage_of_variance_)

    # Build row points data
    row_points = []
    for i, (idx, row) in enumerate(row_coords.iterrows()):
        label = str(df.index[i]) if df.index.name else str(i)
        point = {"label": label, "type": "row"}
        for dim in row_coords.columns:
            point[dim] = float(row[dim])
        row_points.append(point)

    # Build column (category) points data
    col_points = []
    for idx, row in col_coords.iterrows():
        point = {"label": str(idx), "type": "column"}
        for dim in col_coords.columns:
            point[dim] = float(row[dim])
        col_points.append(point)

    # Contribution of columns
    contributions = None
    try:
        contrib = mca.column_contributions_
        contrib.columns = [f"Dim{i+1}" for i in range(contrib.shape[1])]
        contributions = contrib.reset_index().to_dict(orient="records")
    except Exception:
        pass

    return {
        "row_points": row_points,
        "col_points": col_points,
        "eigenvalues": eigenvalues,
        "explained_inertia": explained_inertia,
        "n_components": n_components,
        "contributions": contributions,
    }


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Analyze data with MCA."""
    try:
        if "file" in request.files and request.files["file"].filename:
            file = request.files["file"]
            separator = request.form.get("separator", "comma")
            text = file.read().decode("utf-8-sig")
        else:
            data = request.get_json()
            text = data.get("text", "")
            separator = data.get("separator", "comma")

        if not text.strip():
            return jsonify({"error": "データが入力されていません。"}), 400

        df = parse_input_data(text, separator)

        if len(df.columns) < 2:
            return jsonify({"error": "2列以上のデータが必要です。"}), 400
        if len(df) < 3:
            return jsonify({"error": "3行以上のデータが必要です。"}), 400

        columns_param = request.form.get("columns") or (
            data.get("columns") if "data" in dir() else None
        )
        if columns_param:
            columns = json.loads(columns_param) if isinstance(columns_param, str) else columns_param
        else:
            columns = list(df.columns)

        n_components_raw = request.form.get("n_components") or (
            data.get("n_components") if "data" in dir() else None
        )
        n_components = int(n_components_raw) if n_components_raw else 5

        result = run_mca(df, n_components, columns)
        result["columns"] = list(df.columns)
        result["shape"] = list(df.shape)

        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"解析エラー: {str(e)}"}), 400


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
    app.run(debug=True, host="0.0.0.0", port=5000)
