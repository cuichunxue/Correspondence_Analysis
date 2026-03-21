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
    df.columns = [c.strip() for c in df.columns]
    return df


def _dim_names(n: int) -> list[str]:
    return [f"Dim{i+1}" for i in range(n)]


def _df_to_points(coords: pd.DataFrame, dims: list[str], labels, extra: dict | None = None) -> list[dict]:
    """Convert a DataFrame of coordinates to a list of point dicts using vectorised access."""
    arr = np.round(coords.values, 6)
    points = []
    for i in range(len(arr)):
        point = {"label": labels[i]}
        if extra:
            point.update(extra)
        for j, dim in enumerate(dims):
            point[dim] = float(arr[i, j])
        points.append(point)
    return points


def run_mca(df: pd.DataFrame, n_components: int, columns: list[str]) -> dict:
    """Run MCA and return results as JSON-serializable dict."""
    subset = df[columns].astype(str)

    max_possible = min(n_components, len(subset.columns) - 1, len(subset) - 1)
    if max_possible < 2:
        raise ValueError("データが小さすぎて2次元以上の解析ができません。列数・行数を増やしてください。")
    n_components = max_possible

    mca = prince.MCA(n_components=n_components, random_state=42)
    mca = mca.fit(subset)

    dims = _dim_names(n_components)

    row_coords = mca.row_coordinates(subset)
    row_coords.columns = dims

    col_coords = mca.column_coordinates(subset)
    col_coords.columns = dims

    eigenvalues = [round(float(v), 6) for v in mca.eigenvalues_]
    explained_inertia = [round(float(v), 6) for v in mca.percentage_of_variance_]

    use_index = bool(df.index.name)
    row_labels = [str(df.index[i]) if use_index else str(i) for i in range(len(row_coords))]
    row_points = _df_to_points(row_coords, dims, row_labels, {"type": "row"})

    col_labels = [str(idx) for idx in col_coords.index]
    col_points = _df_to_points(col_coords, dims, col_labels, {"type": "column"})

    contributions = None
    try:
        contrib = mca.column_contributions_
        contrib.columns = dims
        contrib_labels = [str(idx) for idx in contrib.index]
        contributions = _df_to_points(contrib, dims, contrib_labels)
        for entry in contributions:
            entry["category"] = entry.pop("label")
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
        # Handle file upload (multipart form)
        if request.content_type and "multipart" in request.content_type:
            file = request.files.get("file")
            if not file or not file.filename:
                return jsonify({"error": "ファイルが選択されていません。"}), 400
            text = file.read().decode("utf-8-sig")
            separator = request.form.get("separator", "comma")
            columns_raw = request.form.get("columns")
            n_components_raw = request.form.get("n_components")
        else:
            # Handle JSON body (pasted data)
            data = request.get_json(silent=True) or {}
            text = data.get("text", "")
            separator = data.get("separator", "comma")
            columns_raw = data.get("columns")
            n_components_raw = data.get("n_components")

        if not text.strip():
            return jsonify({"error": "データが入力されていません。"}), 400

        df = parse_input_data(text, separator)

        if len(df.columns) < 2:
            return jsonify({"error": "2列以上のデータが必要です。"}), 400
        if len(df) < 3:
            return jsonify({"error": "3行以上のデータが必要です。"}), 400

        # Determine columns
        if columns_raw:
            if isinstance(columns_raw, str):
                columns = json.loads(columns_raw)
            else:
                columns = list(columns_raw)
        else:
            columns = list(df.columns)

        # Validate columns exist
        missing = [c for c in columns if c not in df.columns]
        if missing:
            return jsonify({"error": f"存在しない列: {', '.join(missing)}"}), 400

        n_components = int(n_components_raw) if n_components_raw else 5

        result = run_mca(df, n_components, columns)
        result["columns"] = list(df.columns)
        result["shape"] = [int(df.shape[0]), int(df.shape[1])]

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
