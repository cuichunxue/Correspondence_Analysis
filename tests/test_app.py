"""API tests including malformed / adversarial inputs."""

import io
import json
import random

import numpy as np
import pandas as pd
import pytest

import app as mca_app


@pytest.fixture()
def client():
    return mca_app.app.test_client()


@pytest.fixture(scope="module")
def sample():
    return mca_app.app.test_client().get("/api/sample").get_json()["data"]


def post(client, **body):
    return client.post("/api/analyze", json=body)


def random_df(n, n_cols, n_levels, seed=0):
    rng = random.Random(seed)
    return pd.DataFrame(
        {f"c{j}": [f"v{rng.randrange(n_levels)}" for _ in range(n)] for j in range(n_cols)}
    )


# ---------- normal operation ----------

def test_sample_uses_all_available_dimensions(client, sample):
    # 13 categories - 4 variables = 9 non-trivial dimensions.
    r = post(client, text=sample, n_components=20)
    assert r.status_code == 200
    j = r.get_json()
    assert j["n_components"] == 9
    assert j["total_inertia"] == pytest.approx(13 / 4 - 1)
    assert j["cumulative_inertia"][-1] == pytest.approx(100, abs=1e-3)
    assert len(j["rows"]["coords"]) == 20
    assert len(j["categories"]["coords"]) == 13


def test_contributions_sum_to_one_per_axis(client, sample):
    j = post(client, text=sample).get_json()
    sums = np.array(j["categories"]["contributions"]).sum(axis=0)
    assert np.allclose(sums, 1, atol=1e-4)


def test_category_metadata_is_explicit(client):
    text = "col__a,col_b\nx__1,y_1\nx__2,y_2\nx__1,y_2\nx__2,y_1"
    j = post(client, text=text).get_json()
    assert j["categories"]["variables"] == ["col__a", "col__a", "col_b", "col_b"]
    assert j["categories"]["values"] == ["x__1", "x__2", "y_1", "y_2"]


def test_results_are_deterministic(client, sample):
    a = post(client, text=sample).get_json()
    b = post(client, text=sample).get_json()
    assert a == b


@pytest.mark.parametrize("shape", [(20, 4, 3), (200, 6, 4), (500, 4, 7), (50, 3, 3)])
def test_matches_prince(shape):
    prince = pytest.importorskip("prince")
    df = random_df(*shape, seed=shape[0])
    r = mca_app.run_mca(df, 8, list(df.columns))
    m = prince.MCA(n_components=r["n_components"], engine="scipy").fit(df)
    assert np.allclose(r["eigenvalues"], m.eigenvalues_, atol=1e-5)
    assert np.allclose(r["explained_inertia"], m.percentage_of_variance_, atol=1e-3)
    # Axis signs are arbitrary, compare magnitudes.
    assert np.allclose(np.abs(r["rows"]["coords"]), np.abs(m.row_coordinates(df).values), atol=1e-5)
    assert np.allclose(
        np.abs(r["categories"]["coords"]), np.abs(m.column_coordinates(df).values), atol=1e-5
    )
    assert np.allclose(r["categories"]["contributions"], m.column_contributions_.values, atol=1e-5)


# ---------- malformed request bodies ----------

@pytest.mark.parametrize("text", [None, 123, ["a"], {"a": 1}])
def test_non_string_text_is_rejected_cleanly(client, text):
    r = post(client, text=text)
    assert r.status_code == 400
    assert "テキスト" in r.get_json()["error"]


def test_json_array_body(client):
    r = client.post("/api/analyze", data="[1,2]", content_type="application/json")
    assert r.status_code == 400


def test_invalid_json_body(client):
    r = client.post("/api/analyze", data="{bad", content_type="application/json")
    assert r.status_code == 400


def test_empty_text(client):
    assert post(client, text="   ").status_code == 400


@pytest.mark.parametrize("value", ["abc", "inf", [], {}, -5, 0, 1, True and "x"])
def test_bad_n_components(client, sample, value):
    r = post(client, text=sample, n_components=value)
    assert r.status_code == 400
    assert "次元数" in r.get_json()["error"]


@pytest.mark.parametrize("value,expected", [(2.7, 2), ("3", 3), (10**12, 9), (None, 5)])
def test_n_components_coercion(client, sample, value, expected):
    r = post(client, text=sample, n_components=value)
    assert r.status_code == 200
    assert r.get_json()["n_components"] == expected


@pytest.mark.parametrize("columns", ["notjson", 5, {"a": 1}, [["性別"]], [1, 2]])
def test_bad_columns(client, sample, columns):
    r = post(client, text=sample, columns=columns)
    assert r.status_code == 400


def test_duplicate_selected_columns_are_deduped(client, sample):
    r = post(client, text=sample, columns=["性別", "性別", "年代"])
    assert r.status_code == 200
    assert r.get_json()["used_columns"] == ["性別", "年代"]


def test_single_selected_column(client, sample):
    r = post(client, text=sample, columns=["性別"])
    assert r.status_code == 400
    assert "2列以上" in r.get_json()["error"]


def test_column_indices(client, sample):
    r = post(client, text=sample, column_indices=[0, 2, 3])
    assert r.get_json()["used_columns"] == ["性別", "飲料", "運動習慣"]


@pytest.mark.parametrize("indices", [[0, 99], [-1, 0], [0, True], ["0", "1"]])
def test_bad_column_indices(client, sample, indices):
    assert post(client, text=sample, column_indices=indices).status_code == 400


# ---------- malformed / degenerate data ----------

@pytest.mark.parametrize(
    "text",
    [
        "a,b,c",  # header only
        "a,b\nx,y\nz,w",  # 2 rows
        '"',  # unterminated quote
        "a,b\n" + "\n".join("x,y" for _ in range(10)),  # all constant
        "a,b,c\n" + "\n".join("x,y,z" for _ in range(10)),  # all identical rows
    ],
)
def test_degenerate_data_rejected(client, text):
    r = post(client, text=text)
    assert r.status_code == 400
    assert "error" in r.get_json()


def test_ragged_rows_rejected(client):
    r = post(client, text="a,b\nx,y,z,w\np,q\nr,s\nt,u")
    assert r.status_code == 400
    assert "列数" in r.get_json()["error"]


def test_short_rows_are_missing_cells(client):
    r = post(client, text="a,b,c\nx,y\np,q,r\nx,q,z\np,y,r")
    assert r.status_code == 200
    assert mca_app.MISSING_LABEL in r.get_json()["categories"]["values"]


def test_wrong_separator_hint(client, sample):
    r = post(client, text=sample, separator="tab")
    assert r.status_code == 400
    assert "区切り文字" in r.get_json()["error"]


def test_constant_column_dropped_with_warning(client):
    text = "a,b,c\n" + "\n".join(f"x,{i % 2},{i % 3}" for i in range(10))
    j = post(client, text=text).get_json()
    assert j["used_columns"] == ["b", "c"]
    assert any("a" in w for w in j["warnings"])


def test_missing_values_are_own_category(client):
    text = "a,b,c\nx,,z\n,y,\nx,y,z\np,q,r\np,,r\nnan,q,z"
    j = post(client, text=text).get_json()
    vals = j["categories"]["values"]
    assert mca_app.MISSING_LABEL in vals
    assert "nan" in vals  # the literal string stays distinct from a missing cell
    assert any("欠損" in w for w in j["warnings"])


def test_whitespace_is_stripped(client):
    text = "a , b\n x ,y\nx,q \np,q\n p , y "
    j = post(client, text=text).get_json()
    assert j["used_columns"] == ["a", "b"]
    assert j["categories"]["values"] == ["p", "x", "q", "y"]


def test_duplicate_headers(client):
    r = post(client, text="a,a,b\nx,y,z\np,q,r\nx,q,z\np,y,r", column_indices=[0, 1])
    assert r.status_code == 200
    assert len(r.get_json()["used_columns"]) == 2


def test_html_and_unicode_pass_through(client):
    text = "a,b\n<script>alert(1)</script>,😀\np,ж\nx,ж\np,😀"
    j = post(client, text=text).get_json()
    assert "<script>alert(1)</script>" in j["categories"]["values"]


def test_crlf_and_space_separator(client, sample):
    assert post(client, text=sample.replace("\n", "\r\n")).status_code == 200
    r = post(client, text="a b c\nx y z\np q r\nx q z\np y r", separator="space")
    assert r.status_code == 200


def test_too_many_categories(client):
    text = "id,b\n" + "\n".join(f"id{i},{i % 3}" for i in range(mca_app.MAX_CATEGORIES + 10))
    r = post(client, text=text)
    assert r.status_code == 400
    assert "id(" in r.get_json()["error"]


def test_output_is_strict_json(client):
    text = "a,b,c\n" + "\n".join("x,y,z" for _ in range(5)) + "\np,q,r"
    r = post(client, text=text)
    json.loads(r.data, parse_constant=lambda c: pytest.fail(f"non-JSON constant {c}"))


# ---------- file uploads ----------

@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp932"])
def test_upload_encodings(client, sample, encoding):
    data = {"file": (io.BytesIO(sample.encode(encoding)), "a.csv")}
    r = client.post("/api/analyze", data=data, content_type="multipart/form-data")
    assert r.status_code == 200
    assert r.get_json()["used_columns"][0] == "性別"


def test_upload_without_file(client):
    r = client.post("/api/analyze", data={"separator": "comma"}, content_type="multipart/form-data")
    assert r.status_code == 400


def test_upload_bad_form_fields(client, sample):
    data = {"file": (io.BytesIO(sample.encode()), "a.csv"), "columns": "[1"}
    r = client.post("/api/analyze", data=data, content_type="multipart/form-data")
    assert r.status_code == 400


def test_payload_too_large_returns_json(client, monkeypatch):
    monkeypatch.setitem(mca_app.app.config, "MAX_CONTENT_LENGTH", 100)
    r = post(client, text="a,b\n" * 100)
    assert r.status_code == 413
    assert "error" in r.get_json()


def test_unexpected_error_does_not_leak_details(client, sample, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(mca_app, "run_mca", boom)
    r = post(client, text=sample)
    assert r.status_code == 500
    assert "secret" not in r.get_json()["error"]
