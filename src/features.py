import os
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, OneHotEncoder, RobustScaler

NUM_COLS = [
    "has_remark", "has_order_id", "has_order_details", "has_handling_time",
    "first_response_mins", "negative_frt_flag", "order_to_issue_days", "survey_lag_days",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "log_item_price", "remark_char_len", "remark_word_count"
]

LOW_CARD_COLS = [
    "channel_name", "category", "Product_category",
    "Manager", "Tenure Bucket", "Agent Shift"
]

HIGH_CARD_COLS = ["Sub-category", "Customer_City", "Agent_name", "Supervisor"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    # 1. Structural missingness indicators
    data["has_remark"] = data["Customer Remarks"].notna().astype(np.float32)
    data["has_order_id"] = data["Order_id"].notna().astype(np.float32)
    data["has_order_details"] = data["Item_price"].notna().astype(np.float32)
    data["has_handling_time"] = (
        data["connected_handling_time"].notna().astype(np.float32)
        if "connected_handling_time" in data.columns
        else np.zeros(len(data), dtype=np.float32)
    )

    # 2. Safe timestamp parsing (DD/MM/YYYY HH:MM requires dayfirst=True)
    dt_reported = pd.to_datetime(data["Issue_reported at"], dayfirst=True, errors="coerce")
    dt_responded = pd.to_datetime(data["issue_responded"], dayfirst=True, errors="coerce")
    dt_order = pd.to_datetime(data.get("order_date_time"), dayfirst=True, errors="coerce")
    dt_survey = pd.to_datetime(data.get("Survey_response_Date"), format="%d-%b-%y", errors="coerce")

    # 3. Operational time-delta features
    frt_mins = (dt_responded - dt_reported).dt.total_seconds() / 60.0
    data["first_response_mins"] = np.log1p(np.clip(frt_mins, 0, None)).fillna(0).astype(np.float32)
    data["negative_frt_flag"] = (frt_mins < 0).astype(np.float32)

    order_lag_days = (dt_reported - dt_order).dt.total_seconds() / 86400.0
    data["order_to_issue_days"] = np.log1p(np.clip(order_lag_days, 0, None)).fillna(-1).astype(np.float32)

    survey_lag_days = (dt_survey - dt_responded.dt.normalize()).dt.total_seconds() / 86400.0
    data["survey_lag_days"] = np.clip(survey_lag_days, 0, None).fillna(0).astype(np.float32)

    # 4. Cyclical temporal encoding
    hour = dt_reported.dt.hour.fillna(0)
    dow = dt_reported.dt.dayofweek.fillna(0)
    data["hour_sin"] = np.sin(2 * np.pi * hour / 24.0).astype(np.float32)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24.0).astype(np.float32)
    data["dow_sin"] = np.sin(2 * np.pi * dow / 7.0).astype(np.float32)
    data["dow_cos"] = np.cos(2 * np.pi * dow / 7.0).astype(np.float32)

    # 5. Price & text length features
    data["log_item_price"] = (
        np.log1p(pd.to_numeric(data["Item_price"], errors="coerce").clip(lower=0))
        .fillna(0)
        .astype(np.float32)
    )
    remarks_clean = data["Customer Remarks"].fillna("").astype(str).str.strip()
    data["remark_char_len"] = np.log1p(remarks_clean.str.len()).astype(np.float32)
    data["remark_word_count"] = np.log1p(remarks_clean.str.split().str.len()).astype(np.float32)

    # 6. Clean categoricals
    for col in LOW_CARD_COLS + HIGH_CARD_COLS:
        data[col] = data[col].fillna("Unknown").astype(str).str.strip()

    data["remarks_clean"] = remarks_clean
    return data


def prepare_multimodal_datasets(csv_path: str, artifact_path: str = "artifacts/preprocessor.joblib"):
    df = pd.read_csv(csv_path)
    df = engineer_features(df)
    y = (df["CSAT Score"].values - 1).astype(np.int64)

    idx = np.arange(len(df))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx, y, test_size=0.30, random_state=42, stratify=y
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    scaler = RobustScaler()
    X_num_train = scaler.fit_transform(df.iloc[idx_train][NUM_COLS])
    X_num_val = scaler.transform(df.iloc[idx_val][NUM_COLS])
    X_num_test = scaler.transform(df.iloc[idx_test][NUM_COLS])

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    X_ohe_train = ohe.fit_transform(df.iloc[idx_train][LOW_CARD_COLS])
    X_ohe_val = ohe.transform(df.iloc[idx_val][LOW_CARD_COLS])
    X_ohe_test = ohe.transform(df.iloc[idx_test][LOW_CARD_COLS])

    X_tab_train = np.hstack([X_num_train, X_ohe_train]).astype(np.float32)
    X_tab_val = np.hstack([X_num_val, X_ohe_val]).astype(np.float32)
    X_tab_test = np.hstack([X_num_test, X_ohe_test]).astype(np.float32)

    cat_vocabs, cat_cardinalities = {}, {}
    cat_train, cat_val, cat_test = {}, {}, {}

    for col in HIGH_CARD_COLS:
        uniques = sorted(df.iloc[idx_train][col].unique())
        mapping = {val: i + 1 for i, val in enumerate(uniques)}
        cat_vocabs[col] = mapping
        cat_cardinalities[col] = len(uniques)

        cat_train[f"{col}_input"] = df.iloc[idx_train][col].map(mapping).fillna(0).astype(np.int64).values
        cat_val[f"{col}_input"] = df.iloc[idx_val][col].map(mapping).fillna(0).astype(np.int64).values
        cat_test[f"{col}_input"] = df.iloc[idx_test][col].map(mapping).fillna(0).astype(np.int64).values

    # 384-d TF-IDF + TruncatedSVD semantic embeddings (pure Python/scikit-learn, no Rust DLLs)
    text_embedder = make_pipeline(
        TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True),
        TruncatedSVD(n_components=384, random_state=42),
        Normalizer(copy=False),
    )
    train_remarks = df.iloc[idx_train]["remarks_clean"]
    non_empty_train = train_remarks[train_remarks.str.len() > 0].tolist()
    text_embedder.fit(non_empty_train)

    def encode_remarks(series: pd.Series) -> np.ndarray:
        embs = np.zeros((len(series), 384), dtype=np.float32)
        mask = series.str.len() > 0
        if mask.any():
            embs[mask.values] = text_embedder.transform(series[mask].tolist()).astype(np.float32)
        return embs

    X_txt_train = encode_remarks(train_remarks)
    X_txt_val = encode_remarks(df.iloc[idx_val]["remarks_clean"])
    X_txt_test = encode_remarks(df.iloc[idx_test]["remarks_clean"])

    os.makedirs(os.path.dirname(artifact_path), exist_ok=True)
    joblib.dump({
        "scaler": scaler,
        "ohe": ohe,
        "text_embedder": text_embedder,
        "num_cols": NUM_COLS,
        "low_card_cols": LOW_CARD_COLS,
        "high_card_cols": HIGH_CARD_COLS,
        "cat_vocabs": cat_vocabs,
        "cat_cardinalities": cat_cardinalities,
    }, artifact_path)

    train_dict = {"tabular_num_input": X_tab_train, "text_emb_input": X_txt_train, **cat_train}
    val_dict = {"tabular_num_input": X_tab_val, "text_emb_input": X_txt_val, **cat_val}
    test_dict = {"tabular_num_input": X_tab_test, "text_emb_input": X_txt_test, **cat_test}

    return (train_dict, y_train), (val_dict, y_val), (test_dict, y_test), cat_cardinalities


def transform_single_record(record_df: pd.DataFrame, prep: dict) -> dict:
    """Transforms a 1-row DataFrame into model-ready numpy inputs for live inference."""
    df = engineer_features(record_df)
    X_num = prep["scaler"].transform(df[prep["num_cols"]])
    X_ohe = prep["ohe"].transform(df[prep["low_card_cols"]])
    X_tab = np.hstack([X_num, X_ohe]).astype(np.float32)

    remark_text = df["remarks_clean"].iloc[0]
    if len(remark_text) > 0:
        X_txt = prep["text_embedder"].transform([remark_text]).astype(np.float32)
    else:
        X_txt = np.zeros((1, 384), dtype=np.float32)

    cats = {
        f"{col}_input": df[col].map(prep["cat_vocabs"][col]).fillna(0).astype(np.int64).values
        for col in prep["high_card_cols"]
    }
    return {"tabular_num_input": X_tab, "text_emb_input": X_txt, **cats}