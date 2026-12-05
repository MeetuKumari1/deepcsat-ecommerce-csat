import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from sentence_transformers import SentenceTransformer

from src.features import transform_single_record
from src.model import DeepCSATMultiModalANN

st.set_page_config(page_title="DeepCSAT Predictor", page_icon="📊", layout="wide")


@st.cache_resource
def load_artifacts():
    prep = joblib.load("artifacts/preprocessor.joblib")
    checkpoint = torch.load("artifacts/deepcsat_model.pt", map_location="cpu", weights_only=True)
    model = DeepCSATMultiModalANN(
        num_tabular_features=checkpoint["num_tabular_features"],
        cat_cardinalities=checkpoint["cat_cardinalities"],
        text_emb_dim=384,
        num_classes=5,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    st_model = SentenceTransformer("all-MiniLM-L6-v2")
    return prep, model, st_model


st.title("DeepCSAT: E-Commerce Customer Satisfaction Predictor")
st.markdown("Predicts **CSAT Score (1–5)** using a **Two-Branch Multi-Modal ANN** combining operational ticket metrics and customer remarks.")

try:
    prep, model, st_model = load_artifacts()
except FileNotFoundError:
    st.error("Model artifacts not found. Run `notebooks/DeepCSAT_Modeling.ipynb` first to generate `artifacts/preprocessor.joblib` and `artifacts/deepcsat_model.pt`.")
    st.stop()

with st.form("csat_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        channel_name = st.selectbox("Channel", ["Inbound", "Outcall", "Email"])
        category = st.selectbox("Category", list(prep["ohe"].categories_[1]))
        sub_category = st.selectbox("Sub-category", sorted(prep["cat_vocabs"]["Sub-category"].keys()))
        product_category = st.selectbox("Product Category", list(prep["ohe"].categories_[2]))

    with col2:
        response_delay_mins = st.number_input("First Response Delay (Minutes)", min_value=0, max_value=10080, value=12)
        item_price = st.number_input("Item Price (INR)", min_value=0.0, max_value=200000.0, value=999.0)
        tenure_bucket = st.selectbox("Agent Tenure Bucket", list(prep["ohe"].categories_[4]))
        agent_shift = st.selectbox("Agent Shift", list(prep["ohe"].categories_[5]))

    with col3:
        manager = st.selectbox("Manager", list(prep["ohe"].categories_[3]))
        supervisor = st.selectbox("Supervisor", sorted(prep["cat_vocabs"]["Supervisor"].keys()))
        agent_name = st.selectbox("Agent Name", sorted(prep["cat_vocabs"]["Agent_name"].keys()))
        customer_city = st.text_input("Customer City", value="Unknown")

    customer_remarks = st.text_area(
        "Customer Remarks (Leave blank if none)",
        placeholder="e.g., Issue resolved quickly by the agent, very helpful!"
    )

    submitted = st.form_submit_button("Predict CSAT Score", use_container_width=True)

if submitted:
    reported_dt = pd.Timestamp("2023-08-15 14:00:00")
    responded_dt = reported_dt + pd.Timedelta(minutes=int(response_delay_mins))

    sample = pd.DataFrame([{
        "channel_name": channel_name,
        "category": category,
        "Sub-category": sub_category,
        "Customer Remarks": customer_remarks if customer_remarks.strip() else np.nan,
        "Order_id": "ORD-DEMO-001",
        "order_date_time": "10/08/2023 12:00",
        "Issue_reported at": reported_dt.strftime("%d/%m/%Y %H:%M"),
        "issue_responded": responded_dt.strftime("%d/%m/%Y %H:%M"),
        "Survey_response_Date": "15-Aug-23",
        "Customer_City": customer_city if customer_city.strip() else "Unknown",
        "Product_category": product_category,
        "Item_price": item_price if item_price > 0 else np.nan,
        "connected_handling_time": np.nan,
        "Agent_name": agent_name,
        "Supervisor": supervisor,
        "Manager": manager,
        "Tenure Bucket": tenure_bucket,
        "Agent Shift": agent_shift,
    }])

    inputs = transform_single_record(sample, prep, st_model)
    with torch.no_grad():
        tab_t = torch.tensor(inputs["tabular_num_input"], dtype=torch.float32)
        txt_t = torch.tensor(inputs["text_emb_input"], dtype=torch.float32)
        cats_t = {k: torch.tensor(inputs[f"{k}_input"], dtype=torch.long) for k in prep["high_card_cols"]}
        probs = torch.softmax(model(tab_t, txt_t, cats_t), dim=1).numpy()[0]

    pred_csat = int(np.argmax(probs) + 1)
    expected_csat = float(np.sum(probs * np.array([1, 2, 3, 4, 5])))

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted CSAT Class", f"{pred_csat} / 5 ⭐")
    m2.metric("Expected Continuous Score", f"{expected_csat:.2f} / 5.00")

    if pred_csat <= 2 or expected_csat < 2.8:
        m3.error("HIGH CHURN / ESCALATION RISK")
    elif pred_csat == 3:
        m3.warning("NEUTRAL / MONITOR TICKET")
    else:
        m3.success("SATISFIED INTERACTION")

    prob_df = pd.DataFrame({
        "CSAT Rating": [f"CSAT {i}" for i in range(1, 6)],
        "Probability": probs
    }).set_index("CSAT Rating")
    st.bar_chart(prob_df)
    