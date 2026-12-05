# DeepCSAT: E-Commerce Customer Satisfaction Score Prediction

A multi-modal Deep Learning solution predicting **Customer Satisfaction (CSAT) Scores (1–5)** across **85,907 e-commerce support interactions** using a **Two-Branch Artificial Neural Network (PyTorch)** paired with an interactive **Streamlit** local deployment app.

## Project Highlights
- **Multi-Modal Two-Branch Architecture:**
  - **Branch A (Operational & Entity Embeddings):** Processes log-transformed response-time deltas, cyclical hour/day features, structural missingness flags, one-hot categoricals, and learned PyTorch `nn.Embedding` layers for high-cardinality fields (`Agent_name`, `Supervisor`, `Sub-category`, `Customer_City`).
  - **Branch B (Semantic Text Embeddings):** Compresses 384-dimensional `all-MiniLM-L6-v2` embeddings extracted from `Customer Remarks` (zero-masked when absent).
  - **Fusion Head:** Combines both branches (`64 + 32` dims) into a regularized classification head trained with balanced class weights, `ReduceLROnPlateau`, and `EarlyStopping`.
- **Train-Serving Parity:** Shared feature pipeline in `src/features.py` ensures identical transformations during notebook training and live Streamlit inference.

## Setup & Execution
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt