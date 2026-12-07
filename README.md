# DeepCSAT: E-Commerce Customer Satisfaction Score Prediction

A multi-modal Deep Learning solution predicting **Customer Satisfaction (CSAT) Scores (1–5)** across **85,907 e-commerce support interactions** using a **Two-Branch Artificial Neural Network (PyTorch)** paired with an interactive **Streamlit** local deployment app.

## Project Highlights
- **Multi-Modal Two-Branch Architecture:**
  - **Branch A (Operational & Entity Embeddings):** Processes log-transformed response-time deltas, cyclical hour/day encodings, structural missingness flags, one-hot categoricals, and learned PyTorch `nn.Embedding` layers for high-cardinality fields (`Agent_name`, `Supervisor`, `Sub-category`, `Customer_City`).
  - **Branch B (Latent Semantic Text Embeddings):** Compresses 384-dimensional L2-normalized `TfidfVectorizer` (1–2 n-grams) + `TruncatedSVD` semantic vectors extracted from `Customer Remarks` (zero-masked when absent).
  - **Fusion Head & Iterative Optimization:** Combines both branches (`64 + 32` dims) into a regularized classification head trained with square-root class weights (`w^0.5`), label smoothing (`0.05`), `AdamW` weight decay (`1e-3`), `ReduceLROnPlateau`, and `EarlyStopping`—improving test accuracy from **36% to 72%** and weighted F1 from **0.43 to 0.64**.
- **Train-Serving Parity:** Shared feature pipeline in `src/features.py` ensures identical transformations during notebook training and live Streamlit inference.

## Repository Structure
```text
deepcsat-ecommerce-csat/
├── artifacts/
│   ├── deepcsat_model.pt             # Trained PyTorch two-branch ANN weights
│   └── preprocessor.joblib           # Fitted scalers, encoders, SVD & entity vocabularies
├── data/                             # Place eCommerce_Customer_support_data.csv here locally
├── notebooks/
│   └── DeepCSAT_Modelling.ipynb      # End-to-end EDA, preprocessing, experiments & evaluation
├── src/
│   ├── __init__.py
│   ├── features.py                   # Shared feature engineering & inference preprocessing
│   └── model.py                      # Two-branch PyTorch Multi-Modal ANN definition
├── app.py                            # Local Streamlit web app for live CSAT inference
├── requirements.txt
└── README.md

## Setup & Execution
  **Install dependencies:**
   ```bash
   pip install -r requirements.txt

   python -m streamlit run app.py
