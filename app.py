import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ---------------------------------------------------------
# Restaurant High Waste Risk - Streamlit App
# Uses the already-trained model from Cell 47.
# Keep this file beside the two .pkl files.
# ---------------------------------------------------------

st.set_page_config(
    page_title="Restaurant Waste Risk Prediction",
    page_icon="🍽️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "restaurant_high_waste_risk_model.pkl"
INFO_PATH = BASE_DIR / "restaurant_model_experiment_info.pkl"


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not INFO_PATH.exists():
        missing = []
        if not MODEL_PATH.exists():
            missing.append(MODEL_PATH.name)
        if not INFO_PATH.exists():
            missing.append(INFO_PATH.name)
        raise FileNotFoundError(
            "Missing file(s): " + ", ".join(missing)
            + ". Put both PKL files in the same folder as app.py."
        )

    model = joblib.load(MODEL_PATH)
    info = joblib.load(INFO_PATH)
    return model, info


def get_category_options(model, feature_name):
    """Read known categories from the fitted OneHotEncoder."""
    try:
        preprocessor = model.named_steps["preprocessor"]
        cat_pipeline = preprocessor.named_transformers_["cat"]
        encoder = cat_pipeline.named_steps["encoder"]
        cat_columns = list(preprocessor.transformers_[1][2])
        if feature_name in cat_columns:
            index = cat_columns.index(feature_name)
            values = encoder.categories_[index].tolist()
            values = [str(v) for v in values if pd.notna(v)]
            if values:
                return values
    except (KeyError, AttributeError, IndexError, TypeError):
        pass

    return ["Unknown"]


try:
    model, info = load_artifacts()
except Exception as error:
    st.error(str(error))
    st.stop()


features = info["features"]
threshold = float(info.get("threshold", 0.5))
waste_threshold = float(info.get("waste_threshold", 0))
model_name = info.get("model_name", "Saved Model")
test_metrics = info.get("test_metrics", {})

# Styling
st.markdown("""
<style>
    .main {background-color: #f5f7fb;}
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e8edf5;
        padding: 16px;
        border-radius: 12px;
    }
    .title {font-size: 2.2rem; font-weight: 800; color: #14213d;}
    .subtitle {color: #64748b; font-size: 1rem;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🍽️ Restaurant Food Waste Risk</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Predict whether an ingredient inventory record '
    'is likely to have high food-waste risk.</div>',
    unsafe_allow_html=True
)

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose page",
    ["Prediction", "Model Information"]
)

if page == "Prediction":
    st.subheader("Enter Previous-Month Inventory Information")
    st.info(
        "Enter the previous month's inventory values. "
        "The saved model will generate the prediction."
    )

    input_data = {}

    categorical_features = [
        col for col in features
        if col in ["City", "Branch_Name", "Ingredient_Category", "Inventory_Unit"]
    ]
    numeric_features = [
        col for col in features
        if col not in categorical_features
    ]

    left, right = st.columns(2)

    with left:
        st.markdown("### Restaurant & Ingredient")

        for col in categorical_features:
            options = get_category_options(model, col)
            input_data[col] = st.selectbox(
                col.replace("_", " "),
                options=options,
                key=f"select_{col}"
            )

    with right:
        st.markdown("### Previous-Month Numeric Values")

        month = st.selectbox(
            "Prediction Month",
            options=list(range(1, 13)),
            format_func=lambda x: pd.Timestamp(2026, x, 1).strftime("%B")
        )

        for col in numeric_features:
            if col in ["Month_Sin", "Month_Cos"]:
                continue

            label = col.replace("Previous_", "").replace("_", " ")
            input_data[col] = st.number_input(
                label,
                value=0.0,
                step=1.0,
                format="%.3f",
                key=f"number_{col}"
            )

    # Cyclical month features exactly as in the notebook
    if "Month_Sin" in features:
        input_data["Month_Sin"] = np.sin(2 * np.pi * month / 12)

    if "Month_Cos" in features:
        input_data["Month_Cos"] = np.cos(2 * np.pi * month / 12)

    # Keep the exact feature order used during training
    input_df = pd.DataFrame(
        [[input_data.get(col, np.nan) for col in features]],
        columns=features
    )

    st.markdown("---")

    if st.button("Predict Waste Risk", type="primary", use_container_width=True):
        try:
            probability = float(model.predict_proba(input_df)[0, 1])
            prediction = int(probability >= threshold)

            st.subheader("Prediction Result")

            col1, col2, col3 = st.columns(3)
            col1.metric("Predicted Class",
                        "HIGH WASTE RISK" if prediction == 1 else "LOW WASTE RISK")
            col2.metric("High-Risk Probability", f"{probability * 100:.2f}%")
            col3.metric("Decision Threshold", f"{threshold:.3f}")

            if prediction == 1:
                st.error(
                    "⚠️ This inventory record is classified as HIGH WASTE RISK."
                )
                st.write(
                    "Review purchasing, storage, preparation, and stock levels."
                )
            else:
                st.success(
                    "✅ This inventory record is classified as LOW WASTE RISK."
                )

            st.progress(min(max(probability, 0.0), 1.0))

            with st.expander("View submitted feature values"):
                st.dataframe(input_df, use_container_width=True)

        except Exception as error:
            st.exception(error)

else:
    st.subheader("Saved Model Information")

    col1, col2, col3 = st.columns(3)
    col1.metric("Model", model_name)
    col2.metric("Classification Threshold", f"{threshold:.4f}")
    col3.metric("Waste Percentage Cutoff", f"{waste_threshold:.4f}%")

    st.markdown("### Features Used")
    st.write(features)

    if test_metrics:
        st.markdown("### Saved Test Results")
        metrics_df = pd.DataFrame(
            [{"Metric": key, "Score": value}
             for key, value in test_metrics.items()]
        )
        st.dataframe(metrics_df, hide_index=True, use_container_width=True)

    st.caption(
        "These metrics are the saved test results for the selected model "
        "from the notebook. They are not recalculated by this app."
    )

st.markdown("---")
st.caption("Restaurant Food Waste Risk Prediction | Machine Learning Project")
