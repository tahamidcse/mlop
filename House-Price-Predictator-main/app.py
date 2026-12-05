# ==========================================================
# House Price Predictor
# Professional Streamlit App
# Part 10A
# ==========================================================

import os
import streamlit as st
import pandas as pd
import joblib

# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# Custom CSS
# ==========================================================

st.markdown("""
<style>

.main-title{
    font-size:40px;
    font-weight:bold;
    color:#1565C0;
}

.sub-title{
    font-size:18px;
    color:gray;
}

.footer{
    text-align:center;
    color:gray;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# Load Model & Scaler
# ==========================================================

@st.cache_resource
def load_model():

    model = joblib.load("models/random_forest.pkl")

    scaler = joblib.load("models/scaler.pkl")

    return model, scaler

model, scaler = load_model()

# ==========================================================
# Sidebar
# ==========================================================

st.sidebar.title("🏠 House Price Predictor")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "🤖 Prediction",
        "📂 Batch Prediction",
        "📊 Dashboard",
        "📈 Model Performance",
        "🖼 Visualizations",
        "ℹ About"
    ]
)

st.sidebar.markdown("---")

st.sidebar.success("Best Model")

st.sidebar.write("✅ Random Forest")

st.sidebar.markdown("---")

st.sidebar.write("Algorithms Used")

st.sidebar.write("✔ Linear Regression")
st.sidebar.write("✔ Decision Tree")
st.sidebar.write("✔ Random Forest")

st.sidebar.markdown("---")

st.sidebar.info("University Project")

# ==========================================================
# Next Parts
# ==========================================================
#
# Part 10B:
# Home Page
#
# Part 10C:
# Manual Prediction
#
# Part 11:
# CSV Upload
#
# Part 12:
# Dashboard + About
#
# ==========================================================

# ==========================================================
# HOME PAGE
# Part 10B
# ==========================================================

if page == "🏠 Home":

    st.markdown(
        "<h1 class='main-title'>🏠 House Price Prediction System</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p class='sub-title'>Machine Learning Based House Price Prediction</p>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    # ==========================
    # Metrics
    # ==========================

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="📂 Dataset",
            value="3,865 Rows"
        )

    with col2:
        st.metric(
            label="📊 Features",
            value="4"
        )

    with col3:
        st.metric(
            label="🤖 ML Models",
            value="3"
        )

    st.markdown("---")

    # ==========================
    # Project Overview
    # ==========================

    st.header("📌 Project Overview")

    st.write("""
This application predicts house prices using different Machine Learning algorithms.

The project compares multiple models and selects the best one for prediction.

The current best-performing model is **Random Forest Regressor**.
""")

    st.markdown("---")

    # ==========================
    # Technologies
    # ==========================

    st.header("🛠 Technologies Used")

    tech1, tech2 = st.columns(2)

    with tech1:

        st.success("Python")

        st.success("Streamlit")

        st.success("Pandas")

        st.success("NumPy")

    with tech2:

        st.success("Scikit-Learn")

        st.success("Matplotlib")

        st.success("Seaborn")

        st.success("Joblib")

    st.markdown("---")

    # ==========================
    # Features
    # ==========================

    st.header("✨ Project Features")

    features = [
        "🏠 Manual House Price Prediction",
        "📂 CSV Upload",
        "📥 Batch Prediction",
        "📊 Dashboard",
        "📈 Model Comparison",
        "📉 Data Visualization",
        "💾 Download Prediction CSV",
        "🤖 Machine Learning Models"
    ]

    for feature in features:
        st.write(feature)

    st.markdown("---")

    # ==========================
    # Project Summary
    # ==========================

    st.header("📋 Project Summary")

    summary = pd.DataFrame({

        "Property": [

            "Dataset",

            "Rows",

            "Features",

            "Target",

            "Algorithms",

            "Best Model"

        ],

        "Value": [

            "Bangladesh House Prices",

            "20,640",

            "4",

            "House Price",

            "3",

            "Random Forest"

        ]

    })

    st.dataframe(
        summary,
        use_container_width=True
    )

    st.markdown("---")

    st.info("➡️ Use the Navigation Menu from the Sidebar to continue.")

    
    # ==========================================================
# MANUAL PREDICTION
# Part 10C
# ==========================================================

elif page == "🤖 Prediction":

    st.title("🤖 Manual House Price Prediction")

    st.write("Enter the house information below and click **Predict House Price**.")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        Bedrooms = st.number_input("Bedrooms", min_value=1, value=3, step=1)
        Bathrooms = st.number_input("Bathrooms", min_value=1, value=3, step=1)
        Floor_no = st.number_input("Floor Number", min_value=0, value=4, step=1)
        Floor_area = st.number_input(
            "Floor Area (sq ft)",
            min_value=1.0,
            value=1960.0,
            step=10.0
        )

    st.markdown("---")

    if st.button("🏠 Predict House Price"):

        input_data = pd.DataFrame(
            [[
                Bedrooms,
                Bathrooms,
                Floor_no,
                Floor_area
            ]],
            columns=[
                "Bedrooms",
                "Bathrooms",
                "Floor_no",
                "Floor_area"
            ]
        )

        scaled_data = scaler.transform(input_data)

        prediction = model.predict(scaled_data)

        price = prediction[0]

        st.success("Prediction Completed Successfully!")

        st.markdown("## 🏡 Prediction Result")

        st.metric(
            label="Estimated House Price",
            value=f"৳{price:,.2f}"
        )

        st.markdown("---")

        st.subheader("Input Summary")

        st.dataframe(input_data, use_container_width=True)

        # ==========================================================
# BATCH PREDICTION (CSV UPLOAD)
# Part 11
# ==========================================================

elif page == "📂 Batch Prediction":

    st.title("📂 Batch Prediction")

    st.write(
        "Upload a CSV file to predict house prices for multiple houses."
    )

    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Choose CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")

            st.dataframe(
                df,
                use_container_width=True
            )

            required_columns = [

                "Bedrooms",
                "Bathrooms",
                "Floor_no",
                "Floor_area"

            ]

            # Check Missing Columns
            missing = [
                col for col in required_columns
                if col not in df.columns
            ]

            if len(missing) > 0:

                st.error("Missing Columns!")

                st.write(missing)

            else:

                # Keep only required columns
                input_df = df[required_columns]

                # Scale
                scaled = scaler.transform(input_df)

                # Predict
                prediction = model.predict(scaled)

                # Add Prediction Column
                df["Predicted Price (Taka)"] = prediction

                st.success("Prediction Completed Successfully!")

                st.subheader("Prediction Result")

                st.dataframe(
                    df,
                    use_container_width=True
                )

                st.markdown("---")

                csv = df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(

                    label="📥 Download Prediction CSV",

                    data=csv,

                    file_name="prediction_result.csv",

                    mime="text/csv"

                )

        except Exception as e:

            st.error("Error Occurred")

            st.exception(e)
            # ==========================================================
# DASHBOARD
# Part 12A
# ==========================================================

elif page == "📊 Dashboard":

    st.title("📊 Project Dashboard")

    st.markdown("---")

    # ===============================
    # Top Metrics
    # ===============================

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Dataset Rows",
            "20,640"
        )

    with col2:
        st.metric(
            "Features",
            "8"
        )

    with col3:
        st.metric(
            "ML Models",
            "3"
        )

    with col4:
        st.metric(
            "Best Model",
            "Random Forest"
        )

    st.markdown("---")

    # ===============================
    # Dataset Information
    # ===============================

    st.subheader("📂 Dataset Information")

    dataset_info = pd.DataFrame({

        "Property":[
            "Dataset Name",
            "Rows",
            "Columns",
            "Target Variable",
            "Missing Values"
        ],

        "Value":[
            "Bangladesh House Prices",
            "3865",
            "9",
            "Price_in_taka",
            "0"
        ]

    })

    st.dataframe(
        dataset_info,
        use_container_width=True
    )

    st.markdown("---")

    # ===============================
    # Model Information
    # ===============================

    st.subheader("🤖 Machine Learning Models")

    models = pd.DataFrame({

        "Model":[

            "Linear Regression",

            "Decision Tree",

            "Random Forest"

        ],

        "Purpose":[

            "Baseline Model",

            "Tree-Based Prediction",

            "Best Prediction Model"

        ]

    })

    st.dataframe(
        models,
        use_container_width=True
    )

    st.markdown("---")

    # ===============================
    # Model Comparison
    # ===============================

    st.subheader("📈 Model Performance")

    try:

        result = pd.read_csv(
            "results/model_comparison.csv"
        )

        st.dataframe(
            result,
            use_container_width=True
        )

    except:

        st.warning(
            "model_comparison.csv not found.\nRun compare_models.py first."
        )

    st.markdown("---")

    st.success("🏆 Random Forest is the Best Performing Model.")

    # ==========================================================
# MODEL PERFORMANCE
# Part 12B
# ==========================================================

elif page == "📈 Model Performance":

    st.title("📈 Model Performance")

    st.markdown("---")

    st.write("Performance comparison of Machine Learning Models.")

    try:

        result = pd.read_csv("results/model_comparison.csv")

        st.dataframe(result, use_container_width=True)

    except:

        st.warning("Run compare_models.py first.")

    st.markdown("---")

    if os.path.exists("images/model_comparison.png"):

        st.image(
            "images/model_comparison.png",
            caption="Model Comparison Graph",
            use_container_width=True
        )

    else:

        st.info("Model comparison graph not found.")


# ==========================================================
# VISUALIZATION PAGE
# ==========================================================

elif page == "🖼 Visualizations":

    st.title("🖼 Data Visualization")

    st.markdown("---")

    images = [

        ("Histogram", "images/histogram.png"),

        ("Correlation Heatmap", "images/heatmap.png"),

        ("Box Plot", "images/boxplot.png"),

        ("Scatter Plot", "images/scatter.png")

    ]

    for title, path in images:

        st.subheader(title)

        if os.path.exists(path):

            st.image(path, use_container_width=True)

        else:

            st.warning(f"{title} not found.")


# ==========================================================
# ABOUT PAGE
# ==========================================================

elif page == "ℹ About":

    st.title("ℹ About This Project")

    st.markdown("---")

    st.write("""
## House Price Predictor

This is a Machine Learning based House Price Prediction System.

### Developer

**Sabbir**

### University Project

B.Sc. in Software Engineering

### Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

### Machine Learning Models

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

### Dataset

Bangladesh House Price Dataset

### Project Features

✅ Manual Prediction

✅ Batch Prediction

✅ CSV Upload

✅ Dashboard

✅ Model Comparison

✅ Data Visualization

✅ Download Prediction CSV

""")

    st.success("Thank you for using the House Price Predictor!")

# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:gray;">
        © 2026 Sabbir | House Price Predictor |
        Developed using Python & Streamlit
    </div>
    """,
    unsafe_allow_html=True
)