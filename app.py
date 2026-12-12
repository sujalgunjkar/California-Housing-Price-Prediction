import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

# Pipeline building function
def build_pipeline(num_attribs, cat_attribs):
    # For numerical columns
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy = "median")),
        ("scaler", StandardScaler())
    ])

    # For categorical columns
    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown = "ignore"))
    ])

    # Construct the full pipeline
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])

    return full_pipeline

# Utility: cached loader for model & pipeline 
@st.cache_resource
def load_model_and_pipeline():

    model = None
    pipeline = None

    try:
        if os.path.exists(MODEL_FILE) and os.path.exists(PIPELINE_FILE):

            model = joblib.load(MODEL_FILE)
            pipeline = joblib.load(PIPELINE_FILE)

        return model, pipeline

    except Exception as e:
        st.error(f"Error loading model or pipeline: {e}")
        return None, None

# Training function
def train_model():
    # If model file already exists, inform user and offer option to retrain
    if os.path.exists(MODEL_FILE):
        st.warning(f"{MODEL_FILE} already exists. If you retrain you'll overwrite it.")
        if not st.checkbox("Force retrain and overwrite existing model?"):
            return

    # Let's train the model
    try:
        housing = pd.read_csv("housing.csv")
    except FileNotFoundError:
        st.error("housing.csv not found in the app directory. Please upload or place the file there.")
        return

    # Create a stratified test set 
    housing["income_cat"] = pd.cut(housing["median_income"],
                                bins = [0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
                                labels = [1, 2, 3, 4, 5])

    split = StratifiedShuffleSplit(n_splits = 1, test_size = 0.2, random_state = 42)

    for train_index, test_index in split.split(housing, housing['income_cat']):
        # Create input.csv (test set) 
        housing.loc[test_index].drop("income_cat", axis = 1).to_csv("input.csv", index = False)
        housing = housing.loc[train_index].drop("income_cat", axis = 1)

    housing_labels = housing["median_house_value"].copy()
    housing_features = housing.drop("median_house_value", axis = 1)

    num_attribs = housing_features.drop("ocean_proximity", axis = 1).columns.tolist()
    cat_attribs = ["ocean_proximity"]

    pipeline = build_pipeline(num_attribs, cat_attribs)
    housing_prepared = pipeline.fit_transform(housing_features)

    model = RandomForestRegressor()
    model.fit(housing_prepared, housing_labels)

    # Save the model and pipeline 
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    st.success("Model is trained and saved to disk (model.pkl, pipeline.pkl).")
    st.write("Created input.csv (the stratified test set) as well.")
    st.info("You can now switch to the 'Inference' tab to run predictions on input.csv or upload your own CSV.")

# Inference function: loads model and pipeline and runs predictions on either input.csv or uploaded file 
def run_inference(uploaded_file):
    model, pipeline = load_model_and_pipeline()
    if model is None or pipeline is None:
        st.error("No trained model/pipeline found. Please train the model first (Train Model tab).")
        return

    if uploaded_file is not None:
        try:
            input_data = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Failed to read uploaded file: {e}")
            return
    else:
        if not os.path.exists("input.csv"):
            st.error("No 'input.csv' found. Either upload a CSV or run the training to generate input.csv.")
            return
        input_data = pd.read_csv("input.csv")

    # Validate that required features exist; if not, show helpful message
    # We assume the dataset has same schema as training (except median_house_value)
    st.write("Preview of input data:")
    st.dataframe(input_data.head())

    try:
        transformed_input = pipeline.transform(input_data)
    except Exception as e:
        st.error(f"Failed to transform input data with pipeline. Common causes: missing columns or different schema.\nError: {e}")
        return

    try:
        predictions = model.predict(transformed_input)
    except Exception as e:
        st.error(f"Model failed to predict: {e}")
        return

    input_with_preds = input_data.copy()
    input_with_preds["median_house_value"] = predictions

    # Save to output.csv as in original script
    input_with_preds.to_csv("output.csv", index = False)

    st.success("Inference is complete, results saved to output.csv — Enjoy!")
    st.write("Preview of predictions:")
    st.dataframe(input_with_preds.head())

    # Provide download button for the output.csv
    csv_bytes = input_with_preds.to_csv(index=False).encode('utf-8')
    st.download_button("Download output.csv", data=csv_bytes, file_name="output.csv", mime="text/csv")

# Streamlit UI 
st.set_page_config(page_title="California Housing Price Prediction", layout="wide")
st.title("California Housing Price Prediction Model — Train or Run Inference")
st.sidebar.header("Actions")
mode = st.sidebar.radio("Choose action", ("Status", "Train Model", "Inference"))

if mode == "Status":
    st.subheader("Files & Model status")
    st.write(f"Model file: `{MODEL_FILE}` — {'✅ exists' if os.path.exists(MODEL_FILE) else '❌ NOT found'}")
    st.write(f"Pipeline file: `{PIPELINE_FILE}` — {'✅ exists' if os.path.exists(PIPELINE_FILE) else '❌ NOT found'}")
    st.write(f"Input file: `input.csv` — {'✅ exists' if os.path.exists('input.csv') else '❌ NOT found'}")
    st.write(f"Training data: `housing.csv` — {'✅ exists' if os.path.exists('housing.csv') else '❌ NOT found'}")

    model, pipeline = load_model_and_pipeline()
    if model is not None:
        st.info("A trained model is available. You can run inference.")
        st.write("Model type:", type(model).__name__)
    else:
        st.info("No trained model found. Use the 'Train Model' tab to train one.")

elif mode == "Train Model":
    st.subheader("Train the model (will create model.pkl, pipeline.pkl, input.csv)")
    st.markdown(
        """
        **Notes**
        - This uses the `housing.csv` file present in the app directory.
        - It creates `input.csv` (the stratified test split) then trains a RandomForestRegressor
          and saves `model.pkl` and `pipeline.pkl` to disk — identical filenames to your original script.
        """
    )
    if st.button("Start training"):
        with st.spinner("Training..."):
            train_model()

elif mode == "Inference":
    st.subheader("Run inference using saved model & pipeline")
    st.markdown(
        """
        Upload a CSV with the same features as the training data (except `median_house_value`)
        or leave blank to use the `input.csv` generated during training.
        """
    )
    uploaded_file = st.file_uploader("Upload input CSV (optional)", type=["csv"])
    if st.button("Run inference"):
        with st.spinner("Running inference..."):
            run_inference(uploaded_file)
