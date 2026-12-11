# California House Price Prediction

## Project Overview
Built a machine learning web application that predicts house prices for California localities. The goal is to help users, brokers and analysts estimate median house values based on demographic and geographic features.
The web app allows users to train the model and run inference directly through a Streamlit interface. It performs data preprocessing, trains a Random Forest model and outputs predicted prices for new data in a downloadable CSV.

## Deployment 
**[Launch House Price Prediction🚀](https://california-housing-price-prediction-vfbqcajbqr4urftycbccgk.streamlit.app/)**

## Key Features
- Uses Stratified Sampling to ensure fair train-test split based on income categories.
- Complete data preprocessing pipeline including missing value handling, scaling and categorical encoding.
- Random Forest Regressor used for modeling to achieve strong predictive performance.
- Streamlit interface for easy training and inference.
- Supports uploading your own CSV for predictions or using the auto‐generated test set.

## Code and Resources Used
- Python Version: 3.12.7
- Packages: pandas, numpy, scikit-learn, joblib, streamlit.
- To install dependencies: pip install -r requirements.txt
- Dataset Used: housing.csv (based on California Housing dataset structure; replaceable with California housing data of similar schema).

## Data Preparation
The dataset is first split using Stratified Sampling based on median_income to maintain proper feature distribution. The preprocessing pipeline performs:
- Median imputation for missing numeric values.
- Standard Scaling for numerical features.
- One-Hot Encoding for categorical feature ocean_proximity.
- These transformations are saved using joblib to ensure consistency when running inference on new data.
- A separate input.csv file is automatically created from the held-out test set for quick inference testing.

## Model Building
The model selected was a RandomForestRegressor because of its robustness, ability to handle non-linear relationships and good performance without extensive tuning.

## Approach
- Preprocess training data using the pipeline.
- Train Random Forest on median_house_value.
- Save the trained model as model.pkl.
- Save the pipeline as pipeline.pkl.
- These saved files allow predictions without retraining.

## Streamlit Web Application
**The application provides three modes.**
**Mode	Purpose:**
- Status: Checks if the model, pipeline and input data exist.
- Train Model: Trains a new model and saves pipeline + input.csv.
- Inference: Upload your own CSV or use input.csv to generate predictions.

Output predictions are saved to output.csv which can be downloaded directly.

## How to Run the App Locally
- pip install -r requirements.txt
- streamlit run app.py

Make sure housing.csv is present in the same directory before training.

## Example Use Cases
- Real estate firms estimating pricing trends.
- Students practicing end-to-end ML life cycle.
- Data science interview portfolio project.
- Housing affordability analysis.

## Future Improvements
- Replace placeholder dataset with California-specific housing dataset.
- Add model performance metrics (RMSE, R²) in UI.
- Visualize price trends and feature importance.

## Deployment
Theweb app is deployed on Streamlit Community Cloud, accessible publicly.
