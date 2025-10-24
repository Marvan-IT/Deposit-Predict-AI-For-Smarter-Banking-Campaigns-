import streamlit as st
import pandas as pd
import numpy as np
import joblib
from PIL import Image

# Set page config
st.set_page_config(
    page_title="Term Deposit predictor",
    page_icon="💰",
    layout="wide"
)

# Load the saved models and encoders
@st.cache_resource
def load_models():
    xgb = joblib.load(r'C:\files\Desktop\PROJ\xgb.pkl')
    data_encoded = joblib.load(r'C:\files\Desktop\PROJ\data_encoded.pkl')
    le1 = joblib.load(r'C:\files\Desktop\PROJ\le1.pkl')
    le2 = joblib.load(r'C:\files\Desktop\PROJ\le2.pkl')
    return xgb, data_encoded, le1, le2

xgb_model, data_encoded, le1, le2_dict = load_models()

# Create a dictionary of categorical columns and their possible values
cat_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 
            'contact', 'month', 'day_of_week', 'poutcome']

# Get the original categories from the LabelEncoders
cat_options = {}
for col in cat_cols:
    cat_options[col] = le2_dict[col].classes_

# Numerical columns (excluding 'duration' which was dropped)
num_cols = ['age', 'campaign', 'pdays', 'previous', 'emp.var.rate', 
            'cons.price.idx', 'cons.conf.idx', 'euribor3m', 'nr.employed']

# Streamlit app
def main():
    st.title("BANK MARKETING CAMPAIGN PREDICTION")
    st.write("""
    This site predicts whether a client will subscribe to a term deposit based on marketing campaign data.
    """)
    
    # Add an image if you have one
    # image = Image.open('bank_image.jpg')
    # st.image(image, caption='Bank Marketing', use_column_width=True)
    
    st.sidebar.header('User Input Features')
    
    # Collect user input
    def user_input_features():
        # Numerical inputs
        numerical_data = {}
        for col in num_cols:
            if col == 'age':
                numerical_data[col] = st.sidebar.slider('Age', 18, 100, 30)
            elif col == 'campaign':
                numerical_data[col] = st.sidebar.slider('Number of contacts during this campaign', 1, 50, 3)
            elif col == 'pdays':
                numerical_data[col] = st.sidebar.slider('Number of days since last contact (999 if not contacted)', 0, 999, 999)
            elif col == 'previous':
                numerical_data[col] = st.sidebar.slider('Number of contacts before this campaign', 0, 50, 0)
            else:
                # For other numerical features, use number input
                min_val = float(data_encoded[col].min())
                max_val = float(data_encoded[col].max())
                default_val = float(data_encoded[col].median())
                numerical_data[col] = st.sidebar.number_input(col, min_val, max_val, default_val)
        
       # Categorical inputs
        categorical_data = {}
        for col in cat_cols:
            options = cat_options[col]
            default_index = 0  # Default to first option
            if col == 'month':
                # Set default to 'may' if available
                if 'may' in options:
                    default_index = int(np.where(options == 'may')[0][0])
            categorical_data[col] = st.sidebar.selectbox(col, options, index=default_index)

        
        # Combine all features
        features = {**numerical_data, **categorical_data}
        return pd.DataFrame([features])
    
    input_df = user_input_features()
    
    # Display user input
    st.subheader('User Input Features')
    st.write(input_df)
    
    # Preprocess the input data
    def preprocess_input(input_df):
        # Encode categorical variables using the saved LabelEncoders
        encoded_df = input_df.copy()
        for col in cat_cols:
            encoded_df[col] = le2_dict[col].transform(encoded_df[col])
        
        # Ensure column order matches training data
        encoded_df = encoded_df[xgb_model.feature_names_in_]
        return encoded_df
    
    # Preprocess and predict
    try:
        processed_input = preprocess_input(input_df)
        
        # Make prediction
        prediction = xgb_model.predict(processed_input)
        prediction_proba = xgb_model.predict_proba(processed_input)
        
        # Decode the prediction
        prediction_label = le1.inverse_transform(prediction)[0]
        
        st.subheader('Prediction')
        st.write(f"The client will **{'subscribe' if prediction_label == 'yes' else 'not subscribe'}** to the term deposit.")
        
        st.subheader('Prediction Probability')
        st.write(f"Probability of subscribing: {prediction_proba[0][1]:.2%}")
        st.write(f"Probability of not subscribing: {prediction_proba[0][0]:.2%}")
        
        # Add some interpretation
        if prediction_label == 'yes':
            st.success("This client is likely to subscribe to the term deposit based on the provided information.")
        else:
            st.warning("This client is unlikely to subscribe to the term deposit based on the provided information.")
        
    except Exception as e:
        st.error(f"An error occurred during prediction: {str(e)}")

if __name__ == '__main__':
    main()