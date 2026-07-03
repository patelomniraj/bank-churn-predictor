import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os

# -----------------------------------------------------------------------------
# 1. Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Bank Customer Churn Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better aesthetics
st.markdown("""
    <style>
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        border-radius: 5px;
        padding: 10px 0px;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #115688;
    }
    .churn-alert {
        padding: 20px;
        background-color: #ffebee;
        border-left: 6px solid #f44336;
        border-radius: 5px;
        margin-top: 20px;
    }
    .stay-alert {
        padding: 20px;
        background-color: #e8f5e9;
        border-left: 6px solid #4CAF50;
        border-radius: 5px;
        margin-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. Environment & File Checks
# -----------------------------------------------------------------------------
try:
    import tensorflow as tf
except ImportError:
    try:
        import keras as tf
    except ImportError:
        tf = None

if tf is None:
    st.error("❌ **Environment Error:** TensorFlow or Keras is not installed. Add `tensorflow` to your `requirements.txt`.")
    st.stop()

required_files = ['model2.h5', 'gender_encoder.pkl', 'scaler.pkl', 'geo_encoder.pkl']
missing_files = [file for file in required_files if not os.path.exists(file)]

if missing_files:
    st.error(f"❌ **Missing Files:** Upload these files to your deployment directory: {', '.join(missing_files)}")
    st.stop()

# -----------------------------------------------------------------------------
# 3. Load Assets (Cached for performance)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading ML Models...")
def load_assets():
    if hasattr(tf, 'keras'):
        model = tf.keras.models.load_model('model2.h5')
    else:
        model = tf.models.load_model('model2.h5')
        
    with open('gender_encoder.pkl', 'rb') as f:
        gender_enc = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler_data = pickle.load(f)
    with open('geo_encoder.pkl', 'rb') as f:
        geo_enc = pickle.load(f)
        
    return model, gender_enc, scaler_data, geo_enc

model, gender_encoder, scaler, geo_encoder = load_assets()

# -----------------------------------------------------------------------------
# 4. Main Application UI
# -----------------------------------------------------------------------------
st.title("🏦 Bank Customer Churn Predictor")
st.markdown("Enter the customer's details below to evaluate the probability of them leaving the bank.")
st.divider()

# Create a clean 3-column layout
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Demographics")
    geography = st.selectbox('Geography', geo_encoder.categories_[0])
    gender = st.selectbox('Gender', gender_encoder.classes_)
    age = st.number_input('Age', min_value=18, max_value=100, value=30, step=1)

with col2:
    st.subheader("💳 Account Information")
    credit_score = st.slider('Credit Score', min_value=300, max_value=850, value=600)
    balance = st.number_input('Account Balance ($)', min_value=0.0, value=50000.0, step=1000.0)
    estimated_salary = st.number_input('Estimated Salary ($)', min_value=0.0, value=60000.0, step=1000.0)

with col3:
    st.subheader("📊 Bank Relationship")
    tenure = st.slider('Tenure (Years)', min_value=0, max_value=10, value=3)
    num_of_products = st.selectbox('Number of Products', [1, 2, 3, 4])
    has_cr_card = st.radio('Has Credit Card?', ['Yes', 'No'], horizontal=True)
    is_active_member = st.radio('Is Active Member?', ['Yes', 'No'], horizontal=True)

# -----------------------------------------------------------------------------
# 5. Data Processing & Prediction Logic
# -----------------------------------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True) # Add some spacing

if st.button('🔍 Predict Customer Status', use_container_width=True):
    with st.spinner('Analyzing profile...'):
        try:
            # Map binary text responses back to 0/1 integers
            has_cr_card_val = 1 if has_cr_card == 'Yes' else 0
            is_active_member_val = 1 if is_active_member == 'Yes' else 0

            # Build base dataframe matching exactly what scaler expects
            base_data = pd.DataFrame({
                'CreditScore': [credit_score],
                'Gender': [gender_encoder.transform([gender])[0]],
                'Age': [age],
                'Tenure': [tenure],
                'Balance': [balance],
                'NumOfProducts': [num_of_products],
                'HasCrCard': [has_cr_card_val],
                'IsActiveMember': [is_active_member_val],
                'EstimatedSalary': [estimated_salary]
            }, index=[0])

            # Process Geography One-Hot Encoding
            geography_encoded = geo_encoder.transform([[geography]]).toarray()
            geography_df = pd.DataFrame(
                geography_encoded, 
                columns=geo_encoder.get_feature_names_out(['Geography']), 
                index=[0]
            )

            # Combine and scale
            input_data = pd.concat([base_data, geography_df], axis=1)
            input_data_scaled = scaler.transform(input_data)
            
            # Predict
            prediction = model.predict(input_data_scaled, verbose=0)
            churn_probability = float(prediction[0][0])
            
            # -----------------------------------------------------------------
            # 6. Display Results cleanly
            # -----------------------------------------------------------------
            st.divider()
            
            res_col1, res_col2 = st.columns([1, 2])
            
            with res_col1:
                st.metric(label="Churn Probability", value=f"{churn_probability * 100:.1f}%")
                
            with res_col2:
                if churn_probability > 0.5:
                    st.markdown(f"""
                        <div class="churn-alert">
                            <h3 style='margin:0; color:#b71c1c;'>High Risk of Churn</h3>
                            <p style='margin:0; color:#333;'>This customer profile suggests they are likely to leave the bank. Consider engagement strategies.</p>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                        <div class="stay-alert">
                            <h3 style='margin:0; color:#1b5e20;'>Customer is Secure</h3>
                            <p style='margin:0; color:#333;'>This customer is highly likely to stay with the bank based on current metrics.</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
        except Exception as e:
            st.error(f"⚠️ **Processing Error:** {str(e)}")
            st.info("Check that your dataset columns exactly match the ones used during model training.")
            