import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Page config
st.set_page_config(
    page_title="Cardiovascular Risk Prediction",
    page_icon="❤️",
    layout="wide"
)

# Custom CSS for premium look
st.markdown("""
<style>
    .main {
        background-color: #0E1117;
    }
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .stButton>button {
        background-color: #ff4b4b;
        color: white;
        border-radius: 20px;
        padding: 10px 24px;
        border: none;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #ff3333;
        transform: scale(1.05);
    }
    .stSlider > div > div > div > div {
        background-color: #ff4b4b;
    }
    .css-1d391kg {
        background-color: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border-radius: 10px;
        padding: 20px;
    }
    h1, h2, h3 {
        color: #ffffff;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    p {
        color: #e0e0e0;
    }
</style>
""", unsafe_allow_html=True)

# Application Title
st.title("❤️ Cardiovascular Risk Prediction AI")
st.markdown("### Predict your 10-year risk of Coronary Heart Disease with advanced Machine Learning")

# Load columns
@st.cache_resource
def load_model():
    try:
        model = joblib.load('cardiovascular_model.pkl')
        return model
    except Exception as e:
        return None

model = load_model()

if model is None:
    st.error("Model not found! Please run train_model.py first to generate the model file.")
    st.stop()

# Sidebar for inputs
st.sidebar.header("Patient Data Input")
st.sidebar.markdown("Enter patient details below:")

def user_input_features():
    # Mappings for clearer user experience
    education_map = {
        "1: Some High School": 1.0,
        "2: High School / GED": 2.0,
        "3: Some College / Vocational": 3.0,
        "4: College Degree": 4.0
    }
    
    sex_map = {
        "Male": "M",
        "Female": "F"
    }

    smoking_map = {
        "Yes": "YES",
        "No": "NO"
    }
    
    binary_map = {
        "No": 0.0,
        "Yes": 1.0
    }

    col1, col2 = st.columns(2)
    
    with col1:
        age = st.slider("Age", 30, 80, 50)
        
        sex_label = st.selectbox("Sex", list(sex_map.keys()))
        sex = sex_map[sex_label]
        
        education_label = st.selectbox("Education Level", list(education_map.keys()))
        education = education_map[education_label]
        
        smoking_label = st.selectbox("Current Smoker?", list(smoking_map.keys()))
        is_smoking = smoking_map[smoking_label]
        
        cigsPerDay = st.slider("Cigarettes Per Day", 0, 70, 0) if is_smoking == "YES" else 0
        
        bp_meds_label = st.selectbox("On Blood Pressure Medication?", list(binary_map.keys()))
        BPMeds = binary_map[bp_meds_label]
        
        stroke_label = st.selectbox("History of Stroke?", list(binary_map.keys()))
        prevalentStroke = binary_map[stroke_label]

    with col2:
        hyp_label = st.selectbox("Prevalent Hypertension?", list(binary_map.keys()))
        prevalentHyp = binary_map[hyp_label]
        
        diabetes_label = st.selectbox("History of Diabetes?", list(binary_map.keys()))
        diabetes = binary_map[diabetes_label]
        
        totChol = st.slider("Total Cholesterol (mg/dL)", 100.0, 600.0, 200.0)
        sysBP = st.slider("Systolic Blood Pressure", 80.0, 300.0, 120.0)
        diaBP = st.slider("Diastolic Blood Pressure", 40.0, 150.0, 80.0)
        BMI = st.slider("BMI", 15.0, 50.0, 25.0)
        heartRate = st.slider("Heart Rate (bpm)", 40.0, 150.0, 75.0)
        glucose = st.slider("Glucose Level (mg/dL)", 40.0, 400.0, 80.0)

    data = {
        'age': age,
        'education': education,
        'sex': sex,
        'is_smoking': is_smoking,
        'cigsPerDay': cigsPerDay,
        'BPMeds': BPMeds,
        'prevalentStroke': prevalentStroke,
        'prevalentHyp': prevalentHyp,
        'diabetes': diabetes,
        'totChol': totChol,
        'sysBP': sysBP,
        'diaBP': diaBP,
        'BMI': BMI,
        'heartRate': heartRate,
        'glucose': glucose
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# Display input
with st.expander("View Input Data"):
    st.dataframe(input_df)

# Prediction button
if st.button("Predict Risk"):
    with st.spinner('Analyzing...'):
        try:
            prediction = model.predict(input_df)
            probability = model.predict_proba(input_df)[0][1]

            st.markdown("---")
            if prediction[0] == 1:
                st.error(f"⚠️ **High Risk Detected**")
                st.markdown(f"The model predicts a high probability (**{probability:.1%}**) of Coronary Heart Disease in the next 10 years.")
                st.markdown("Please consult a cardiologist immediately.")
            else:
                st.success(f"✅ **Low Risk Detected**")
                st.markdown(f"The model predicts a low probability (**{probability:.1%}**) of Coronary Heart Disease in the next 10 years.")
                st.markdown("Keep maintaining a healthy lifestyle!")
                
        except Exception as e:
            st.error(f"Error during prediction: {e}")
            st.info("Ensure the input data types match the training data.")

st.markdown("---")
st.markdown("Created with ❤️ by Antigravity")
