import os
import sys
import streamlit as st

# Add src to Python path for seamless importing
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

try:
    from predict import LoanPredictor
except ImportError:
    st.error("Could not import LoanPredictor from src/predict.py. Ensure your project structure is intact.")

# Page Configuration
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide"
)

# Custom CSS for Premium Design
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #1E88E5 0%, #1565C0 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #555555;
        margin-bottom: 2rem;
    }
    .card {
        background-color: #F8F9FA;
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #E9ECEF;
        margin-bottom: 1.5rem;
    }
    .status-approved {
        background-color: #D4EDDA;
        color: #155724;
        padding: 1rem;
        border-radius: 8px;
        font-size: 1.5rem;
        font-weight: 600;
        text-align: center;
    }
    .status-rejected {
        background-color: #F8D7DA;
        color: #721C24;
        padding: 1rem;
        border-radius: 8px;
        font-size: 1.5rem;
        font-weight: 600;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# App Title & Description
st.markdown('<div class="main-header">🏦 Loan Approval Prediction App</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Automated Machine Learning system to predict loan application approval based on applicant profile and financial history.</div>', unsafe_allow_html=True)

# Main Form Layout
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("👤 Applicant Profile")
    gender = st.selectbox('Gender', ['Male', 'Female'])
    married = st.selectbox('Marital Status', ['Yes', 'No'])
    dependents = st.selectbox('Number of Dependents', ['0', '1', '2', '3+'])
    education = st.selectbox('Education Level', ['Graduate', 'Not Graduate'])
    self_employed = st.selectbox('Self Employed', ['No', 'Yes'])

with col2:
    st.subheader("💰 Financial & Credit Details")
    applicant_income = st.number_input('Applicant Income ($/month)', min_value=0.0, value=5000.0, step=500.0)
    coapplicant_income = st.number_input('Co-applicant Income ($/month)', min_value=0.0, value=1500.0, step=500.0)
    loan_amount = st.number_input('Loan Amount (in Thousands $)', min_value=10.0, value=150.0, step=10.0)
    loan_amount_term = st.number_input('Loan Term (in months)', min_value=12.0, value=360.0, step=12.0)
    credit_history = st.selectbox('Credit History', [1, 0], format_func=lambda x: 'Good (1.0)' if x == 1 else 'Bad (0.0)')
    property_area = st.selectbox('Property Area', ['Semiurban', 'Urban', 'Rural'])

total_income = applicant_income + coapplicant_income
calculated_emi = (loan_amount / loan_amount_term) if loan_amount_term > 0 else 0

st.markdown("---")
metric_col1, metric_col2, metric_col3 = st.columns(3)
metric_col1.metric("Calculated Total Monthly Income", f"${total_income:,.2f}")
metric_col2.metric("Requested Loan Amount", f"${loan_amount * 1000:,.2f}")
metric_col3.metric("Estimated Monthly EMI", f"${calculated_emi * 1000:,.2f}")

st.markdown("---")

# Prediction Action
if st.button('🚀 Predict Loan Approval Status', type="primary", use_container_width=True):
    try:
        predictor = LoanPredictor()
        result = predictor.predict(
            gender=gender,
            married=married,
            dependents=dependents,
            education=education,
            self_employed=self_employed,
            loan_amount=loan_amount,
            loan_amount_term=loan_amount_term,
            credit_history=credit_history,
            property_area=property_area,
            total_income=total_income
        )
        
        st.subheader("📊 Prediction Results")
        if result['approved']:
            st.markdown(f'<div class="status-approved">✅ Loan Application Approved (Confidence: {result["confidence"]*100:.1f}%)</div>', unsafe_allow_html=True)
            st.balloons()
        else:
            st.markdown(f'<div class="status-rejected">❌ Loan Application Rejected (Confidence: {result["confidence"]*100:.1f}%)</div>', unsafe_allow_html=True)
            
    except Exception as e:
        st.error(f"An error occurred during prediction: {str(e)}")
