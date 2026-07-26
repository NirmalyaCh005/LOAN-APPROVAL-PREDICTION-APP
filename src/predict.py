import os
import pickle
import numpy as np
import pandas as pd


class LoanPredictor:
    def __init__(self, model_path: str = None, scaler_path: str = None):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        if model_path is None:
            model_path = os.path.join(base_dir, 'models', 'loan_model.pkl')
        if scaler_path is None:
            scaler_path = os.path.join(base_dir, 'models', 'scaler.pkl')
            
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
            
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)

    def predict(self, gender: str, married: str, dependents: str, education: str,
                self_employed: str, loan_amount: float, loan_amount_term: float,
                credit_history: float, property_area: str, total_income: float) -> dict:
        """
        Takes raw user input, preprocesses it, and predicts loan approval status.
        """
        # Calculate EMI
        emi = loan_amount / loan_amount_term if loan_amount_term > 0 else 0.0

        # Encode Categoricals
        gender_enc = 1 if gender == 'Male' else 0
        married_enc = 1 if married == 'Yes' else 0
        education_enc = 1 if education == 'Graduate' else 0
        self_employed_enc = 1 if self_employed == 'Yes' else 0
        
        prop_map = {'Urban': 2, 'Semiurban': 1, 'Rural': 0}
        property_area_enc = prop_map.get(property_area, 1)

        dependents_enc = 3 if str(dependents) == '3+' else int(dependents)

        # Create DataFrame with exact column order expected by the model
        input_df = pd.DataFrame([{
            'gender': gender_enc,
            'married': married_enc,
            'dependents': dependents_enc,
            'education': education_enc,
            'self_employed': self_employed_enc,
            'loan_amount': loan_amount,
            'loan_amount_term': loan_amount_term,
            'credit_history': float(credit_history),
            'property_area': property_area_enc,
            'total_income': total_income,
            'EMI': emi
        }])

        # Scale numerical features
        num_cols = ['loan_amount', 'loan_amount_term', 'total_income', 'EMI']
        input_df[num_cols] = self.scaler.transform(input_df[num_cols])

        prediction = self.model.predict(input_df)[0]
        probabilities = self.model.predict_proba(input_df)[0] if hasattr(self.model, 'predict_proba') else [0, 0]

        return {
            'approved': bool(prediction == 1),
            'status': 'Approved' if prediction == 1 else 'Rejected',
            'confidence': float(max(probabilities)) if len(probabilities) > 0 else 1.0
        }
