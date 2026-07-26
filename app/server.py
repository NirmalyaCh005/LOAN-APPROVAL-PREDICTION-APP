import os
import sys
from flask import Flask, render_template, request, jsonify

# Add src module to Python path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from predict import LoanPredictor

app = Flask(__name__, template_folder='templates')
predictor = LoanPredictor()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    result = predictor.predict(
        gender=data.get('gender', 'Male'),
        married=data.get('married', 'Yes'),
        dependents=data.get('dependents', '0'),
        education=data.get('education', 'Graduate'),
        self_employed=data.get('self_employed', 'No'),
        loan_amount=float(data.get('loan_amount', 150.0)),
        loan_amount_term=float(data.get('loan_amount_term', 360.0)),
        credit_history=float(data.get('credit_history', 1.0)),
        property_area=data.get('property_area', 'Urban'),
        total_income=float(data.get('total_income', 6500.0))
    )
    return jsonify(result)

if __name__ == '__main__':
    print("Starting Loan Approval Web Server on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)
