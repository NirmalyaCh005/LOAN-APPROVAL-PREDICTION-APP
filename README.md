# 🏦 Loan Approval Prediction App

A full-stack, modular Machine Learning project and interactive Streamlit web application for predicting bank loan approval status based on applicant financial profiles, credit history, and loan details.

---

## 📁 Repository File Structure

```text
loan-approval-prediction-app/
│
├── data/
│   └── loan_data.csv               # Primary dataset containing applicant profiles
│
├── models/
│   ├── loan_model.pkl              # Saved Random Forest Classifier model
│   └── scaler.pkl                  # Fitted MinMaxScaler object
│
├── src/                            # Modular Python source code
│   ├── __init__.py                 # Package initializer
│   ├── data_preprocessing.py      # Feature engineering, imputation & encoding
│   ├── train.py                    # Training, hyperparameter tuning & evaluation
│   └── predict.py                  # Inference pipeline for predictions
│
├── app/
│   └── app.py                      # Interactive Streamlit Web Application
│
├── notebooks/
│   └── FINAL_PROJECT.ipynb        # Original Google Colab / Jupyter Notebook
│
├── .gitignore                      # Git ignore rules for Python & venv
├── requirements.txt                # Project Python dependencies
└── README.md                       # Complete step-by-step project guide
```

---

## 🛠️ Step-by-Step Setup & Installation Guide

### Step 1: Clone the Repository
```bash
git clone https://github.com/your-username/loan-approval-prediction-app.git
cd loan-approval-prediction-app
```

### Step 2: Create and Activate a Virtual Environment
- **On Windows (PowerShell):**
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  ```
- **On macOS / Linux:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Model Training & Evaluation

To preprocess data, tune hyperparameters using `GridSearchCV`, evaluate the Random Forest model, and save model artifacts to `models/`:

```bash
python src/train.py
```

### Key Machine Learning Steps:
1. **Feature Engineering**:
   - `Total Income` = `Applicant Income` + `Coapplicant Income`
   - `EMI` = `Loan Amount` / `Loan Term`
2. **Missing Value Imputation**:
   - Numerical features imputed using training data mean.
   - Categorical features imputed using training data mode.
3. **Categorical Encoding**:
   - Binary mappings for `Gender`, `Married`, `Education`, `Self_Employed`.
   - Numeric ordinal mapping for `Property_Area` (`Rural`: 0, `Semiurban`: 1, `Urban`: 2).
4. **MinMax Scaling**:
   - `Loan Amount`, `Loan Amount Term`, `Total Income`, and `EMI` scaled between [0, 1].

---

## 💻 Running the Streamlit Web Application

Launch the user-friendly Streamlit web app:

```bash
streamlit run app/app.py
```

Once launched, navigate to `http://localhost:8501` in your browser.

### Features of the Web App:
- **Interactive Controls**: Select boxes and numeric inputs for all applicant profile fields.
- **Dynamic Metrics**: Instant calculation of total monthly income and estimated EMI.
- **Real-Time Prediction**: Visual feedback showing whether the application is **Approved ✅** or **Rejected ❌** alongside model confidence percentage.

---

## 📊 Dataset Schema

| Column Name | Description | Data Type |
|---|---|---|
| `gender` | Male / Female | Categorical |
| `married` | Applicant marital status (Yes / No) | Categorical |
| `dependents` | Number of dependents (0, 1, 2, 3+) | Categorical / Integer |
| `education` | Graduate / Not Graduate | Categorical |
| `self_employed` | Self employed status (Yes / No) | Categorical |
| `applicant_income` | Primary applicant income ($) | Numerical |
| `coapplicant_income` | Co-applicant income ($) | Numerical |
| `loan_amount` | Requested loan amount (in thousands $) | Numerical |
| `loan_amount_term` | Term of loan in months | Numerical |
| `credit_history` | Credit history meets guidelines (1.0 = Good, 0.0 = Bad) | Numerical |
| `property_area` | Urban / Semiurban / Rural | Categorical |
| `loan_status` | Target variable: Approved (Y) / Rejected (N) | Categorical |

---

## 📤 Pushing to GitHub

To publish this project to GitHub:

```bash
git init
git add .
git commit -m "Initial commit: Modular Loan Approval Prediction App"
git branch -M main
git remote add origin https://github.com/your-username/loan-approval-prediction-app.git
git push -u origin main
```

---

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
