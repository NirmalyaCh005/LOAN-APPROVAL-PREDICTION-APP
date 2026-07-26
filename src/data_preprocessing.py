import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


def load_data(file_path: str) -> pd.DataFrame:
    """Load dataset from a CSV file."""
    return pd.read_csv(file_path)


def feature_engineering(data: pd.DataFrame) -> pd.DataFrame:
    """
    Perform feature engineering:
    - Calculates total_income = applicant_income + coapplicant_income
    - Calculates EMI = loan_amount / loan_amount_term
    - Drops unnecessary columns if present.
    """
    df = data.copy()
    
    if 'loan_id' in df.columns:
        df.drop(columns=['loan_id'], inplace=True)
        
    if 'applicant_income' in df.columns and 'coapplicant_income' in df.columns:
        df['total_income'] = df['applicant_income'] + df['coapplicant_income']
        df.drop(columns=['applicant_income', 'coapplicant_income'], inplace=True)
        
    if 'loan_amount' in df.columns and 'loan_amount_term' in df.columns:
        df['EMI'] = df['loan_amount'] / df['loan_amount_term']
        
    return df


def impute_and_encode(X_train: pd.DataFrame, X_test: pd.DataFrame = None):
    """
    Imputes missing values and encodes categorical variables.
    Fills numerical columns with mean and categorical columns with mode.
    """
    X_tr = X_train.copy()
    X_te = X_test.copy() if X_test is not None else None
    
    # 1. Imputation
    num_cols = X_tr.select_dtypes(include=['number']).columns
    cat_cols = X_tr.select_dtypes(include=['object', 'category']).columns
    
    for col in num_cols:
        mean_val = X_tr[col].mean()
        X_tr[col] = X_tr[col].fillna(mean_val)
        if X_te is not None:
            X_te[col] = X_te[col].fillna(mean_val)
            
    for col in cat_cols:
        mode_val = X_tr[col].mode()[0] if not X_tr[col].mode().empty else 'Male'
        X_tr[col] = X_tr[col].fillna(mode_val)
        if X_te is not None:
            X_te[col] = X_te[col].fillna(mode_val)
            
    # 2. Categorical Encoding & Mapping Function
    def apply_mappings(df: pd.DataFrame) -> pd.DataFrame:
        mapped_df = df.copy()
        
        # Binary mappings
        mapped_df['gender'] = mapped_df['gender'].map({'Male': 1, 'Female': 0}).fillna(1).astype(int)
        mapped_df['married'] = mapped_df['married'].map({'Yes': 1, 'No': 0}).fillna(1).astype(int)
        mapped_df['education'] = mapped_df['education'].map({'Graduate': 1, 'Not Graduate': 0}).fillna(1).astype(int)
        mapped_df['self_employed'] = mapped_df['self_employed'].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)
        
        # Property area mapping
        prop_map = {'Rural': 0, 'Semiurban': 1, 'Urban': 2}
        mapped_df['property_area'] = mapped_df['property_area'].map(prop_map).fillna(1).astype(int)
        
        # Dependents mapping
        if 'dependents' in mapped_df.columns:
            mapped_df['dependents'] = mapped_df['dependents'].replace('3+', 3).astype(int)
            
        return mapped_df

    X_tr_proc = apply_mappings(X_tr)
    X_te_proc = apply_mappings(X_te) if X_te is not None else None

    return (X_tr_proc, X_te_proc) if X_te is not None else X_tr_proc


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame = None, scaler: MinMaxScaler = None):
    """
    Scales numerical features using MinMaxScaler.
    """
    X_tr = X_train.copy()
    X_te = X_test.copy() if X_test is not None else None
    
    num_cols = ['loan_amount', 'loan_amount_term', 'total_income', 'EMI']
    num_cols_present = [col for col in num_cols if col in X_tr.columns]
    
    if scaler is None:
        scaler = MinMaxScaler()
        X_tr[num_cols_present] = scaler.fit_transform(X_tr[num_cols_present])
    else:
        X_tr[num_cols_present] = scaler.transform(X_tr[num_cols_present])
        
    if X_te is not None:
        X_te[num_cols_present] = scaler.transform(X_te[num_cols_present])
        return X_tr, X_te, scaler
        
    return X_tr, scaler
