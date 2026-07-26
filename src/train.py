import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from data_preprocessing import load_data, feature_engineering, impute_and_encode, scale_features


def train_model():
    # File paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'loan_data.csv')
    model_dir = os.path.join(base_dir, 'models')
    model_path = os.path.join(model_dir, 'loan_model.pkl')
    scaler_path = os.path.join(model_dir, 'scaler.pkl')

    os.makedirs(model_dir, exist_ok=True)

    print(f"Loading data from: {data_path}")
    raw_data = load_data(data_path)

    print("Performing feature engineering...")
    data = feature_engineering(raw_data)

    X = data.drop(columns=['loan_status'])
    y = data['loan_status'].map({'Y': 1, 'N': 0})

    print("Splitting dataset into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Preprocessing & encoding categorical features...")
    X_train_proc, X_test_proc = impute_and_encode(X_train, X_test)

    print("Scaling numerical features...")
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train_proc, X_test_proc)

    print("Tuning RandomForestClassifier hyperparameters with GridSearchCV...")
    params = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 10],
        'min_samples_split': [2, 5]
    }
    rf = RandomForestClassifier(random_state=42)
    grid = GridSearchCV(rf, params, cv=3, scoring='accuracy')
    grid.fit(X_train_scaled, y_train)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    print("\n--- Model Training & Evaluation Results ---")
    print(f"Best Parameters: {grid.best_params_}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%\n")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print(f"Saving model to {model_path}...")
    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)

    print(f"Saving scaler to {scaler_path}...")
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)

    print("Training complete successfully!")


if __name__ == '__main__':
    train_model()
