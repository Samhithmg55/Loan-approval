import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


MODEL_PATH = "loan_model.pkl"
SCALER_PATH = "scaler.pkl"


def load_data(path):
    df = pd.read_csv('/Users/dheerajkondeti/Desktop/loan-approval-classifier/data.csv')
    return df


def preprocess_data(df):
    df = df.copy()

    # Encode categorical column
    le = LabelEncoder()
    df["employment_status"] = le.fit_transform(df["employment_status"])

    X = df.drop(columns=["approved"])
    y = df["approved"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, le


def train_model(X_train, y_train):
    model = LogisticRegression()
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)

    print("\n=== Model Evaluation ===")
    print("Accuracy:", acc)
    print("Confusion Matrix:\n", cm)
    print("\nClassification Report:\n", classification_report(y_test, predictions))


def save_artifacts(model, scaler):
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print("\nModel and scaler saved successfully.")


def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("\nModel and scaler loaded.")
    return model, scaler


def predict_loan(model, scaler, le):
    print("\nEnter applicant details:")

    age = float(input("Age: "))
    income = float(input("Annual Income: "))
    loan_amount = float(input("Loan Amount: "))
    credit_score = float(input("Credit Score: "))
    employment_status = input("Employment Status (employed/self-employed/unemployed): ").strip()

    emp_encoded = le.transform([employment_status])[0]

    input_df = pd.DataFrame([[age, income, loan_amount, credit_score, emp_encoded]],
                            columns=["age", "income", "loan_amount", "credit_score", "employment_status"])

    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        print("\n✅ Loan Approved")
    else:
        print("\n❌ Loan Rejected")


def main():
    print("=== Loan Approval Prediction System ===")

    # Load data
    df = load_data("data.csv")
    print("\nDataset Preview:")
    print(df.head())

    # Preprocess
    X, y, scaler, le = preprocess_data(df)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train
    model = train_model(X_train, y_train)

    # Evaluate
    evaluate_model(model, X_test, y_test)

    # Save model
    save_artifacts(model, scaler)

    # Prediction loop
    while True:
        choice = input("\nDo you want to predict a new loan approval? (y/n): ").lower()
        if choice == "y":
            predict_loan(model, scaler, le)
        else:
            print("Exiting...")
            break


if __name__ == "__main__":
    main()