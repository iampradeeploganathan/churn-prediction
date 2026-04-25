import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, recall_score


# -----------------------------
# 1. Load Data
# -----------------------------
def load_data(path):
    return pd.read_excel(path)


# -----------------------------
# 2. Preprocessing
# -----------------------------
def preprocess(df):
    df = df.copy()

    # Remove leakage columns
    df.drop([
        'Churn Label',
        'Churn Score',
        'CLTV',
        'Churn Reason'
    ], axis=1, inplace=True, errors='ignore')

    # Drop unnecessary columns
    df.drop(['CustomerID'], axis=1, inplace=True, errors='ignore')

    # Convert Total Charges
    df['Total Charges'] = pd.to_numeric(df['Total Charges'], errors='coerce')

    # Fill missing
    df.fillna(df.median(numeric_only=True), inplace=True)

    # Target
    df['Churn Value'] = df['Churn Value'].astype(int)

    # Encoding
    df = pd.get_dummies(df, drop_first=True)

    return df


# -----------------------------
# 3. Split
# -----------------------------
def split_data(df):
    X = df.drop('Churn Value', axis=1)
    y = df['Churn Value']
    return train_test_split(X, y, test_size=0.2, random_state=42)


# -----------------------------
# 4. Scaling
# -----------------------------
def scale_data(X_train, X_test):
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test), scaler


# -----------------------------
# 5. Logistic Regression
# -----------------------------
def train_lr(X_train, y_train):
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model


# -----------------------------
# 6. Random Forest
# -----------------------------
def train_rf(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


# -----------------------------
# 7. Threshold Tuning
# -----------------------------
def find_best_threshold(model, X_test, y_test):
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n--- Threshold Tuning ---\n")

    best_t = 0
    best_recall = 0

    for t in np.arange(0.1, 0.9, 0.05):
        y_pred = (y_prob >= t).astype(int)
        recall = recall_score(y_test, y_pred)

        print(f"Threshold: {t:.2f} | Recall: {recall:.3f}")

        if recall > best_recall:
            best_recall = recall
            best_t = t

    print(f"\nBest Threshold: {best_t:.2f} | Best Recall: {best_recall:.3f}")
    return best_t


# -----------------------------
# 8. Evaluation
# -----------------------------
def evaluate(model, X_test, y_test, threshold=0.5):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:\n")
    print(confusion_matrix(y_test, y_pred))


# -----------------------------
# 9. MAIN
# -----------------------------
def main():
    print("Running pipeline...\n")

    # Load
    df = load_data("C:/Users/hoher/Documents/PROJECTS/Churn Prediction(Recall)/data/Telco_customer_churn.xlsx")

    # Preprocess
    df = preprocess(df)

    # Split
    X_train, X_test, y_train, y_test = split_data(df)

    # Scale (for LR only)
    X_train_scaled, X_test_scaled, scaler = scale_data(X_train, X_test)

    # -----------------
    # Logistic Regression
    # -----------------
    print("\n===== LOGISTIC REGRESSION =====")
    lr_model = train_lr(X_train_scaled, y_train)

    best_t = find_best_threshold(lr_model, X_test_scaled, y_test)
    evaluate(lr_model, X_test_scaled, y_test, threshold=best_t)

    # -----------------
    # Random Forest
    # -----------------
    print("\n===== RANDOM FOREST =====")
    rf_model = train_rf(X_train, y_train)

    # Run tuning just for analysis
    find_best_threshold(rf_model, X_test, y_test)

    # Manually choosing better trade-off threshold
    best_t_rf = 0.30

    print(f"\nUsing Adjusted Threshold for RF: {best_t_rf}\n")

    evaluate(rf_model, X_test, y_test, threshold=best_t_rf)

    import joblib

    # Save model
    joblib.dump(rf_model, "model.pkl")

    # Save scaler (not needed for RF but keep for consistency)
    joblib.dump(scaler, "scaler.pkl")

    # Save feature columns
    joblib.dump(X_train.columns.tolist(), "columns.pkl")

if __name__ == "__main__":
    main()

