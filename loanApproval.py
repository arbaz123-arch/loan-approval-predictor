import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Dataset load
df = pd.read_csv("loan_data.csv")
print("Dataset shape:", df.shape)
print(df.head())

# Features and target
X = df[["Income", "CreditScore", "LoanAmount"]]  
y = df["Approved"]  

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Evaluation
y_pred = model.predict(X_test_scaled)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model + scaler
joblib.dump((model, scaler), "loan_model.pkl")
print("✅ Model saved as loan_model.pkl")

