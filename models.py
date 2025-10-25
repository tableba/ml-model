from data_functions import clean_data, pipeline_build
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score, confusion_matrix, classification_report
)
import pandas as pd

TARGET_COL = "type"

# Load and split data
df = clean_data()
x = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

train_x, test_x, train_y, test_y = train_test_split(x, y, test_size=0.2, random_state=42)


def logistic_regression_model():
    pipeline = pipeline_build(train_x, train_y, LogisticRegression(max_iter=1000))
    pred_y = pipeline.predict(test_x)

    print("=== LOGISTIC REGRESSION EVALUATION ===")
    print(f"F1 Score: {f1_score(test_y, pred_y, average='weighted'):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(test_y, pred_y))
    print("\nClassification Report:")
    print(classification_report(test_y, pred_y))


def check_data(df):
    print("Data shape:", df.shape)
    print("\nMissing values:\n", df.isna().sum())
    print("\nData types:\n", df.dtypes)
    print("\nSample data:\n", df.head())


if __name__ == "__main__":
    check_data(df)
    logistic_regression_model()
