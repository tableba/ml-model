# data_functions.py

import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def clean_data():
    """
    Load and clean the wine quality dataset.
    Target column: 'type'
    """
    df = pd.read_csv("wine_data.csv")  # <-- make sure your dataset file name matches

    # Drop duplicates if any
    df = df.drop_duplicates()

    # Ensure there are no missing values (should be clean already)
    df.dropna(inplace=True)

    # Optional: reset index for cleanliness
    df.reset_index(drop=True, inplace=True)

    return df


def pipeline_build(train_x, train_y, model=None):
    """
    Build a preprocessing + modeling pipeline.
    """

    if model is None:
        raise ValueError("Model must be provided to build the pipeline.")

    # Numerical features
    num_features = [
        "fixed acidity",
        "volatile acidity",
        "citric acid",
        "residual sugar",
        "chlorides",
        "free sulfur dioxide",
        "total sulfur dioxide",
        "density",
        "pH",
        "sulphates",
        "alcohol",
        "quality"  # include quality as a feature now
    ]

    # No categorical predictors in this dataset (since target is 'type')
    cat_features = []

    # Define transformations
    preprocessing = ColumnTransformer(
        transformers=[
            ("num_preproc", StandardScaler(), num_features)
        ],
        remainder='drop'
    )

    # Build pipeline
    pipeline = Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("model", model)
    ])

    pipeline.fit(train_x, train_y)

    return pipeline


if __name__ == "__main__":
    df = clean_data()
    print("Data preview:")
    print(df.head())
    print("\nColumns:", df.columns.tolist())

