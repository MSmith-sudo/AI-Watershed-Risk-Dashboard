import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


DATA_FOLDER = "data"


def load_state_csv():
    state = input("Which state CSV do you want to train on? Example: MD: ").strip().upper()
    file_path = os.path.join(DATA_FOLDER, f"{state}_watershed_data.csv")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find {file_path}")

    df = pd.read_csv(file_path)
    return state, df


def clean_data(df):
    print("\nBefore cleaning:")
    print(f"Rows: {len(df)}")

    print("\nMissing values before cleaning:")
    print(df[["rainfall_mm", "streamflow_cfs", "water_level_ft"]].isnull().sum())

    # Historical USGS rows may not have rainfall because NOAA data is forecast-based.
    df["rainfall_mm"] = df["rainfall_mm"].fillna(0)

    # Remove future forecast rows that have rainfall but no streamflow/water level.
    df = df.dropna(subset=["streamflow_cfs", "water_level_ft"])

    print("\nAfter cleaning:")
    print(f"Rows: {len(df)}")

    print("\nStreamflow summary:")
    print(df["streamflow_cfs"].describe())

    print("\nWater level summary:")
    print(df["water_level_ft"].describe())

    print("\nRainfall summary:")
    print(df["rainfall_mm"].describe())

    return df


def assign_dynamic_risk_labels(df):
    """
    Creates Low / Moderate / High risk labels using percentiles.

    This is better than hardcoded thresholds because different streams
    have very different normal ranges.
    """

    stream_low = df["streamflow_cfs"].quantile(0.33)
    stream_high = df["streamflow_cfs"].quantile(0.66)

    level_low = df["water_level_ft"].quantile(0.33)
    level_high = df["water_level_ft"].quantile(0.66)

    rain_low = df["rainfall_mm"].quantile(0.33)
    rain_high = df["rainfall_mm"].quantile(0.66)

    print("\nDynamic Thresholds:")
    print("-------------------")
    print(f"Streamflow moderate threshold: {stream_low:.2f}")
    print(f"Streamflow high threshold: {stream_high:.2f}")
    print(f"Water level moderate threshold: {level_low:.2f}")
    print(f"Water level high threshold: {level_high:.2f}")
    print(f"Rainfall moderate threshold: {rain_low:.2f}")
    print(f"Rainfall high threshold: {rain_high:.2f}")

    def label_row(row):
        score = 0

        if row["streamflow_cfs"] >= stream_high:
            score += 2
        elif row["streamflow_cfs"] >= stream_low:
            score += 1

        if row["water_level_ft"] >= level_high:
            score += 2
        elif row["water_level_ft"] >= level_low:
            score += 1

        if row["rainfall_mm"] >= rain_high and rain_high > 0:
            score += 2
        elif row["rainfall_mm"] >= rain_low and rain_low > 0:
            score += 1

        if score >= 4:
            return 2  # High Risk
        elif score >= 2:
            return 1  # Moderate Risk
        else:
            return 0  # Low Risk

    df["risk"] = df.apply(label_row, axis=1)

    return df


def prepare_features(df):
    features = [
        "rainfall_mm",
        "streamflow_cfs",
        "water_level_ft"
    ]

    X = df[features]
    y = df["risk"].astype(int)

    return X, y, features


def train_model(X, y):
    if len(X) < 10:
        print("\nWarning: You have fewer than 10 usable rows.")
        print("The model can still run, but results may not be reliable.")

    if y.nunique() < 2:
        raise ValueError(
            "The dataset only has one risk category. "
            "Try collecting more days or more sites."
        )

    stratify_option = y if y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=stratify_option
    )

    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, y_test, predictions


def print_feature_importance(model, features):
    importance_df = pd.DataFrame({
        "feature": features,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    print("\nFeature Importance:")
    print("-------------------")
    print(importance_df.to_string(index=False))


def predict_custom_scenario(model):
    print("\nStretch Goal: Predict a Custom Scenario")
    print("---------------------------------------")

    rainfall = float(input("Enter rainfall in mm. Example: 25: "))
    streamflow = float(input("Enter streamflow in cfs. Example: 12: "))
    water_level = float(input("Enter water level in ft. Example: 4.8: "))

    scenario = pd.DataFrame([{
        "rainfall_mm": rainfall,
        "streamflow_cfs": streamflow,
        "water_level_ft": water_level
    }])

    prediction = model.predict(scenario)[0]

    labels = {
        0: "Low Risk",
        1: "Moderate Risk",
        2: "High Risk"
    }

    print(f"\nPredicted Risk: {labels[prediction]}")


def main():
    print("Tuesday: Hydrology AI Risk Model")
    print("--------------------------------")

    state, df = load_state_csv()

    print(f"\nLoaded {len(df)} rows from {state}.")

    df = clean_data(df)
    df = assign_dynamic_risk_labels(df)

    print("\nRisk category counts:")
    print(df["risk"].value_counts().sort_index())

    X, y, features = prepare_features(df)

    model, accuracy, y_test, predictions = train_model(X, y)

    print(f"\nModel Accuracy: {accuracy:.2%}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2],
        target_names=["Low Risk", "Moderate Risk", "High Risk"],
        zero_division=0
    ))

    print_feature_importance(model, features)

    predict_custom_scenario(model)


if __name__ == "__main__":
    main()