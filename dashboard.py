import os
import pandas as pd
import streamlit as st

from sklearn.ensemble import RandomForestClassifier


DATA_FOLDER = "data"

FEATURE_LABELS = {
    "rainfall_mm": "Rainfall",
    "streamflow_cfs": "Streamflow",
    "water_level_ft": "Water Level"
}

RISK_LABELS = {
    0: "Low Risk",
    1: "Moderate Risk",
    2: "High Risk"
}


st.set_page_config(
    page_title="AI Watershed Risk Dashboard",
    page_icon="🌊",
    layout="wide"
)

st.title("🌊 AI Watershed Risk Dashboard")
st.caption("A machine learning dashboard for USGS/NOAA watershed monitoring and explainable risk prediction.")

st.sidebar.title("Project Controls")
st.sidebar.info(
    """
    This dashboard uses USGS streamflow and water level data with NOAA/NWS precipitation data
    to estimate watershed risk using a Random Forest model.
    """
)


def get_available_states():
    if not os.path.exists(DATA_FOLDER):
        return []

    return sorted([
        file.replace("_watershed_data.csv", "")
        for file in os.listdir(DATA_FOLDER)
        if file.endswith("_watershed_data.csv")
    ])


def load_state_data(state):
    file_path = os.path.join(DATA_FOLDER, f"{state}_watershed_data.csv")
    df = pd.read_csv(file_path)

    df["date"] = pd.to_datetime(df["date"])
    df["rainfall_mm"] = df["rainfall_mm"].fillna(0)
    df = df.dropna(subset=["streamflow_cfs", "water_level_ft"])

    return df


def assign_dynamic_risk_labels(df):
    df = df.copy()

    stream_low = df["streamflow_cfs"].quantile(0.33)
    stream_high = df["streamflow_cfs"].quantile(0.66)

    level_low = df["water_level_ft"].quantile(0.33)
    level_high = df["water_level_ft"].quantile(0.66)

    rain_low = df["rainfall_mm"].quantile(0.33)
    rain_high = df["rainfall_mm"].quantile(0.66)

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

        if rain_high > 0 and row["rainfall_mm"] >= rain_high:
            score += 2
        elif rain_low > 0 and row["rainfall_mm"] >= rain_low:
            score += 1

        if score >= 4:
            return 2
        elif score >= 2:
            return 1
        return 0

    df["risk"] = df.apply(label_row, axis=1)
    df["risk_label"] = df["risk"].map(RISK_LABELS)

    return df


def train_model(df):
    features = ["rainfall_mm", "streamflow_cfs", "water_level_ft"]

    X = df[features]
    y = df["risk"].astype(int)

    if y.nunique() < 2:
        return None, features

    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X, y)

    return model, features


def percent_difference(value, average):
    if average == 0:
        return 0
    return ((value - average) / average) * 100


def format_direction(diff):
    if diff >= 0:
        return f"{diff:.1f}% above"
    return f"{abs(diff):.1f}% below"


def explain_prediction(site_df, scenario, prediction, model, features):
    rainfall = scenario["rainfall_mm"].iloc[0]
    streamflow = scenario["streamflow_cfs"].iloc[0]
    water_level = scenario["water_level_ft"].iloc[0]

    avg_rainfall = site_df["rainfall_mm"].mean()
    avg_streamflow = site_df["streamflow_cfs"].mean()
    avg_water_level = site_df["water_level_ft"].mean()

    rainfall_diff = percent_difference(rainfall, avg_rainfall)
    streamflow_diff = percent_difference(streamflow, avg_streamflow)
    water_level_diff = percent_difference(water_level, avg_water_level)

    importance_df = pd.DataFrame({
        "Feature": [FEATURE_LABELS[f] for f in features],
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    most_important = importance_df.iloc[0]["Feature"]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 2:
        st.error(f"Predicted Risk: {RISK_LABELS[prediction]}")
    elif prediction == 1:
        st.warning(f"Predicted Risk: {RISK_LABELS[prediction]}")
    else:
        st.success(f"Predicted Risk: {RISK_LABELS[prediction]}")

    st.subheader("Why this prediction?")

    st.markdown(
        f"""
        - Streamflow is **{format_direction(streamflow_diff)}** the selected site's historical average.
        - Water level is **{format_direction(water_level_diff)}** the selected site's historical average.
        - Rainfall is **{format_direction(rainfall_diff)}** the selected site's historical average.
        - The model considered **{most_important}** the most influential feature overall.
        """
    )

    st.info(
        "Note: This prototype uses dynamic percentile-based risk labels, not official flood-stage classifications."
    )

    comparison_df = pd.DataFrame({
        "Metric": ["Rainfall", "Streamflow", "Water Level"],
        "Scenario Value": [rainfall, streamflow, water_level],
        "Historical Average": [avg_rainfall, avg_streamflow, avg_water_level],
        "Difference (%)": [rainfall_diff, streamflow_diff, water_level_diff]
    })

    st.subheader("Historical Comparison")
    st.dataframe(comparison_df, use_container_width=True)

    st.subheader("Feature Importance")
    st.bar_chart(importance_df.set_index("Feature"))
    st.dataframe(importance_df, use_container_width=True)


states = get_available_states()

if not states:
    st.error("No watershed CSV files found in the data folder.")
    st.stop()

selected_state = st.sidebar.selectbox("Choose a state", states)

df = load_state_data(selected_state)
df = assign_dynamic_risk_labels(df)

sites = sorted(df["station_name"].unique())
selected_site = st.sidebar.selectbox("Choose a USGS station", sites)

site_df = df[df["station_name"] == selected_site].copy().sort_values("date")

latest = site_df.iloc[-1]

st.subheader(f"{selected_state} — {selected_site}")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("States Loaded", len(states))

with col2:
    st.metric("Stations in State", df["site_id"].nunique())

with col3:
    st.metric("Site Observations", len(site_df))

with col4:
    st.metric("Latest Risk", RISK_LABELS[int(latest["risk"])])


st.markdown("### Latest Site Conditions")

c1, c2, c3 = st.columns(3)

with c1:
    st.metric("Latest Rainfall", f"{latest['rainfall_mm']:.2f} mm")

with c2:
    st.metric("Latest Streamflow", f"{latest['streamflow_cfs']:.2f} cfs")

with c3:
    st.metric("Latest Water Level", f"{latest['water_level_ft']:.2f} ft")


overview_tab, trends_tab, prediction_tab, data_tab = st.tabs([
    "Overview",
    "Trends",
    "Prediction",
    "Raw Data"
])


with overview_tab:
    st.subheader("Risk Categories")

    st.markdown(
        """
        **Low Risk:** Normal or below-normal watershed conditions.  
        **Moderate Risk:** Elevated conditions that may require monitoring.  
        **High Risk:** Significantly elevated conditions compared with recent historical observations.
        """
    )

    risk_counts = site_df["risk_label"].value_counts()
    st.bar_chart(risk_counts)

    st.subheader("Project Workflow")

    st.markdown(
        """
        **USGS + NOAA/NWS Data → CSV Storage → Random Forest Model → Explainable AI Dashboard**
        """
    )


with trends_tab:
    st.subheader("Hydrology Trends")

    chart_df = site_df.set_index("date")[
        ["rainfall_mm", "streamflow_cfs", "water_level_ft"]
    ]

    st.line_chart(chart_df)

    st.subheader("Recent Observations")
    st.dataframe(site_df.tail(10), use_container_width=True)


with prediction_tab:
    st.subheader("Custom Explainable Risk Prediction")

    model, features = train_model(df)

    if model is None:
        st.warning("Not enough risk category variation to train a model for this state.")
    else:
        rainfall = st.number_input(
            "Rainfall mm",
            min_value=0.0,
            value=float(latest["rainfall_mm"])
        )

        streamflow = st.number_input(
            "Streamflow cfs",
            min_value=0.0,
            value=float(latest["streamflow_cfs"])
        )

        water_level = st.number_input(
            "Water Level ft",
            min_value=0.0,
            value=float(latest["water_level_ft"])
        )

        if st.button("Predict and Explain Risk"):
            scenario = pd.DataFrame([{
                "rainfall_mm": rainfall,
                "streamflow_cfs": streamflow,
                "water_level_ft": water_level
            }])

            prediction = model.predict(scenario)[0]

            explain_prediction(
                site_df=site_df,
                scenario=scenario,
                prediction=prediction,
                model=model,
                features=features
            )


with data_tab:
    st.subheader("Raw Site Data")

    st.dataframe(site_df, use_container_width=True)

    csv = site_df.to_csv(index=False)

    st.download_button(
        label="Download selected site CSV",
        data=csv,
        file_name=f"{selected_state}_{selected_site[:25].replace(' ', '_')}_watershed_data.csv",
        mime="text/csv"
    )