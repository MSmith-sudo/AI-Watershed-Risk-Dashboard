import os
import time
import requests
import pandas as pd


DATA_FOLDER = "data"

HEADERS = {
    "User-Agent": "MelvinHydrologyAIProject/1.0 (msmit640@uncc.edu)",
    "Accept": "application/geo+json"
}

PARAMETERS = {
    "00060": "streamflow_cfs",
    "00065": "water_level_ft"
}


def fetch_usgs_sites_by_state(state_code, max_sites=5):
    url = "https://waterservices.usgs.gov/nwis/site/"

    params = {
        "format": "rdb",
        "stateCd": state_code,
        "siteType": "ST",
        "hasDataTypeCd": "iv",
        "parameterCd": "00060,00065",
        "siteStatus": "active"
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    lines = response.text.splitlines()
    data_lines = [line for line in lines if line and not line.startswith("#")]

    if len(data_lines) < 3:
        return pd.DataFrame()

    header = data_lines[0].split("\t")
    rows = [line.split("\t") for line in data_lines[2:]]

    df = pd.DataFrame(rows, columns=header)

    keep_cols = ["site_no", "station_nm", "dec_lat_va", "dec_long_va"]
    df = df[keep_cols].dropna()

    return df.head(max_sites)


def fetch_usgs_data(site_id, days_back=7):
    url = "https://waterservices.usgs.gov/nwis/iv/"

    params = {
        "format": "json",
        "sites": site_id,
        "parameterCd": "00060,00065",
        "period": f"P{days_back}D",
        "siteStatus": "all"
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()
    records = []

    for series in data["value"].get("timeSeries", []):
        parameter_code = series["variable"]["variableCode"][0]["value"]
        column_name = PARAMETERS.get(parameter_code)

        if not column_name:
            continue

        for value_item in series["values"][0]["value"]:
            records.append({
                "datetime": value_item["dateTime"],
                "parameter": column_name,
                "value": float(value_item["value"])
            })

    df = pd.DataFrame(records)

    if df.empty:
        return pd.DataFrame(columns=["date", "streamflow_cfs", "water_level_ft"])

    df["datetime"] = pd.to_datetime(df["datetime"])
    df["date"] = df["datetime"].dt.date

    daily = df.pivot_table(
        index="date",
        columns="parameter",
        values="value",
        aggfunc="mean"
    ).reset_index()

    return daily


def get_nws_grid_url(latitude, longitude):
    url = f"https://api.weather.gov/points/{latitude},{longitude}"

    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()

    return response.json()["properties"]["forecastGridData"]


def fetch_noaa_precipitation(latitude, longitude):
    grid_url = get_nws_grid_url(latitude, longitude)

    response = requests.get(grid_url, headers=HEADERS, timeout=30)
    response.raise_for_status()

    data = response.json()
    precip_values = data["properties"]["quantitativePrecipitation"]["values"]

    records = []

    for item in precip_values:
        start_time = item["validTime"].split("/")[0]
        amount_mm = item["value"]

        records.append({
            "datetime": start_time,
            "rainfall_mm": amount_mm if amount_mm is not None else 0
        })

    df = pd.DataFrame(records)

    if df.empty:
        return pd.DataFrame(columns=["date", "rainfall_mm"])

    df["datetime"] = pd.to_datetime(df["datetime"])
    df["date"] = df["datetime"].dt.date

    return df.groupby("date", as_index=False)["rainfall_mm"].sum()


def build_site_dataset(state_code, site_row, days_back):
    site_id = site_row["site_no"]
    station_name = site_row["station_nm"]
    latitude = float(site_row["dec_lat_va"])
    longitude = float(site_row["dec_long_va"])

    print(f"  Pulling site {site_id}: {station_name}")

    usgs_df = fetch_usgs_data(site_id, days_back)
    rain_df = fetch_noaa_precipitation(latitude, longitude)

    merged = pd.merge(usgs_df, rain_df, on="date", how="outer")
    merged = merged.sort_values("date")

    merged["state"] = state_code
    merged["site_id"] = site_id
    merged["station_name"] = station_name
    merged["latitude"] = latitude
    merged["longitude"] = longitude

    for col in ["rainfall_mm", "streamflow_cfs", "water_level_ft"]:
        if col not in merged.columns:
            merged[col] = None

    return merged[[
        "state",
        "site_id",
        "station_name",
        "latitude",
        "longitude",
        "date",
        "rainfall_mm",
        "streamflow_cfs",
        "water_level_ft"
    ]]


def save_or_update_state_csv(state_code, new_df):
    os.makedirs(DATA_FOLDER, exist_ok=True)

    file_path = os.path.join(DATA_FOLDER, f"{state_code}_watershed_data.csv")

    if os.path.exists(file_path):
        old_df = pd.read_csv(file_path)
        combined = pd.concat([old_df, new_df], ignore_index=True)

        combined = combined.drop_duplicates(
            subset=["state", "site_id", "date"],
            keep="last"
        )
    else:
        combined = new_df

    combined = combined.sort_values(["state", "site_id", "date"])
    combined.to_csv(file_path, index=False)

    print(f"Saved/updated: {file_path}")


def collect_state_data(state_code, days_back=7, max_sites=5):
    print(f"\nCollecting data for {state_code}...")

    sites_df = fetch_usgs_sites_by_state(state_code, max_sites=max_sites)

    if sites_df.empty:
        print(f"No usable USGS sites found for {state_code}.")
        return

    state_frames = []

    for _, site_row in sites_df.iterrows():
        try:
            site_df = build_site_dataset(state_code, site_row, days_back)
            state_frames.append(site_df)

            time.sleep(1)

        except Exception as error:
            print(f"  Skipped site {site_row['site_no']} because of error: {error}")

    if not state_frames:
        print(f"No data collected for {state_code}.")
        return

    state_df = pd.concat(state_frames, ignore_index=True)
    save_or_update_state_csv(state_code, state_df)


def main():
    print("AI Hydrology Data Collector")
    print("---------------------------")

    states_input = input(
        "Enter state codes separated by commas, like NC,MD,VA: "
    ).strip()

    states = [
        state.strip().upper()
        for state in states_input.split(",")
        if state.strip()
    ]

    days_back = int(input("How many past days of USGS data? Example: 7: ").strip())
    max_sites = int(input("How many USGS sites per state? Example: 5: ").strip())

    for state_code in states:
        collect_state_data(
            state_code=state_code,
            days_back=days_back,
            max_sites=max_sites
        )

    print("\nAll selected state CSV files are finished!")


if __name__ == "__main__":
    main()