from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from sklearn.metrics import mean_absolute_error, mean_squared_error


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Corn Production Dashboard",
    page_icon="🌽",
    layout="wide"
)

st.title("🌽 Corn Production Dashboard")
st.caption(
    "Time-Series Forecasting and Anomaly Detection "
    "for Agusan del Sur"
)


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

DATA_FILE = Path(__file__).parent / "clean_corn_agusan_del_sur_2010_2025.csv"


@st.cache_data
def load_data(file_path):
    df = pd.read_csv(file_path)

    required_columns = [
        "Province",
        "Croptype",
        "Year",
        "Quarter",
        "Production_MT"
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {', '.join(missing)}"
        )

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Production_MT"] = pd.to_numeric(
        df["Production_MT"], errors="coerce"
    )

    # Accept quarter values such as 1, Q1, Quarter 1
    quarter_values = (
        df["Quarter"]
        .astype(str)
        .str.extract(r"([1-4])")[0]
    )

    df["Quarter"] = pd.to_numeric(quarter_values, errors="coerce")

    df = df.dropna(
        subset=["Year", "Quarter", "Production_MT", "Croptype"]
    ).copy()

    df["Year"] = df["Year"].astype(int)
    df["Quarter"] = df["Quarter"].astype(int)

    df["Croptype"] = df["Croptype"].astype(str).str.strip()
    df["Province"] = df["Province"].astype(str).str.strip()

    # Create a quarterly date without using PeriodIndex(year=...)
    quarter_month = (df["Quarter"] - 1) * 3 + 1

    df["Date"] = pd.to_datetime(
        {
            "year": df["Year"],
            "month": quarter_month,
            "day": 1
        }
    )

    df = df.sort_values(
        ["Croptype", "Date"]
    ).reset_index(drop=True)

    return df


try:
    df = load_data(DATA_FILE)
except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Dashboard Menu")

page = st.sidebar.selectbox(
    "Select a Module",
    [
        "Dashboard Overview",
        "Data Exploration",
        "Forecasting Analysis",
        "Anomaly Detection",
        "Insights & Reports"
    ]
)

categories = sorted(df["Croptype"].unique().tolist())

selected_category = st.sidebar.selectbox(
    "Corn Category",
    categories
)

min_year = int(df["Year"].min())
max_year = int(df["Year"].max())

selected_years = st.sidebar.slider(
    "Select Year Range",
    min_value=min_year,
    max_value=max_year,
    value=(min_year, max_year)
)

selected_quarters = st.sidebar.multiselect(
    "Select Quarter",
    [1, 2, 3, 4],
    default=[1, 2, 3, 4],
    format_func=lambda q: f"Quarter {q}"
)

st.sidebar.markdown("---")
st.sidebar.caption("Dataset: PSA OpenSTAT")
st.sidebar.caption("Coverage: 2010–2025")
st.sidebar.caption("Location: Agusan del Sur")


# --------------------------------------------------
# FILTER DATA
# --------------------------------------------------

filtered = df[
    (df["Croptype"] == selected_category)
    & (df["Year"].between(selected_years[0], selected_years[1]))
    & (df["Quarter"].isin(selected_quarters))
].copy()

all_categories_filtered = df[
    (df["Year"].between(selected_years[0], selected_years[1]))
    & (df["Quarter"].isin(selected_quarters))
].copy()


# --------------------------------------------------
# DASHBOARD OVERVIEW
# --------------------------------------------------

if page == "Dashboard Overview":

    st.header("Dashboard Overview")

    if filtered.empty:
        st.warning("No records available for the selected filters.")
        st.stop()

    total_production = filtered["Production_MT"].sum()
    average_production = filtered["Production_MT"].mean()
    record_count = len(filtered)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Production",
        f"{total_production:,.2f} MT"
    )

    col2.metric(
        "Average Quarterly Production",
        f"{average_production:,.2f} MT"
    )

    col3.metric(
        "Number of Records",
        f"{record_count}"
    )

    st.markdown("---")

    st.subheader("Historical Corn Production")

    chart = px.line(
        filtered.sort_values("Date"),
        x="Date",
        y="Production_MT",
        markers=True,
        title=f"{selected_category} Production Over Time",
        labels={
            "Date": "Year",
            "Production_MT": "Production (Metric Tons)"
        }
    )

    st.plotly_chart(chart, use_container_width=True)

    st.subheader("Production Comparison by Corn Category")

    if not all_categories_filtered.empty:

        category_data = (
            all_categories_filtered
            .groupby("Croptype", as_index=False)["Production_MT"]
            .sum()
        )

        bar_chart = px.bar(
            category_data,
            x="Croptype",
            y="Production_MT",
            color="Croptype",
            title="Total Production by Corn Category",
            labels={
                "Croptype": "Corn Category",
                "Production_MT": "Production (Metric Tons)"
            }
        )

        st.plotly_chart(bar_chart, use_container_width=True)


# --------------------------------------------------
# DATA EXPLORATION
# --------------------------------------------------

elif page == "Data Exploration":

    st.header("Data Exploration")

    st.write(
        "Explore historical corn production records using "
        "the selected category, year range, and quarter."
    )

    if filtered.empty:
        st.warning("No records available for the selected filters.")
        st.stop()

    st.subheader("Annual Production")

    annual_data = (
        filtered.groupby("Year", as_index=False)["Production_MT"]
        .sum()
    )

    annual_chart = px.bar(
        annual_data,
        x="Year",
        y="Production_MT",
        title=f"Annual {selected_category} Production",
        labels={
            "Year": "Year",
            "Production_MT": "Production (Metric Tons)"
        }
    )

    st.plotly_chart(annual_chart, use_container_width=True)

    st.subheader("Quarterly Production")

    quarterly_data = (
        filtered.groupby("Quarter", as_index=False)["Production_MT"]
        .mean()
    )

    quarterly_data["Quarter"] = (
        "Q" + quarterly_data["Quarter"].astype(str)
    )

    quarter_chart = px.bar(
        quarterly_data,
        x="Quarter",
        y="Production_MT",
        title="Average Production by Quarter",
        labels={
            "Quarter": "Quarter",
            "Production_MT": "Average Production (Metric Tons)"
        }
    )

    st.plotly_chart(quarter_chart, use_container_width=True)

    st.subheader("Filtered Dataset")

    display_data = filtered[
        ["Province", "Croptype", "Year", "Quarter", "Production_MT"]
    ].copy()

    display_data = display_data.rename(
        columns={"Production_MT": "Production (MT)"}
    )

    st.dataframe(
        display_data,
        use_container_width=True,
        hide_index=True
    )

    csv_data = display_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Filtered Data as CSV",
        data=csv_data,
        file_name="filtered_corn_production.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# FORECASTING FUNCTIONS
# --------------------------------------------------

def get_forecast_analysis(series):

    values = series.astype(float).reset_index(drop=True)

    if len(values) < 16:
        raise ValueError(
            "At least 16 quarterly observations are required "
            "for this forecasting analysis."
        )

    # Use the last 8 quarters for testing
    train = values.iloc[:-8]
    test = values.iloc[-8:]

    # Seasonal Naive baseline:
    # Repeat the last four training observations twice.
    naive_predictions = np.tile(
        train.iloc[-4:].to_numpy(),
        int(np.ceil(len(test) / 4))
    )[:len(test)]

    naive_mae = mean_absolute_error(
        test, naive_predictions
    )

    naive_rmse = np.sqrt(
        mean_squared_error(test, naive_predictions)
    )

    # MASE denominator based on in-sample seasonal errors
    seasonal_errors = (
        train.iloc[4:].to_numpy()
        - train.iloc[:-4].to_numpy()
    )

    mase_denominator = np.mean(
        np.abs(seasonal_errors)
    )

    if mase_denominator == 0:
        naive_mase = np.nan
    else:
        naive_mase = naive_mae / mase_denominator

    results = {
        "Seasonal Naive": {
            "MAE": naive_mae,
            "RMSE": naive_rmse,
            "MASE": naive_mase
        }
    }

    # Try Holt-Winters forecasting
    try:
        hw_test_model = ExponentialSmoothing(
            train.to_numpy(),
            trend="add",
            seasonal="add",
            seasonal_periods=4,
            initialization_method="estimated"
        ).fit(optimized=True)

        hw_predictions = hw_test_model.forecast(len(test))

        hw_mae = mean_absolute_error(
            test, hw_predictions
        )

        hw_rmse = np.sqrt(
            mean_squared_error(test, hw_predictions)
        )

        if mase_denominator == 0:
            hw_mase = np.nan
        else:
            hw_mase = hw_mae / mase_denominator

        results["Holt-Winters"] = {
            "MAE": hw_mae,
            "RMSE": hw_rmse,
            "MASE": hw_mase
        }

    except Exception:
        pass

    # Select the model with the lowest test MAE
    best_model_name = min(
        results,
        key=lambda model: results[model]["MAE"]
    )

    # Refit the selected model using the complete series
    if best_model_name == "Seasonal Naive":

        future_predictions = np.tile(
            values.iloc[-4:].to_numpy(),
            1
        )[:4]

    else:

        final_model = ExponentialSmoothing(
            values.to_numpy(),
            trend="add",
            seasonal="add",
            seasonal_periods=4,
            initialization_method="estimated"
        ).fit(optimized=True)

        future_predictions = final_model.forecast(4)

    return results, best_model_name, future_predictions


# --------------------------------------------------
# FORECASTING ANALYSIS
# --------------------------------------------------

elif page == "Forecasting Analysis":

    st.header("Corn Production Forecasting")

    st.write(
        "This module compares Seasonal Naive and Holt-Winters "
        "forecasting models using historical quarterly production data."
    )

    forecast_data = (
        df[df["Croptype"] == selected_category]
        .sort_values("Date")
        .copy()
    )

    series = forecast_data["Production_MT"]

    try:

        results, best_model, future_values = get_forecast_analysis(series)

        st.subheader("Model Evaluation")

        evaluation_table = pd.DataFrame(results).T.reset_index()
        evaluation_table = evaluation_table.rename(
            columns={"index": "Forecasting Model"}
        )

        st.dataframe(
            evaluation_table.round(3),
            use_container_width=True,
            hide_index=True
        )

        st.success(
            f"Selected model based on the lowest test MAE: {best_model}"
        )

        st.caption(
            "The last 8 quarters are used for testing. "
            "The selected model is then fitted using all available "
            "observations to forecast the next 4 quarters."
        )

        # Generate the next four quarter labels
        last_year = int(forecast_data["Year"].iloc[-1])
        last_quarter = int(forecast_data["Quarter"].iloc[-1])

        future_labels = []

        for step in range(1, 5):

            quarter_number = (
                (last_quarter - 1 + step) % 4
            ) + 1

            year_number = (
                last_year + (last_quarter - 1 + step) // 4
            )

            future_labels.append(
                f"{year_number} Q{quarter_number}"
            )

        forecast_table = pd.DataFrame({
            "Quarter": future_labels,
            "Forecasted Production (MT)": future_values
        })

        st.subheader("Next Four Quarters Forecast")

        st.dataframe(
            forecast_table.round(2),
            use_container_width=True,
            hide_index=True
        )

        history = forecast_data[
            ["Year", "Quarter", "Production_MT"]
        ].copy()

        history["Period"] = (
            history["Year"].astype(str)
            + " Q"
            + history["Quarter"].astype(str)
        )

        historical_plot = history[
            ["Period", "Production_MT"]
        ].rename(
            columns={"Production_MT": "Historical Production"}
        )

        forecast_plot = forecast_table.rename(
            columns={
                "Forecasted Production (MT)": "Forecasted Production"
            }
        )

        combined = pd.concat(
            [
                historical_plot,
                forecast_plot.rename(
                    columns={"Quarter": "Period"}
                )
            ],
            ignore_index=True
        )

        forecast_chart = px.line(
            combined,
            x="Period",
            y=["Historical Production", "Forecasted Production"],
            markers=True,
            title=f"{selected_category} Historical Production and Forecast"
        )

        st.plotly_chart(
            forecast_chart,
            use_container_width=True
        )

        st.info(
            "Forecast values are estimates based on historical production "
            "patterns. They should be reviewed by agricultural planners "
            "before being used for actual planning."
        )

        forecast_csv = forecast_table.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Forecast Results",
            data=forecast_csv,
            file_name="corn_production_forecast.csv",
            mime="text/csv"
        )

    except Exception as e:

        st.error(f"Forecasting analysis could not be completed: {e}")


# --------------------------------------------------
# ANOMALY DETECTION
# --------------------------------------------------

elif page == "Anomaly Detection":

    st.header("Corn Production Anomaly Detection")

    st.write(
        "This module identifies unusual changes in quarterly "
        "corn production using seasonal decomposition."
    )

    anomaly_data = (
        df[df["Croptype"] == selected_category]
        .sort_values("Date")
        .copy()
    )

    values = anomaly_data["Production_MT"].astype(float)

    if len(values) < 8:

        st.warning(
            "At least 8 observations are required for anomaly detection."
        )

    else:

        try:

            decomposition = STL(
                values.to_numpy(),
                period=4,
                robust=True
            ).fit()

            residuals = decomposition.resid

            residual_median = np.median(residuals)

            mad = np.median(
                np.abs(residuals - residual_median)
            )

            if mad > 0:

                modified_z_scores = (
                    0.6745
                    * (residuals - residual_median)
                    / mad
                )

            else:

                modified_z_scores = np.zeros(len(residuals))

            anomaly_data["Residual"] = residuals
            anomaly_data["Modified_Z_Score"] = modified_z_scores

            anomaly_data["Anomaly"] = (
                np.abs(anomaly_data["Modified_Z_Score"]) > 3.5
            )

            anomaly_count = int(
                anomaly_data["Anomaly"].sum()
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Total Observations",
                len(anomaly_data)
            )

            col2.metric(
                "Detected Anomalies",
                anomaly_count
            )

            anomaly_chart = px.line(
                anomaly_data,
                x="Date",
                y="Production_MT",
                markers=True,
                title=f"{selected_category} Production with Detected Anomalies"
            )

            detected = anomaly_data[
                anomaly_data["Anomaly"]
            ]

            if not detected.empty:

                anomaly_chart.add_scatter(
                    x=detected["Date"],
                    y=detected["Production_MT"],
                    mode="markers",
                    name="Detected Anomaly",
                    marker=dict(
                        size=12,
                        symbol="x"
                    )
                )

            st.plotly_chart(
                anomaly_chart,
                use_container_width=True
            )

            st.subheader("Anomaly Records")

            if anomaly_count > 0:

                anomaly_records = anomaly_data[
                    anomaly_data["Anomaly"]
                ][
                    [
                        "Province",
                        "Croptype",
                        "Year",
                        "Quarter",
                        "Production_MT",
                        "Modified_Z_Score"
                    ]
                ].copy()

                st.dataframe(
                    anomaly_records.round(3),
                    use_container_width=True,
                    hide_index=True
                )

                anomaly_csv = anomaly_records.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Anomaly Records",
                    data=anomaly_csv,
                    file_name="corn_production_anomalies.csv",
                    mime="text/csv"
                )

            else:

                st.success(
                    "No observations exceeded the selected anomaly threshold."
                )

            st.warning(
                "Detected anomalies are unusual statistical patterns, "
                "not proof of actual causes. They should be reviewed "
                "with agricultural records and local information."
            )

        except Exception as e:

            st.error(f"Anomaly detection could not be completed: {e}")


# --------------------------------------------------
# INSIGHTS AND REPORTS
# --------------------------------------------------

elif page == "Insights & Reports":

    st.header("Insights and Reports")

    if filtered.empty:

        st.warning("No records available for the selected filters.")
        st.stop()

    total_production = filtered["Production_MT"].sum()
    average_production = filtered["Production_MT"].mean()

    highest_record = filtered.loc[
        filtered["Production_MT"].idxmax()
    ]

    lowest_record = filtered.loc[
        filtered["Production_MT"].idxmin()
    ]

    st.subheader("Production Summary")

    st.write(
        f"The selected corn category is **{selected_category}** "
        f"for the years **{selected_years[0]}–{selected_years[1]}**."
    )

    st.write(
        f"The total recorded production is **{total_production:,.2f} "
        f"metric tons**, with an average of **{average_production:,.2f} "
        f"metric tons per selected quarter**."
    )

    st.subheader("Highest Recorded Production")

    st.write(
        f"Year: **{int(highest_record['Year'])}**"
    )

    st.write(
        f"Quarter: **Q{int(highest_record['Quarter'])}**"
    )

    st.write(
        f"Production: **{highest_record['Production_MT']:,.2f} MT**"
    )

    st.subheader("Lowest Recorded Production")

    st.write(
        f"Year: **{int(lowest_record['Year'])}**"
    )

    st.write(
        f"Quarter: **Q{int(lowest_record['Quarter'])}**"
    )

    st.write(
        f"Production: **{lowest_record['Production_MT']:,.2f} MT**"
    )

    st.markdown("---")

    st.subheader("Possible Decision-Support Uses")

    st.markdown(
        """
        - Review historical production trends when preparing agricultural plans.
        - Use forecast estimates as additional information for production planning.
        - Review detected anomalies to identify periods that may need further investigation.
        - Compare corn categories to support monitoring and resource planning.
        - Validate dashboard insights with local agricultural records and expert knowledge.
        """
    )

    report_csv = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Selected Records for Reporting",
        data=report_csv,
        file_name="corn_production_report.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "Corn Production Time-Series Forecasting and Anomaly Detection "
    "in Agusan del Sur | Data Source: Philippine Statistics Authority "
    "(PSA) OpenSTAT"
)
