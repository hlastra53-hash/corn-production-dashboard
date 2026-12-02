import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Corn Production Dashboard",
    page_icon="🌽",
    layout="wide"
)

st.markdown("""
<style>
    .main {
        background-color: #f7faf7;
    }
    h1, h2, h3 {
        color: #245c35;
    }
    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #dce8dc;
        padding: 15px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD AND PREPARE DATA
# =========================================================


@st.cache_data
def load_data():

    file_path = "clean_corn_agusan_del_sur_2010_2025.csv"

    # Automatically detect comma or tab delimiter
    df = pd.read_csv(
        file_path,
        sep=None,
        engine="python",
        encoding="utf-8-sig"
    )

    # Clean column names
    df.columns = df.columns.str.strip()

    required_columns = [
        "Province",
        "Croptype",
        "Year",
        "Quarter",
        "Production_MT"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}. "
            f"Detected columns: {df.columns.tolist()}"
        )

    # Clean text columns
    df["Province"] = df["Province"].astype(str).str.strip()
    df["Croptype"] = df["Croptype"].astype(str).str.strip()

    # Convert Year into numbers
    df["Year"] = pd.to_numeric(
        df["Year"], errors="coerce"
    )

    # IMPORTANT: Convert Q1, Q2, Q3, Q4 into 1, 2, 3, 4
    df["Quarter"] = (
        df["Quarter"]
        .astype(str)
        .str.strip()
        .str.extract(r"([1-4])")[0]
    )

    df["Quarter"] = pd.to_numeric(
        df["Quarter"], errors="coerce"
    )

    # Convert production into numbers
    df["Production_MT"] = pd.to_numeric(
        df["Production_MT"], errors="coerce"
    )

    # Remove invalid records
    df = df.dropna(
        subset=[
            "Year",
            "Quarter",
            "Production_MT"
        ]
    ).copy()

    if df.empty:
        raise ValueError(
            "No valid records found. Please check the CSV format."
        )

    df["Year"] = df["Year"].astype(int)
    df["Quarter"] = df["Quarter"].astype(int)

    # Standardize corn category
    df["Croptype"] = df["Croptype"].replace({
        "Corn": "Total Corn"
    })

    # Create quarterly date
    quarter_month = {
        1: 1,
        2: 4,
        3: 7,
        4: 10
    }

    df["Date"] = pd.to_datetime({
        "year": df["Year"],
        "month": df["Quarter"].map(quarter_month),
        "day": 1
    })

    df["Period"] = (
        df["Year"].astype(str)
        + " Q"
        + df["Quarter"].astype(str)
    )

    df = df.sort_values(
        ["Croptype", "Date"]
    ).reset_index(drop=True)

    return df

    file_path = "clean_corn_agusan_del_sur_2010_2025.csv"

    df = pd.read_csv(file_path)

    required_columns = [
        "Province",
        "Croptype",
        "Year",
        "Quarter",
        "Production_MT"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["Year"] = pd.to_numeric(
        df["Year"], errors="coerce"
    )

    df["Quarter"] = pd.to_numeric(
        df["Quarter"], errors="coerce"
    )

    df["Production_MT"] = pd.to_numeric(
        df["Production_MT"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "Year",
            "Quarter",
            "Production_MT"
        ]
    )

    df["Year"] = df["Year"].astype(int)
    df["Quarter"] = df["Quarter"].astype(int)

    df["Croptype"] = df["Croptype"].replace({
        "Corn": "Total Corn"
    })

    quarter_month = {
        1: 1,
        2: 4,
        3: 7,
        4: 10
    }

    df["Date"] = pd.to_datetime({
        "year": df["Year"],
        "month": df["Quarter"].map(quarter_month),
        "day": 1
    })

    df["Period"] = (
        df["Year"].astype(str)
        + " Q"
        + df["Quarter"].astype(str)
    )

    df = df.sort_values(
        ["Croptype", "Date"]
    ).reset_index(drop=True)

    return df


try:
    df = load_data()

except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.stop()


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("🌽 Corn Production")
st.sidebar.caption("Agusan del Sur | 2010–2025")

navigation = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Data Exploration",
        "Forecasting Analysis",
        "Anomaly Detection",
        "Insights & Decision Support",
        "Reports"
    ]
)
st.sidebar.markdown("---")
st.sidebar.subheader("Data Filters")

crop_options = sorted(
    df["Croptype"].dropna().unique().tolist()
)

selected_crop = st.sidebar.selectbox(
    "Corn Category",
    crop_options
)

df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
df = df.dropna(subset=["Year", "Quarter", "Production_MT"])

if df.empty:
    st.error("The dataset has no valid production records.")
    st.stop()

df["Year"] = df["Year"].astype(int)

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
    format_func=lambda x: f"Quarter {x}"
)

if not selected_quarters:
    selected_quarters = [1, 2, 3, 4]


# Filtered dataset for dashboard exploration
filtered = df[
    (df["Croptype"] == selected_crop)
    & (df["Year"] >= selected_years[0])
    & (df["Year"] <= selected_years[1])
    & (df["Quarter"].isin(selected_quarters))
].copy()


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def format_number(value):
    return f"{value:,.2f}"


def get_forecast_analysis(series):

    series = series.dropna().astype(float)

    if len(series) < 12:
        raise ValueError(
            "At least 12 quarterly observations are needed "
            "for forecasting analysis."
        )

    train = series.iloc[:-8]
    test = series.iloc[-8:]

    # Seasonal Naive baseline
    seasonal_predictions = np.tile(
        train.iloc[-4:].to_numpy(),
        2
    )[:len(test)]

    seasonal_mae = mean_absolute_error(
        test,
        seasonal_predictions
    )

    seasonal_rmse = np.sqrt(
        mean_squared_error(
            test,
            seasonal_predictions
        )
    )

    seasonal_scale = np.mean(
        np.abs(
            train.iloc[4:].to_numpy()
            - train.iloc[:-4].to_numpy()
        )
    )

    if seasonal_scale == 0:
        seasonal_mase = np.nan
    else:
        seasonal_mase = seasonal_mae / seasonal_scale

    results = {
        "Seasonal Naive": {
            "MAE": seasonal_mae,
            "RMSE": seasonal_rmse,
            "MASE": seasonal_mase
        }
    }

    best_model_name = "Seasonal Naive"
    best_mae = seasonal_mae

    # Holt-Winters model
    try:

        model = ExponentialSmoothing(
            train,
            trend="add",
            seasonal="add",
            seasonal_periods=4,
            initialization_method="estimated"
        )

        fitted_model = model.fit(
            optimized=True
        )

        hw_predictions = fitted_model.forecast(
            len(test)
        )

        hw_mae = mean_absolute_error(
            test,
            hw_predictions
        )

        hw_rmse = np.sqrt(
            mean_squared_error(
                test,
                hw_predictions
            )
        )

        if seasonal_scale == 0:
            hw_mase = np.nan
        else:
            hw_mase = hw_mae / seasonal_scale

        results["Holt-Winters"] = {
            "MAE": hw_mae,
            "RMSE": hw_rmse,
            "MASE": hw_mase
        }

        if hw_mae < best_mae:
            best_model_name = "Holt-Winters"
            best_mae = hw_mae

    except Exception:
        pass

    # Refit selected model using all available observations
    if best_model_name == "Holt-Winters":

        final_model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal="add",
            seasonal_periods=4,
            initialization_method="estimated"
        ).fit(optimized=True)

        future_predictions = final_model.forecast(4)

    else:

        future_predictions = pd.Series(
            series.iloc[-4:].to_numpy()
        )

    return (
        results,
        best_model_name,
        future_predictions
    )


def get_anomaly_analysis(series):

    series = series.dropna().astype(float)

    if len(series) < 12:
        raise ValueError(
            "At least 12 observations are needed "
            "for anomaly detection."
        )

    decomposition = STL(
        series,
        period=4,
        robust=True
    ).fit()

    residuals = decomposition.resid

    median_residual = np.median(residuals)

    mad = np.median(
        np.abs(residuals - median_residual)
    )

    if mad == 0:
        anomaly_score = pd.Series(
            np.zeros(len(residuals)),
            index=residuals.index
        )
    else:
        anomaly_score = (
            0.6745
            * (residuals - median_residual)
            / mad
        )

    anomalies = anomaly_score.abs() > 3.5

    result = pd.DataFrame({
        "Date": series.index,
        "Production_MT": series.values,
        "Residual": residuals.values,
        "Anomaly Score": anomaly_score.values,
        "Is Anomaly": anomalies.values
    })

    return result


def create_period_labels(dates):

    return [
        f"{date.year} Q{date.quarter}"
        for date in dates
    ]


# =========================================================
# DASHBOARD HEADER
# =========================================================

st.title("🌽 Corn Production Dashboard")

st.write(
    "Time-Series Forecasting and Anomaly Detection "
    "for Agricultural Planning in Agusan del Sur"
)

st.caption(
    "Dataset Source: Philippine Statistics Authority (PSA) OpenSTAT"
)

st.markdown("---")


# =========================================================
# PAGE 1: DASHBOARD OVERVIEW
# =========================================================

if page == "Dashboard Overview":

    st.header("Dashboard Overview")

    if filtered.empty:
        st.warning("No records found for the selected filters.")

    else:

        total_production = filtered["Production_MT"].sum()

        average_production = filtered["Production_MT"].mean()

        record_count = len(filtered)

        coverage = (
            f"{filtered['Year'].min()}–"
            f"{filtered['Year'].max()}"
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Production",
            f"{total_production:,.2f} MT"
        )

        col2.metric(
            "Average Production",
            f"{average_production:,.2f} MT"
        )

        col3.metric(
            "Records",
            record_count
        )

        col4.metric(
            "Year Coverage",
            coverage
        )

        st.markdown("---")

        st.subheader("Historical Corn Production Trend")

        historical = filtered.sort_values("Date")

        fig = px.line(
            historical,
            x="Date",
            y="Production_MT",
            markers=True,
            title=f"{selected_crop} Production Over Time"
        )

        fig.update_layout(
            xaxis_title="Year",
            yaxis_title="Production (Metric Tons)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Production by Corn Category")

        category_data = df[
            (df["Year"] >= selected_years[0])
            & (df["Year"] <= selected_years[1])
            & (df["Quarter"].isin(selected_quarters))
        ]

        category_summary = (
            category_data.groupby("Croptype")["Production_MT"]
            .sum()
            .reset_index()
        )

        fig_category = px.bar(
            category_summary,
            x="Croptype",
            y="Production_MT",
            color="Croptype",
            title="Total Production by Corn Category"
        )

        fig_category.update_layout(
            xaxis_title="Corn Category",
            yaxis_title="Production (Metric Tons)",
            showlegend=False
        )

        st.plotly_chart(
            fig_category,
            use_container_width=True
        )


# =========================================================
# PAGE 2: DATA EXPLORATION
# =========================================================

elif page == "Data Exploration":

    st.header("Data Exploration")

    st.write(
        "Explore historical corn production records, "
        "annual totals, and quarterly patterns."
    )

    if filtered.empty:
        st.warning("No data available for the selected filters.")

    else:

        st.subheader("Annual Production")

        annual_data = (
            filtered.groupby("Year")["Production_MT"]
            .sum()
            .reset_index()
        )

        fig_annual = px.bar(
            annual_data,
            x="Year",
            y="Production_MT",
            title=f"Annual {selected_crop} Production"
        )

        fig_annual.update_layout(
            xaxis_title="Year",
            yaxis_title="Production (Metric Tons)"
        )

        st.plotly_chart(
            fig_annual,
            use_container_width=True
        )

        st.subheader("Quarterly Production Pattern")

        quarterly_data = (
            filtered.groupby("Quarter")["Production_MT"]
            .mean()
            .reset_index()
        )

        quarterly_data["Quarter"] = (
            "Q" + quarterly_data["Quarter"].astype(str)
        )

        fig_quarter = px.bar(
            quarterly_data,
            x="Quarter",
            y="Production_MT",
            title="Average Production by Quarter"
        )

        fig_quarter.update_layout(
            xaxis_title="Quarter",
            yaxis_title="Average Production (Metric Tons)"
        )

        st.plotly_chart(
            fig_quarter,
            use_container_width=True
        )

        st.subheader("Filtered Dataset")

        display_data = filtered[
            [
                "Province",
                "Croptype",
                "Year",
                "Quarter",
                "Production_MT"
            ]
        ]

        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True
        )

        csv_data = display_data.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Filtered Dataset",
            data=csv_data,
            file_name="filtered_corn_production.csv",
            mime="text/csv"
        )


# =========================================================
# PAGE 3: FORECASTING ANALYSIS
# =========================================================

elif page == "Forecasting Analysis":

    st.header("Forecasting Analysis")

    st.write(
        "This module compares forecasting models "
        "and estimates the next four quarters of production."
    )

    st.info(
        "Forecasts are estimates based on historical production "
        "data. They are not actual production figures."
    )

    forecast_data = (
        df[df["Croptype"] == selected_crop]
        .sort_values("Date")
        .copy()
    )

    forecast_series = forecast_data.set_index(
        "Date"
    )["Production_MT"].asfreq("QS")

    if forecast_series.isna().any():
        forecast_series = forecast_series.interpolate(
            limit_direction="both"
        )

    try:

        results, best_model, predictions = (
            get_forecast_analysis(forecast_series)
        )

        st.subheader("Model Performance Comparison")

        performance = pd.DataFrame(results).T

        st.dataframe(
            performance.round(3),
            use_container_width=True
        )

        st.success(
            f"Model with the lowest validation MAE: {best_model}"
        )

        st.subheader("Next Four Quarters Forecast")

        last_date = forecast_series.index[-1]

        future_dates = pd.date_range(
            start=last_date + pd.offsets.QuarterBegin(),
            periods=4,
            freq="QS"
        )

        forecast_table = pd.DataFrame({
            "Period": create_period_labels(future_dates),
            "Forecasted Production (MT)": np.maximum(
                np.asarray(predictions),
                0
            )
        })

        st.dataframe(
            forecast_table.round(2),
            use_container_width=True,
            hide_index=True
        )

        historical_plot = pd.DataFrame({
            "Date": forecast_series.index,
            "Historical Production": forecast_series.values
        })

        forecast_plot = pd.DataFrame({
            "Date": future_dates,
            "Forecasted Production": np.maximum(
                np.asarray(predictions),
                0
            )
        })

        fig_forecast = go.Figure()

        fig_forecast.add_trace(
            go.Scatter(
                x=historical_plot["Date"],
                y=historical_plot["Historical Production"],
                mode="lines+markers",
                name="Historical Production"
            )
        )

        fig_forecast.add_trace(
            go.Scatter(
                x=forecast_plot["Date"],
                y=forecast_plot["Forecasted Production"],
                mode="lines+markers",
                name="Forecasted Production",
                line=dict(dash="dash")
            )
        )

        fig_forecast.update_layout(
            title="Historical Production and Forecast",
            xaxis_title="Quarter",
            yaxis_title="Production (Metric Tons)"
        )

        st.plotly_chart(
            fig_forecast,
            use_container_width=True
        )

        st.caption(
            "MAE = Mean Absolute Error; "
            "RMSE = Root Mean Squared Error; "
            "MASE = Mean Absolute Scaled Error."
        )

    except Exception as e:

        st.error(
            f"Forecasting analysis could not be completed: {e}"
        )


# =========================================================
# PAGE 4: ANOMALY DETECTION
# =========================================================

elif page == "Anomaly Detection":

    st.header("Anomaly Detection")

    st.write(
        "This module identifies unusually high or low "
        "corn production values using seasonal decomposition "
        "and residual analysis."
    )

    st.info(
        "An anomaly is a value that differs from the expected "
        "historical pattern. It does not automatically indicate "
        "the reason for the change."
    )

    anomaly_data = (
        df[df["Croptype"] == selected_crop]
        .sort_values("Date")
        .copy()
    )

    anomaly_series = anomaly_data.set_index(
        "Date"
    )["Production_MT"].asfreq("QS")

    if anomaly_series.isna().any():
        anomaly_series = anomaly_series.interpolate(
            limit_direction="both"
        )

    try:

        anomaly_results = get_anomaly_analysis(
            anomaly_series
        )

        flagged = anomaly_results[
            anomaly_results["Is Anomaly"]
        ]

        col1, col2 = st.columns(2)

        col1.metric(
            "Records Analyzed",
            len(anomaly_results)
        )

        col2.metric(
            "Potential Anomalies",
            len(flagged)
        )

        st.subheader("Production Values and Potential Anomalies")

        fig_anomaly = go.Figure()

        fig_anomaly.add_trace(
            go.Scatter(
                x=anomaly_results["Date"],
                y=anomaly_results["Production_MT"],
                mode="lines",
                name="Production"
            )
        )

        fig_anomaly.add_trace(
            go.Scatter(
                x=flagged["Date"],
                y=flagged["Production_MT"],
                mode="markers",
                name="Potential Anomaly",
                marker=dict(
                    size=11,
                    symbol="x"
                )
            )
        )

        fig_anomaly.update_layout(
            title="Corn Production Anomaly Detection",
            xaxis_title="Year",
            yaxis_title="Production (Metric Tons)"
        )

        st.plotly_chart(
            fig_anomaly,
            use_container_width=True
        )

        st.subheader("Anomaly Detection Results")

        if flagged.empty:

            st.success(
                "No potential anomalies were detected "
                "using the selected threshold."
            )

        else:

            st.warning(
                "The following observations were flagged "
                "for further review."
            )

            st.dataframe(
                flagged.round(3),
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "Detection method: STL seasonal decomposition "
            "with robust residual analysis and a modified "
            "z-score threshold greater than 3.5."
        )

    except Exception as e:

        st.error(
            f"Anomaly detection could not be completed: {e}"
        )


# =========================================================
# PAGE 5: INSIGHTS AND REPORTS
# =========================================================

elif page == "Insights & Reports":

    st.header("Insights and Reports")

    st.write(
        "This section provides descriptive information "
        "to support agricultural planning and decision-making."
    )

    if filtered.empty:

        st.warning("No records available for the selected filters.")

    else:

        st.subheader("Production Summary")

        total = filtered["Production_MT"].sum()
        average = filtered["Production_MT"].mean()
        highest = filtered["Production_MT"].max()
        lowest = filtered["Production_MT"].min()

        highest_record = filtered.loc[
            filtered["Production_MT"].idxmax()
        ]

        lowest_record = filtered.loc[
            filtered["Production_MT"].idxmin()
        ]

        st.write(
            f"**Selected corn category:** {selected_crop}"
        )

        st.write(
            f"**Total recorded production:** {total:,.2f} metric tons"
        )

        st.write(
            f"**Average quarterly production:** {average:,.2f} metric tons"
        )

        st.write(
            f"**Highest recorded quarter:** "
            f"{highest_record['Year']} Q{highest_record['Quarter']} "
            f"({highest:,.2f} MT)"
        )

        st.write(
            f"**Lowest recorded quarter:** "
            f"{lowest_record['Year']} Q{lowest_record['Quarter']} "
            f"({lowest:,.2f} MT)"
        )

        st.markdown("---")

        st.subheader("Decision Support Considerations")

        st.markdown("""
        - Review historical production trends when preparing
          agricultural plans.
        - Consider quarterly production patterns when planning
          the allocation of agricultural resources.
        - Use forecasting estimates as additional references
          for future production planning.
        - Review flagged anomalies with agricultural personnel
          before making decisions.
        - Consider additional information from agricultural
          offices when interpreting unusual production changes.
        """)

        st.markdown("---")

        st.subheader("Download Report Data")

        report_data = filtered[
            [
                "Province",
                "Croptype",
                "Year",
                "Quarter",
                "Production_MT"
            ]
        ]

        report_csv = report_data.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Production Report",
            data=report_csv,
            file_name="corn_production_report.csv",
            mime="text/csv"
        )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "Corn Production Time-Series Forecasting and Anomaly "
    "Detection in Agusan del Sur"
)

st.caption(
    "Developed for academic and agricultural planning purposes. "
    "Forecasts and anomaly flags should be reviewed before "
    "actual planning decisions."
)
