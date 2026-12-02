
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Corn Production Dashboard",
    page_icon="🌽",
    layout="wide"
)


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>
    .main {
        background-color: #f8fafc;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    .dashboard-title {
        font-size: 30px;
        font-weight: 700;
        color: #174c2d;
    }

    .dashboard-subtitle {
        color: #64748b;
        font-size: 15px;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #e2e8f0;
        padding: 15px;
        border-radius: 10px;
    }

    section[data-testid="stSidebar"] {
        background-color: #f0f7f1;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD AND CLEAN DATA
# =========================================================

DATA_FILE = Path(__file__).parent / "clean_corn_agusan_del_sur_2010_2025.csv"


@st.cache_data
def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"CSV file not found: {DATA_FILE.name}. "
            "Place the CSV file in the same folder as app.py."
        )

    data = pd.read_csv(DATA_FILE)

    # Clean column names
    data.columns = (
        data.columns
        .str.strip()
        .str.replace(" ", "_")
    )

    required_columns = [
        "Year",
        "Quarter",
        "Croptype",
        "Production_MT"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Clean crop type
    data["Croptype"] = data["Croptype"].astype(str).str.strip()

    # Convert year
    data["Year"] = pd.to_numeric(
        data["Year"], errors="coerce"
    )

    # Extract quarter number
    def extract_quarter(value):

        if pd.isna(value):
            return np.nan

        value = str(value).strip().upper()

        if value in ["1", "2", "3", "4"]:
            return int(value)

        if "Q1" in value or "QUARTER 1" in value:
            return 1
        elif "Q2" in value or "QUARTER 2" in value:
            return 2
        elif "Q3" in value or "QUARTER 3" in value:
            return 3
        elif "Q4" in value or "QUARTER 4" in value:
            return 4

        digits = "".join(
            character for character in value
            if character.isdigit()
        )

        if digits in ["1", "2", "3", "4"]:
            return int(digits)

        return np.nan

    data["Quarter"] = data["Quarter"].apply(extract_quarter)

    # Convert production
    data["Production_MT"] = pd.to_numeric(
        data["Production_MT"], errors="coerce"
    )

    # Remove invalid rows
    data = data.dropna(
        subset=[
            "Year",
            "Quarter",
            "Croptype",
            "Production_MT"
        ]
    ).copy()

    data["Year"] = data["Year"].astype(int)
    data["Quarter"] = data["Quarter"].astype(int)

    data = data[
        data["Quarter"].between(1, 4)
    ].copy()

    # Create quarterly date
    data["Date"] = pd.PeriodIndex(
        year=data["Year"],
        quarter=data["Quarter"],
        freq="Q"
    ).to_timestamp()

    data = data.sort_values(
        ["Croptype", "Date"]
    ).reset_index(drop=True)

    return data


# Load dataset
try:
    df = load_data()
except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()


# =========================================================
# 4. HELPER FUNCTIONS
# =========================================================

def format_number(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:,.2f}"


def get_complete_series(crop):

    crop_data = df[
        df["Croptype"] == crop
    ].sort_values("Date").copy()

    if crop_data.empty:
        return pd.Series(dtype=float)

    series = (
        crop_data
        .set_index("Date")["Production_MT"]
        .sort_index()
    )

    # Ensure continuous quarterly frequency
    series = series.asfreq("QS")

    # Fill missing quarterly values for analysis
    if series.isna().any():
        series = series.interpolate(
            method="linear",
            limit_direction="both"
        )

    return series.astype(float)


def create_period_labels(dates):

    return [
        f"{date.year} Q{date.quarter}"
        for date in dates
    ]


def get_forecast_analysis(series):

    series = series.dropna().astype(float)

    if len(series) < 8:
        raise ValueError(
            "At least 8 quarterly observations are required "
            "for forecasting analysis."
        )

    # Use the last four observations for testing
    train = series.iloc[:-4]
    test = series.iloc[-4:]

    # Seasonal Naive model
    seasonal_predictions = train.iloc[-4:].to_numpy()

    seasonal_predictions = pd.Series(
        seasonal_predictions,
        index=test.index
    )

    # Holt-Winters model
    if len(train) >= 12:

        model = ExponentialSmoothing(
            train,
            trend="add",
            seasonal="add",
            seasonal_periods=4,
            initialization_method="estimated"
        )

        fitted_model = model.fit(optimized=True)

        hw_predictions = fitted_model.forecast(4)

    else:

        hw_predictions = pd.Series(
            [train.iloc[-1]] * 4,
            index=test.index
        )

    # Evaluation
    results = {
        "Seasonal Naive": {
            "MAE": mean_absolute_error(
                test, seasonal_predictions
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    test, seasonal_predictions
                )
            ),
            "MASE": (
                mean_absolute_error(test, seasonal_predictions)
                /
                np.mean(
                    np.abs(
                        train.iloc[4:].values
                        - train.iloc[:-4].values
                    )
                )
                if len(train) > 4
                and np.mean(
                    np.abs(
                        train.iloc[4:].values
                        - train.iloc[:-4].values
                    )
                ) != 0
                else np.nan
            )
        },

        "Holt-Winters": {
            "MAE": mean_absolute_error(
                test, hw_predictions
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    test, hw_predictions
                )
            ),
            "MASE": (
                mean_absolute_error(test, hw_predictions)
                /
                np.mean(
                    np.abs(
                        train.iloc[4:].values
                        - train.iloc[:-4].values
                    )
                )
                if len(train) > 4
                and np.mean(
                    np.abs(
                        train.iloc[4:].values
                        - train.iloc[:-4].values
                    )
                ) != 0
                else np.nan
            )
        }
    }

    # Select model with lower MAE
    best_model_name = min(
        results,
        key=lambda model_name: results[model_name]["MAE"]
    )

    # Fit selected model using all observations
    if best_model_name == "Holt-Winters" and len(series) >= 12:

        final_model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal="add",
            seasonal_periods=4,
            initialization_method="estimated"
        )

        final_fit = final_model.fit(optimized=True)
        future_predictions = final_fit.forecast(4)

    else:

        future_predictions = pd.Series(
            [
                series.iloc[-4 + (i % 4)]
                for i in range(4)
            ]
        )

    future_dates = pd.date_range(
        start=series.index[-1] + pd.offsets.QuarterBegin(),
        periods=4,
        freq="QS"
    )

    future_predictions.index = future_dates

    return {
        "evaluation": results,
        "best_model": best_model_name,
        "forecast": future_predictions,
        "test_actual": test,
        "seasonal_predictions": seasonal_predictions,
        "hw_predictions": hw_predictions
    }


def get_anomaly_analysis(series):

    series = series.dropna().astype(float)

    if len(series) < 8:
        raise ValueError(
            "At least 8 quarterly observations are required "
            "for anomaly detection."
        )

    stl_result = STL(
        series,
        period=4,
        robust=True
    ).fit()

    residuals = stl_result.resid

    residual_median = residuals.median()

    mad = np.median(
        np.abs(residuals - residual_median)
    )

    if mad == 0:
        threshold = residuals.std() * 3
    else:
        threshold = 3 * 1.4826 * mad

    anomalies = (
        np.abs(residuals - residual_median) > threshold
    )

    result = pd.DataFrame({
        "Date": series.index,
        "Actual Production": series.values,
        "Trend": stl_result.trend.values,
        "Seasonal": stl_result.seasonal.values,
        "Residual": residuals.values,
        "Anomaly": anomalies.values
    })

    return result


# =========================================================
# 5. SIDEBAR NAVIGATION AND FILTERS
# =========================================================

st.sidebar.title("🌽 Corn Production")
st.sidebar.caption(
    "Time-Series Forecasting and Anomaly Detection"
)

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

st.sidebar.divider()

st.sidebar.subheader("Data Filters")

crop_types = sorted(
    df["Croptype"].dropna().unique().tolist()
)

selected_crop = st.sidebar.selectbox(
    "Select Corn Type",
    crop_types
)

min_year = int(df["Year"].min())
max_year = int(df["Year"].max())

selected_years = st.sidebar.slider(
    "Select Year Range",
    min_value=min_year,
    max_value=max_year,
    value=(min_year, max_year)
)

filtered_df = df[
    (df["Croptype"] == selected_crop)
    & (df["Year"] >= selected_years[0])
    & (df["Year"] <= selected_years[1])
].copy()

st.sidebar.divider()

st.sidebar.caption(
    "Data Source: PSA OpenSTAT"
)


# =========================================================
# 6. PAGE HEADER
# =========================================================

st.markdown(
    '<div class="dashboard-title">🌽 Corn Production '
    'Time-Series Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="dashboard-subtitle">'
    'Agusan del Sur | 2010–2025 | Forecasting and Anomaly Detection'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# =========================================================
# PAGE 1: DASHBOARD OVERVIEW
# =========================================================

if navigation == "Dashboard Overview":

    st.header("Dashboard Overview")

    st.write(
        "This dashboard presents corn production data, "
        "historical trends, forecasting results, and potential "
        "production anomalies in Agusan del Sur."
    )

    if filtered_df.empty:
        st.warning("No data available for the selected filters.")
        st.stop()

    total_production = filtered_df["Production_MT"].sum()
    average_production = filtered_df["Production_MT"].mean()
    highest_production = filtered_df["Production_MT"].max()
    total_records = len(filtered_df)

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
        "Highest Production",
        f"{highest_production:,.2f} MT"
    )

    col4.metric(
        "Total Records",
        f"{total_records}"
    )

    st.subheader("Historical Corn Production")

    fig = px.line(
        filtered_df.sort_values("Date"),
        x="Date",
        y="Production_MT",
        markers=True,
        title=f"{selected_crop} Production Over Time",
        labels={
            "Date": "Year",
            "Production_MT": "Production (MT)"
        }
    )

    fig.update_layout(
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:

        yearly_data = (
            filtered_df.groupby("Year")["Production_MT"]
            .sum()
            .reset_index()
        )

        fig_year = px.bar(
            yearly_data,
            x="Year",
            y="Production_MT",
            title="Annual Production",
            labels={
                "Production_MT": "Production (MT)"
            }
        )

        st.plotly_chart(
            fig_year,
            use_container_width=True
        )

    with col2:

        quarterly_data = (
            filtered_df.groupby("Quarter")["Production_MT"]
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
            title="Average Production by Quarter",
            labels={
                "Production_MT": "Average Production (MT)"
            }
        )

        st.plotly_chart(
            fig_quarter,
            use_container_width=True
        )

    st.subheader("Dataset Preview")

    st.dataframe(
        filtered_df[
            [
                "Year",
                "Quarter",
                "Croptype",
                "Production_MT"
            ]
        ],
        use_container_width=True
    )


# =========================================================
# PAGE 2: DATA EXPLORATION
# =========================================================

elif navigation == "Data Exploration":

    st.header("Data Exploration")

    st.write(
        "Explore the historical corn production dataset "
        "and examine its structure, distribution, and trends."
    )

    if filtered_df.empty:
        st.warning("No data available for the selected filters.")
        st.stop()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Number of Observations",
        len(filtered_df)
    )

    col2.metric(
        "Average Production",
        f"{filtered_df['Production_MT'].mean():,.2f} MT"
    )

    col3.metric(
        "Standard Deviation",
        f"{filtered_df['Production_MT'].std():,.2f} MT"
    )

    st.subheader("Dataset Information")

    st.write("Dataset columns and data types:")

    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Non-Null Values": df.notna().sum().values
    })

    st.dataframe(
        info_df,
        use_container_width=True
    )

    st.subheader("Production Distribution")

    fig = px.histogram(
        filtered_df,
        x="Production_MT",
        nbins=20,
        title="Distribution of Corn Production",
        labels={
            "Production_MT": "Production (MT)"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Production Summary")

    summary = filtered_df["Production_MT"].describe().reset_index()

    summary.columns = [
        "Statistical Measure",
        "Value"
    ]

    st.dataframe(
        summary,
        use_container_width=True
    )

    st.subheader("Historical Records")

    st.dataframe(
        filtered_df.sort_values("Date"),
        use_container_width=True
    )


# =========================================================
# PAGE 3: FORECASTING ANALYSIS
# =========================================================

elif navigation == "Forecasting Analysis":

    st.header("Forecasting Analysis")

    st.write(
        "Compare Seasonal Naive and Holt-Winters forecasting "
        "models and generate predictions for the next four quarters."
    )

    series = get_complete_series(selected_crop)

    if len(series) < 8:
        st.warning(
            "Not enough quarterly observations for forecasting."
        )
        st.stop()

    try:

        analysis = get_forecast_analysis(series)

        st.subheader("Model Evaluation")

        evaluation_df = pd.DataFrame(
            analysis["evaluation"]
        ).T

        evaluation_df.index.name = "Forecasting Model"

        st.dataframe(
            evaluation_df.style.format("{:,.3f}"),
            use_container_width=True
        )

        st.success(
            f"Best model based on the lowest MAE: "
            f"{analysis['best_model']}"
        )

        st.subheader("Forecast for the Next Four Quarters")

        forecast_df = pd.DataFrame({
            "Date": analysis["forecast"].index,
            "Forecasted Production (MT)": (
                analysis["forecast"].values
            )
        })

        forecast_df["Quarter"] = create_period_labels(
            forecast_df["Date"]
        )

        st.dataframe(
            forecast_df[
                [
                    "Quarter",
                    "Forecasted Production (MT)"
                ]
            ].style.format({
                "Forecasted Production (MT)": "{:,.2f}"
            }),
            use_container_width=True
        )

        # Actual historical values
        historical = pd.DataFrame({
            "Date": series.index,
            "Production": series.values,
            "Type": "Historical Production"
        })

        # Forecast values
        forecast_plot = pd.DataFrame({
            "Date": analysis["forecast"].index,
            "Production": analysis["forecast"].values,
            "Type": "Forecast"
        })

        plot_data = pd.concat(
            [historical, forecast_plot],
            ignore_index=True
        )

        fig = px.line(
            plot_data,
            x="Date",
            y="Production",
            color="Type",
            markers=True,
            title="Historical Production and Forecast",
            labels={
                "Production": "Production (MT)",
                "Date": "Year"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Actual vs Predicted Values")

        comparison_df = pd.DataFrame({
            "Quarter": create_period_labels(
                analysis["test_actual"].index
            ),
            "Actual": analysis["test_actual"].values,
            "Seasonal Naive": (
                analysis["seasonal_predictions"].values
            ),
            "Holt-Winters": (
                analysis["hw_predictions"].values
            )
        })

        st.dataframe(
            comparison_df.style.format({
                "Actual": "{:,.2f}",
                "Seasonal Naive": "{:,.2f}",
                "Holt-Winters": "{:,.2f}"
            }),
            use_container_width=True
        )

        st.caption(
            "Forecasts are model-generated estimates, not guaranteed "
            "future production values."
        )

    except Exception as error:
        st.error(
            f"Forecasting analysis could not be completed: {error}"
        )


# =========================================================
# PAGE 4: ANOMALY DETECTION
# =========================================================

elif navigation == "Anomaly Detection":

    st.header("Anomaly Detection")

    st.write(
        "Identify unusual quarterly production observations "
        "using STL decomposition and a robust residual threshold."
    )

    series = get_complete_series(selected_crop)

    if len(series) < 8:
        st.warning(
            "Not enough quarterly observations for anomaly detection."
        )
        st.stop()

    try:

        anomaly_df = get_anomaly_analysis(series)

        anomaly_records = anomaly_df[
            anomaly_df["Anomaly"] == True
        ].copy()

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Observations",
            len(anomaly_df)
        )

        col2.metric(
            "Potential Anomalies",
            len(anomaly_records)
        )

        st.subheader("Production Anomaly Visualization")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=anomaly_df["Date"],
                y=anomaly_df["Actual Production"],
                mode="lines+markers",
                name="Actual Production"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=anomaly_records["Date"],
                y=anomaly_records["Actual Production"],
                mode="markers",
                name="Potential Anomaly",
                marker=dict(
                    color="red",
                    size=11,
                    symbol="x"
                )
            )
        )

        fig.update_layout(
            title="Potential Production Anomalies",
            xaxis_title="Year",
            yaxis_title="Production (MT)",
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("STL Decomposition")

        fig_stl = go.Figure()

        fig_stl.add_trace(
            go.Scatter(
                x=anomaly_df["Date"],
                y=anomaly_df["Actual Production"],
                name="Observed"
            )
        )

        fig_stl.add_trace(
            go.Scatter(
                x=anomaly_df["Date"],
                y=anomaly_df["Trend"],
                name="Trend"
            )
        )

        fig_stl.add_trace(
            go.Scatter(
                x=anomaly_df["Date"],
                y=anomaly_df["Seasonal"],
                name="Seasonal"
            )
        )

        fig_stl.add_trace(
            go.Scatter(
                x=anomaly_df["Date"],
                y=anomaly_df["Residual"],
                name="Residual"
            )
        )

        fig_stl.update_layout(
            title="STL Decomposition Components",
            xaxis_title="Year",
            yaxis_title="Value"
        )

        st.plotly_chart(
            fig_stl,
            use_container_width=True
        )

        st.subheader("Potential Anomaly Records")

        if anomaly_records.empty:

            st.info(
                "No potential anomalies were detected "
                "using the selected threshold."
            )

        else:

            display_anomalies = anomaly_records.copy()

            display_anomalies["Quarter"] = create_period_labels(
                display_anomalies["Date"]
            )

            st.dataframe(
                display_anomalies[
                    [
                        "Quarter",
                        "Actual Production",
                        "Trend",
                        "Seasonal",
                        "Residual"
                    ]
                ].style.format({
                    "Actual Production": "{:,.2f}",
                    "Trend": "{:,.2f}",
                    "Seasonal": "{:,.2f}",
                    "Residual": "{:,.2f}"
                }),
                use_container_width=True
            )

        st.warning(
            "Detected anomalies are statistical signals. "
            "They should be reviewed and validated with agricultural "
            "records before making decisions."
        )

    except Exception as error:

        st.error(
            f"Anomaly detection could not be completed: {error}"
        )


# =========================================================
# PAGE 5: INSIGHTS AND DECISION SUPPORT
# =========================================================

elif navigation == "Insights & Decision Support":

    st.header("Insights & Decision Support")

    st.write(
        "Review historical production patterns, forecasting results, "
        "and potential anomalies to support agricultural planning."
    )

    series = get_complete_series(selected_crop)

    if len(series) < 8:
        st.warning(
            "Not enough observations to generate analysis."
        )
        st.stop()

    # Historical production direction
    first_value = series.iloc[0]
    last_value = series.iloc[-1]

    if first_value != 0:

        percentage_change = (
            (last_value - first_value) / abs(first_value)
        ) * 100

    else:

        percentage_change = np.nan

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Production",
        f"{series.mean():,.2f} MT"
    )

    col2.metric(
        "Minimum Production",
        f"{series.min():,.2f} MT"
    )

    col3.metric(
        "Maximum Production",
        f"{series.max():,.2f} MT"
    )

    st.subheader("Historical Production Pattern")

    if pd.notna(percentage_change):

        st.write(
            f"From the first to the latest available observation, "
            f"production changed by {percentage_change:,.2f}%."
        )

        if percentage_change > 0:

            st.success(
                "The latest production value is higher than "
                "the first recorded value."
            )

        elif percentage_change < 0:

            st.warning(
                "The latest production value is lower than "
                "the first recorded value."
            )

        else:

            st.info(
                "The first and latest production values are equal."
            )

    st.subheader("Forecast-Based Planning Information")

    try:

        analysis = get_forecast_analysis(series)

        forecast = analysis["forecast"]

        st.write(
            f"Selected forecasting model: "
            f"**{analysis['best_model']}**"
        )

        st.write(
            f"Average forecast for the next four quarters: "
            f"**{forecast.mean():,.2f} MT**"
        )

        st.write(
            f"Forecast range: **{forecast.min():,.2f} MT** "
            f"to **{forecast.max():,.2f} MT**"
        )

        if forecast.mean() > series.mean():

            st.info(
                "The average forecast is higher than the historical "
                "average. Agricultural planners may review whether "
                "existing storage, transport, and market arrangements "
                "can support the projected production level."
            )

        else:

            st.info(
                "The average forecast is not higher than the historical "
                "average. Planners may review production conditions, "
                "resource needs, and possible support requirements."
            )

    except Exception as error:

        st.warning(
            f"Forecast-based insight unavailable: {error}"
        )

    st.subheader("Anomaly-Based Planning Information")

    try:

        anomaly_df = get_anomaly_analysis(series)

        anomaly_count = int(
            anomaly_df["Anomaly"].sum()
        )

        st.write(
            f"Potential anomalies detected: **{anomaly_count}**"
        )

        if anomaly_count > 0:

            st.warning(
                "Review the flagged quarters and compare them with "
                "available agricultural reports, weather conditions, "
                "and production records before drawing conclusions."
            )

        else:

            st.success(
                "No potential anomalies were detected using the "
                "current STL residual threshold."
            )

    except Exception as error:

        st.warning(
            f"Anomaly-based insight unavailable: {error}"
        )

    st.subheader("Decision Support Recommendations")

    recommendations = [
        "Use quarterly production forecasts as supporting information "
        "when preparing agricultural production plans.",

        "Review potential anomalies with municipal agricultural offices "
        "and available field records.",

        "Consider historical production patterns when planning "
        "storage, transportation, and distribution requirements.",

        "Update the dataset regularly to support future forecasting "
        "and monitoring activities.",

        "Treat model outputs as decision-support information and "
        "combine them with local agricultural knowledge."
    ]

    for recommendation in recommendations:

        st.markdown(
            f"- {recommendation}"
        )


# =========================================================
# PAGE 6: REPORTS
# =========================================================

elif navigation == "Reports":

    st.header("Reports")

    st.write(
        "View and download the filtered corn production data, "
        "forecast results, and anomaly detection results."
    )

    if filtered_df.empty:
        st.warning("No data available for the selected filters.")
        st.stop()

    st.subheader("Production Data Report")

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

    production_csv = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Production Data (CSV)",
        data=production_csv,
        file_name="corn_production_report.csv",
        mime="text/csv"
    )

    series = get_complete_series(selected_crop)

    if len(series) >= 8:

        st.divider()

        st.subheader("Forecast Report")

        try:

            analysis = get_forecast_analysis(series)

            forecast_report = pd.DataFrame({
                "Date": analysis["forecast"].index,
                "Quarter": create_period_labels(
                    analysis["forecast"].index
                ),
                "Forecasted Production (MT)": (
                    analysis["forecast"].values
                )
            })

            st.dataframe(
                forecast_report,
                use_container_width=True
            )

            forecast_csv = forecast_report.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Forecast Report (CSV)",
                data=forecast_csv,
                file_name="corn_production_forecast.csv",
                mime="text/csv"
            )

        except Exception as error:

            st.warning(
                f"Forecast report unavailable: {error}"
            )

        st.divider()

        st.subheader("Anomaly Detection Report")

        try:

            anomaly_report = get_anomaly_analysis(series)

            anomaly_report["Quarter"] = create_period_labels(
                anomaly_report["Date"]
            )

            st.dataframe(
                anomaly_report,
                use_container_width=True
            )

            anomaly_csv = anomaly_report.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Anomaly Report (CSV)",
                data=anomaly_csv,
                file_name="corn_production_anomaly_report.csv",
                mime="text/csv"
            )

        except Exception as error:

            st.warning(
                f"Anomaly report unavailable: {error}"
            )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Corn Production Time-Series Forecasting and Anomaly Detection "
    "| Agusan del Sur | Data Source: PSA OpenSTAT"
)

st.caption(
    "This dashboard is intended for research and decision-support "
    "purposes. Forecasts and anomaly flags require appropriate "
    "interpretation and validation."
)
