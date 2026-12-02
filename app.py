import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Corn Production Analytics", page_icon="🌽", layout="wide")

GREEN = "#12643B"
st.markdown("""
<style>
    .stApp {background-color: #F7FAF7;}
    [data-testid="stSidebar"] {background: #0B3D2E;}
    [data-testid="stSidebar"] * {color: white;}
    div[data-testid="stMetric"] {background:#EAF4EC;padding:14px;border-radius:12px;border:1px solid #D5E7D9;}
    h1, h2, h3 {color:#10452E;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv("clean_corn_agusan_del_sur_2010_2025.csv")
    required = {"Province", "Croptype", "Year", "Quarter", "Production_MT"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    df["Production_MT"] = pd.to_numeric(df["Production_MT"], errors="coerce")
    q_order = ["Q1", "Q2", "Q3", "Q4"]
    df["Quarter"] = pd.Categorical(df["Quarter"], categories=q_order, ordered=True)
    df = df.dropna(subset=["Year", "Production_MT", "Quarter"]).copy()
    df["Period"] = pd.PeriodIndex(
        year=df["Year"].astype(int),
        quarter=df["Quarter"].astype(str).str[-1].astype(int),
        freq="Q"
    )
    df["PeriodDate"] = df["Period"].dt.to_timestamp()
    return df.sort_values(["Croptype", "Period"])

try:
    data = load_data()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

st.sidebar.title("🌽 Corn Analytics")
st.sidebar.caption("Agusan del Sur | PSA quarterly data")
page = st.sidebar.radio(
    "Navigate",
    ["Dashboard Overview", "Data Exploration", "Forecasting Analysis",
     "Anomaly Detection", "Insights & Reports"]
)

st.title("🌽 Corn Production Analytics")
st.subheader("Agusan del Sur")
st.caption("Interactive decision-support dashboard | Quarterly production, 2010–2025")

categories = ["Total Corn", "Yellow Corn", "White Corn"]
selected_crop = st.sidebar.selectbox("Corn category", categories, index=0)
min_year, max_year = int(data["Year"].min()), int(data["Year"].max())
year_range = st.sidebar.slider("Year range", min_year, max_year, (min_year, max_year))
quarter_options = ["Q1", "Q2", "Q3", "Q4"]
selected_quarters = st.sidebar.multiselect("Quarter", quarter_options, default=quarter_options)

filtered = data[
    (data["Croptype"] == selected_crop) &
    (data["Year"].between(year_range[0], year_range[1])) &
    (data["Quarter"].astype(str).isin(selected_quarters))
].copy()

if filtered.empty:
    st.warning("No records match the selected filters. Please change the filters.")
    st.stop()

total = filtered["Production_MT"].sum()
average = filtered["Production_MT"].mean()
record_count = len(filtered)

if page == "Dashboard Overview":
    st.markdown("### Dashboard Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Production in selected view", f"{total:,.2f} MT")
    c2.metric("Average per quarter", f"{average:,.2f} MT")
    c3.metric("Records shown", f"{record_count:,}")
    c4.metric("Dataset coverage", f"{min_year}–{max_year}")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Historical Production Trends")
        trend = data[
            (data["Croptype"] == selected_crop) &
            (data["Year"].between(year_range[0], year_range[1])) &
            (data["Quarter"].astype(str).isin(selected_quarters))
        ]
        fig = px.line(trend, x="PeriodDate", y="Production_MT",
                      markers=True, labels={"PeriodDate":"Quarter","Production_MT":"Production (MT)"})
        fig.update_traces(line_color=GREEN)
        fig.update_layout(height=370, margin=dict(l=10,r=10,t=25,b=10))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### Corn Category Comparison")
        comp = data[
            (data["Year"].between(year_range[0], year_range[1])) &
            (data["Quarter"].astype(str).isin(selected_quarters))
        ].groupby("Croptype", as_index=False)["Production_MT"].sum()
        fig2 = px.bar(comp, x="Croptype", y="Production_MT", color="Croptype",
                      labels={"Croptype":"Corn category","Production_MT":"Production (MT)"})
        fig2.update_layout(height=370, showlegend=False, margin=dict(l=10,r=10,t=25,b=10))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Quarterly Production Summary")
    summary = filtered.groupby(filtered["Quarter"].astype(str), observed=False)["Production_MT"].agg(
        ["count", "sum", "mean", "min", "max"]
    ).reset_index()
    summary.columns = ["Quarter", "Records", "Total (MT)", "Average (MT)", "Minimum (MT)", "Maximum (MT)"]
    st.dataframe(summary, use_container_width=True, hide_index=True)

elif page == "Data Exploration":
    st.markdown("### Data Exploration")
    all_view = data[
        (data["Year"].between(year_range[0], year_range[1])) &
        (data["Quarter"].astype(str).isin(selected_quarters))
    ]
    a, b = st.columns(2)
    with a:
        annual = all_view.groupby(["Year", "Croptype"], as_index=False)["Production_MT"].sum()
        fig = px.line(annual, x="Year", y="Production_MT", color="Croptype", markers=True,
                      labels={"Production_MT":"Annual production (MT)"})
        st.plotly_chart(fig, use_container_width=True)
    with b:
        qtr = all_view.groupby(["Quarter", "Croptype"], observed=False, as_index=False)["Production_MT"].mean()
        fig = px.bar(qtr, x="Quarter", y="Production_MT", color="Croptype", barmode="group",
                     labels={"Production_MT":"Average production (MT)"})
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Filtered data")
    st.dataframe(filtered.drop(columns=["Period", "PeriodDate"]), use_container_width=True, hide_index=True)
    st.download_button("Download filtered data (CSV)", filtered.drop(columns=["Period", "PeriodDate"]).to_csv(index=False),
                       "filtered_corn_production.csv", "text/csv")

elif page == "Forecasting Analysis":
    st.markdown("### Forecasting Analysis")
    st.info("The app compares a Seasonal Naive baseline with Holt-Winters using the last eight quarters as a chronological test set. The better MAE is selected for the displayed four-quarter forecast.")
    series = (data[data["Croptype"] == selected_crop]
              .sort_values("Period")["Production_MT"].astype(float).reset_index(drop=True))
    if len(series) < 20:
        st.warning("Not enough quarterly observations for this forecasting setup.")
    else:
        train, test = series.iloc[:-8], series.iloc[-8:]
        # Seasonal naive: each forecast repeats the value from four quarters earlier.
        # Multi-step seasonal-naive forecast repeats the last observed four-quarter pattern.
        naive_pred = [float(v) for v in train.iloc[-4:].tolist()] * 2
        naive_mae = mean_absolute_error(test, naive_pred)
        naive_rmse = mean_squared_error(test, naive_pred) ** 0.5
        hw_mae, hw_rmse, hw_pred = np.inf, np.inf, None
        try:
            hw = ExponentialSmoothing(train, trend="add", seasonal="add",
                                      seasonal_periods=4, initialization_method="estimated").fit(optimized=True)
            hw_pred = np.asarray(hw.forecast(8), dtype=float)
            hw_mae = mean_absolute_error(test, hw_pred)
            hw_rmse = mean_squared_error(test, hw_pred) ** 0.5
        except Exception:
            pass
        metrics = pd.DataFrame([
            {"Model":"Seasonal Naive","MAE":naive_mae,"RMSE":naive_rmse},
            {"Model":"Holt-Winters additive","MAE":hw_mae,"RMSE":hw_rmse}
        ])
        best_model = "Holt-Winters additive" if hw_mae < naive_mae else "Seasonal Naive"
        st.metric("Selected model based on test MAE", best_model)
        st.dataframe(metrics.replace([np.inf, -np.inf], np.nan), use_container_width=True, hide_index=True)
        st.caption("MAE and RMSE are calculated on the chronological eight-quarter test period. Results are preliminary and should be reviewed.")
        if best_model == "Holt-Winters additive":
            final_model = ExponentialSmoothing(series, trend="add", seasonal="add",
                                                seasonal_periods=4, initialization_method="estimated").fit(optimized=True)
            forecast = np.asarray(final_model.forecast(4), dtype=float)
        else:
            forecast = np.array([series.iloc[-4+i] for i in range(4)], dtype=float)
        last_period = data[data["Croptype"] == selected_crop]["Period"].max()
        future_periods = pd.period_range(last_period + 1, periods=4, freq="Q")
        forecast_df = pd.DataFrame({"Quarter": future_periods.astype(str), "Forecast (MT)": forecast})
        fig = go.Figure()
        hist = data[data["Croptype"] == selected_crop].sort_values("Period").tail(16)
        fig.add_trace(go.Scatter(x=hist["Period"].astype(str), y=hist["Production_MT"],
                                 mode="lines+markers", name="Historical"))
        fig.add_trace(go.Scatter(x=forecast_df["Quarter"], y=forecast_df["Forecast (MT)"],
                                 mode="lines+markers", name="Forecast", line=dict(dash="dash")))
        fig.update_layout(yaxis_title="Production (MT)", xaxis_title="Quarter", height=420)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(forecast_df, use_container_width=True, hide_index=True)
        st.download_button("Download forecast (CSV)", forecast_df.to_csv(index=False),
                           "corn_production_forecast.csv", "text/csv")

elif page == "Anomaly Detection":
    st.markdown("### Anomaly Detection")
    st.info("Anomalies are statistical flags for review. They do not explain the cause of a production change.")
    series_df = data[data["Croptype"] == selected_crop].sort_values("Period").copy()
    values = series_df["Production_MT"].astype(float).to_numpy()
    try:
        stl = STL(values, period=4, robust=True).fit()
        residual = stl.resid
        med = np.median(residual)
        mad = np.median(np.abs(residual - med))
        if mad == 0:
            flags = np.zeros(len(residual), dtype=bool)
        else:
            modified_z = 0.6745 * (residual - med) / mad
            flags = np.abs(modified_z) > 3.5
        series_df["Residual"] = residual
        series_df["Status"] = np.where(flags, "Flagged for review", "Within expected range")
        fig = px.scatter(series_df, x="PeriodDate", y="Production_MT", color="Status",
                         hover_data=["Year","Quarter","Residual"],
                         labels={"PeriodDate":"Quarter","Production_MT":"Production (MT)"})
        st.plotly_chart(fig, use_container_width=True)
        flagged = series_df[series_df["Status"] == "Flagged for review"]
        st.metric("Quarters flagged for review", len(flagged))
        st.dataframe(flagged[["Year","Quarter","Production_MT","Residual","Status"]],
                     use_container_width=True, hide_index=True)
        st.download_button("Download anomaly results (CSV)",
                           series_df[["Year","Quarter","Production_MT","Residual","Status"]].to_csv(index=False),
                           "corn_anomaly_results.csv", "text/csv")
    except Exception as exc:
        st.error(f"Anomaly analysis could not be completed: {exc}")

elif page == "Insights & Reports":
    st.markdown("### Insights & Reports")
    st.write(f"The current view contains **{record_count} quarterly records** for **{selected_crop}**, with total recorded production of **{total:,.2f} metric tons**.")
    st.write("Use the historical and analytical pages to review trends, forecasts, and statistical flags before making planning decisions.")
    st.warning("Recommendations should be written only after reviewing validated analysis and, where possible, discussing the results with intended agricultural users.")
    export = filtered.drop(columns=["Period", "PeriodDate"])
    st.download_button("Download selected data summary (CSV)", export.to_csv(index=False),
                       "corn_data_summary.csv", "text/csv")
    st.markdown("#### Data preview")
    st.dataframe(export, use_container_width=True, hide_index=True)

st.sidebar.divider()
st.sidebar.caption("Source: PSA OpenSTAT | 2010–2025")
st.sidebar.caption("Prototype for academic research. Verify all outputs before reporting.")
