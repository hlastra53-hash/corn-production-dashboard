# =========================================================
# PAGE 1: DASHBOARD OVERVIEW
# =========================================================

if navigation == "Dashboard Overview":

    st.header("Dashboard Overview")

    if filtered.empty:
        st.warning("No records found for the selected filters.")

    else:
        total_production = filtered["Production_MT"].sum()
        average_production = filtered["Production_MT"].mean()
        record_count = len(filtered)

        coverage = (
            f"{filtered['Year'].min()}–{filtered['Year'].max()}"
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Production", f"{total_production:,.2f} MT")
        col2.metric("Average Production", f"{average_production:,.2f} MT")
        col3.metric("Records", record_count)
        col4.metric("Year Coverage", coverage)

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

        st.plotly_chart(fig, use_container_width=True)


# =========================================================
# PAGE 2: DATA EXPLORATION
# =========================================================

elif navigation == "Data Exploration":

    st.header("Data Exploration")

    if filtered.empty:
        st.warning("No data available.")

    else:
        annual_data = (
            filtered.groupby("Year")["Production_MT"]
            .sum()
            .reset_index()
        )

        st.subheader("Annual Production")

        fig_annual = px.bar(
            annual_data,
            x="Year",
            y="Production_MT",
            title=f"Annual {selected_crop} Production"
        )

        st.plotly_chart(fig_annual, use_container_width=True)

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

        st.plotly_chart(fig_quarter, use_container_width=True)

        st.subheader("Filtered Dataset")

        st.dataframe(
            filtered[
                ["Province", "Croptype", "Year", "Quarter", "Production_MT"]
            ],
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# PAGE 3: FORECASTING ANALYSIS
# =========================================================

elif navigation == "Forecasting Analysis":

    st.header("Forecasting Analysis")

    st.info(
        "Forecasts are estimates based on historical production data."
    )

    forecast_data = get_complete_series(selected_crop)

    try:
        results, best_model, predictions = get_forecast_analysis(
            forecast_data
        )

        st.subheader("Model Performance Comparison")

        performance = pd.DataFrame(results).T

        st.dataframe(
            performance.round(3),
            use_container_width=True
        )

        st.success(
            f"Selected Model: {best_model}"
        )

        last_date = forecast_data.index[-1]

        future_dates = pd.date_range(
            start=last_date + pd.offsets.QuarterBegin(),
            periods=4,
            freq="QS"
        )

        forecast_values = np.maximum(
            np.asarray(predictions, dtype=float),
            0
        )

        st.subheader("Next Four Quarters Forecast")

        forecast_table = pd.DataFrame({
            "Period": create_period_labels(future_dates),
            "Forecasted Production (MT)": forecast_values
        })

        st.dataframe(
            forecast_table.round(2),
            use_container_width=True,
            hide_index=True
        )

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=forecast_data.index,
            y=forecast_data.values,
            mode="lines+markers",
            name="Historical Production"
        ))

        fig.add_trace(go.Scatter(
            x=future_dates,
            y=forecast_values,
            mode="lines+markers",
            name="Forecasted Production",
            line=dict(dash="dash")
        ))

        fig.update_layout(
            title="Historical Production and Forecast",
            xaxis_title="Quarter",
            yaxis_title="Production (Metric Tons)"
        )

        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"Forecasting error: {e}")


# =========================================================
# PAGE 4: ANOMALY DETECTION
# =========================================================

elif navigation == "Anomaly Detection":

    st.header("Anomaly Detection")

    st.info(
        "Anomalies are unusual production values that require "
        "further investigation."
    )

    anomaly_series = get_complete_series(selected_crop)

    try:
        anomaly_results = get_anomaly_analysis(anomaly_series)

        flagged = anomaly_results[
            anomaly_results["Is Anomaly"]
        ]

        col1, col2 = st.columns(2)

        col1.metric("Records Analyzed", len(anomaly_results))
        col2.metric("Potential Anomalies", len(flagged))

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=anomaly_results["Date"],
            y=anomaly_results["Production_MT"],
            mode="lines",
            name="Production"
        ))

        fig.add_trace(go.Scatter(
            x=flagged["Date"],
            y=flagged["Production_MT"],
            mode="markers",
            name="Potential Anomaly",
            marker=dict(size=11, symbol="x")
        ))

        fig.update_layout(
            title="Corn Production Anomaly Detection",
            xaxis_title="Year",
            yaxis_title="Production (Metric Tons)"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Anomaly Detection Results")

        if flagged.empty:
            st.success("No potential anomalies detected.")
        else:
            st.dataframe(
                flagged.round(3),
                use_container_width=True,
                hide_index=True
            )

    except Exception as e:
        st.error(f"Anomaly detection error: {e}")


# =========================================================
# PAGE 5: INSIGHTS & DECISION SUPPORT
# =========================================================

elif navigation == "Insights & Decision Support":

    st.header("Insights & Decision Support")

    if filtered.empty:
        st.warning("No records available.")

    else:
        total = filtered["Production_MT"].sum()
        average = filtered["Production_MT"].mean()

        highest_record = filtered.loc[
            filtered["Production_MT"].idxmax()
        ]

        lowest_record = filtered.loc[
            filtered["Production_MT"].idxmin()
        ]

        st.subheader("Production Summary")

        col1, col2 = st.columns(2)

        col1.metric("Total Production", f"{total:,.2f} MT")
        col2.metric("Average Production", f"{average:,.2f} MT")

        st.write(
            f"**Highest Production:** "
            f"{highest_record['Year']} Q{highest_record['Quarter']} "
            f"({highest_record['Production_MT']:,.2f} MT)"
        )

        st.write(
            f"**Lowest Production:** "
            f"{lowest_record['Year']} Q{lowest_record['Quarter']} "
            f"({lowest_record['Production_MT']:,.2f} MT)"
        )

        st.markdown("---")

        st.subheader("Decision Support Recommendations")

        st.markdown("""
        - Review historical production trends when preparing agricultural plans.
        - Consider quarterly production patterns when allocating agricultural resources.
        - Use forecasting estimates as supporting information for future planning.
        - Investigate unusual production variations with agricultural personnel.
        - Consider other agricultural factors before making decisions.
        """)

        st.caption(
            "Recommendations are supporting considerations and "
            "should be validated by agricultural personnel."
        )


# =========================================================
# PAGE 6: REPORTS
# =========================================================

elif navigation == "Reports":

    st.header("Reports")

    st.write(
        "Generate and download corn production reports."
    )

    if filtered.empty:
        st.warning("No records available.")

    else:
        report_data = filtered[
            [
                "Province",
                "Croptype",
                "Year",
                "Quarter",
                "Production_MT"
            ]
        ].copy()

        st.subheader("Report Preview")

        st.dataframe(
            report_data,
            use_container_width=True,
            hide_index=True
        )

        csv_data = report_data.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Production Report",
            data=csv_data,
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
    "Developed for academic and agricultural planning purposes."
)
