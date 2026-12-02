            "Review them with agricultural personnel before actual planning."
        )
        st.download_button(
            "Download Forecast Results",
            forecast_table.to_csv(index=False).encode("utf-8"),
            "corn_production_forecast.csv",
            "text/csv",
        )
    except Exception as error:
        st.error(f"Forecasting analysis could not be completed: {error}")

# MODULE 4: ANOMALY DETECTION
elif page == "Anomaly Detection":
    st.header("Corn Production Anomaly Detection")
    st.write("Flag unusual quarterly observations using seasonal decomposition.")
    anomaly_data = df[df["Croptype"] == selected_category].sort_values("Date").copy()
    values = anomaly_data["Production_MT"].astype(float)

    if len(values) < 8:
        st.warning("At least 8 quarterly observations are required.")
        st.stop()

    try:
        decomposition = STL(values.to_numpy(), period=4, robust=True).fit()
        residuals = decomposition.resid
        median_resid = np.median(residuals)
        mad = np.median(np.abs(residuals - median_resid))
        if mad > 0:
            modified_z = 0.6745 * (residuals - median_resid) / mad
        else:
            modified_z = np.zeros(len(residuals))

        anomaly_data["Modified_Z_Score"] = modified_z
        anomaly_data["Anomaly"] = np.abs(modified_z) > 3.5
        count = int(anomaly_data["Anomaly"].sum())

        c1, c2 = st.columns(2)
        c1.metric("Total Observations", len(anomaly_data))
        c2.metric("Detected Anomalies", count)

        fig = px.line(
            anomaly_data, x="Date", y="Production_MT", markers=True,
            title=f"{selected_category} Production and Anomaly Flags",
            labels={"Date": "Quarter", "Production_MT": "Production (Metric Tons)"},
        )
        detected = anomaly_data[anomaly_data["Anomaly"]]
        if not detected.empty:
            fig.add_scatter(
                x=detected["Date"], y=detected["Production_MT"],
                mode="markers", name="Flagged Observation",
                marker={"size": 12, "symbol": "x"},
            )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Flagged Anomaly Records")
        if count:
            records = anomaly_data.loc[
                anomaly_data["Anomaly"],
                ["Province", "Croptype", "Year", "Quarter", "Production_MT", "Modified_Z_Score"],
            ].copy()
            st.dataframe(records.round(3), use_container_width=True, hide_index=True)
            st.download_button(
                "Download Anomaly Records",
                records.to_csv(index=False).encode("utf-8"),
                "corn_production_anomalies.csv",
                "text/csv",
            )
        else:
            st.success("No observations exceeded the selected anomaly threshold.")

        st.warning(
            "An anomaly is a statistically unusual observation, not proof of its cause. "
            "Check flagged periods against agricultural records and local information."
        )
    except Exception as error:
        st.error(f"Anomaly detection could not be completed: {error}")

# MODULE 5: INSIGHTS AND REPORTS
elif page == "Insights & Reports":
    st.header("Insights and Reports")
    if filtered.empty:
        st.warning("No records match the selected filters.")
        st.stop()

    total = filtered["Production_MT"].sum()
    average = filtered["Production_MT"].mean()
    highest = filtered.loc[filtered["Production_MT"].idxmax()]
    lowest = filtered.loc[filtered["Production_MT"].idxmin()]

    st.subheader("Production Summary")
    st.write(
        f"Selected category: **{selected_category}**, "
        f"covering **{selected_years[0]} to {selected_years[1]}**."
    )
    st.write(f"Total recorded production: **{total:,.2f} MT**.")
    st.write(f"Average production per selected quarter: **{average:,.2f} MT**.")

    st.subheader("Highest Recorded Production")
    st.write(
        f"Year: **{int(highest['Year'])}** | Quarter: "
        f"**Q{int(highest['Quarter'])}** | "
        f"Production: **{highest['Production_MT']:,.2f} MT**"
    )

    st.subheader("Lowest Recorded Production")
    st.write(
        f"Year: **{int(lowest['Year'])}** | Quarter: "
        f"**Q{int(lowest['Quarter'])}** | "
        f"Production: **{lowest['Production_MT']:,.2f} MT**"
    )

    st.markdown("---")
    st.subheader("Possible Decision-Support Uses")
    st.markdown("""
    - Review historical production trends when preparing agricultural plans.
    - Use forecast estimates as additional information for production planning.
    - Review unusual production periods for further investigation.
    - Compare corn categories to support production monitoring.
    - Validate dashboard insights with local agricultural records and expert knowledge.
    """)

    st.download_button(
        "Download Selected Records for Reporting",
        filtered.to_csv(index=False).encode("utf-8"),
        "corn_production_report.csv",
        "text/csv",
    )
