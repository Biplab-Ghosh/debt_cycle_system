

import pandas as pd
import plotly.express as px
import streamlit as st



if __name__ == "__main__":
    run_dashboard("worldbank_debt_cycle_output.csv")


def run_dashboard(csv_path: str):
    st.set_page_config(page_title="Debt Cycle Dashboard", layout="wide")
    st.title("Debt Cycle Dashboard")

    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])

    # Sidebar controls
    countries = sorted(df["country"].unique())
    country = st.sidebar.selectbox("Country", countries, index=0)

    dfc = df[df["country"] == country].sort_values("date")

    st.subheader(f"Latest Regime: {dfc['regime'].iloc[-1]}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Debt Cycle Index", f"{dfc['debt_cycle_index'].iloc[-1]:.2f}")
    c2.metric("Beautiful Deleveraging", str(bool(dfc["beautiful"].iloc[-1])))
    c3.metric("Bubble Index", f"{dfc['bubble_index'].iloc[-1]:.2f}")
    c4.metric("Debt/GDP", f"{dfc['debt_to_gdp'].iloc[-1]:.1f}%")

    # --- Time series plots ---
    left, right = st.columns(2)

    with left:
        fig1 = px.line(dfc, x="date", y="debt_cycle_index", title="Debt Cycle Index")
        st.plotly_chart(fig1, use_container_width=True)

    with right:
        fig2 = px.line(dfc, x="date", y=["debt_to_gdp", "interest_payments_to_gdp"],
                       title="Debt & Interest Burden")
        st.plotly_chart(fig2, use_container_width=True)

    left2, right2 = st.columns(2)
    with left2:
        fig3 = px.line(dfc, x="date", y=["real_gdp_growth", "inflation", "policy_rate"],
                       title="Growth, Inflation, Policy Rate")
        st.plotly_chart(fig3, use_container_width=True)

    with right2:
        fig4 = px.line(dfc, x="date", y="fx_reserves_months_import",
                       title="FX Reserves (Months of Imports)")
        st.plotly_chart(fig4, use_container_width=True)

    # --- Tilts table ---
    st.subheader("Suggested Tilts (Rules-Based)")
    tilt_cols = [c for c in dfc.columns if c.startswith("tilt_")]
    st.dataframe(dfc[["date", "regime", "beautiful", "bubble_index"] + tilt_cols].tail(24), use_container_width=True)

    # --- Diagnostics ---
    with st.expander("Show raw data (last 24 rows)"):
        st.dataframe(dfc.tail(24), use_container_width=True)
