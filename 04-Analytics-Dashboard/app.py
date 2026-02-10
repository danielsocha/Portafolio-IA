import streamlit as st
import pandas as pd

st.set_page_config(page_title="Analytics Dashboard", layout="wide")

df = pd.read_csv("data/kpi_sample.csv", parse_dates=["date"])

st.title("Business Analytics Dashboard (Demo)")

c1, c2, c3 = st.columns(3)
total_leads = df[df["metric"]=="leads"]["value"].sum()
total_conv = df[df["metric"]=="conversions"]["value"].sum()
conv_rate = (total_conv / total_leads) if total_leads else 0.0

c1.metric("Total Leads", int(total_leads))
c2.metric("Total Conversions", int(total_conv))
c3.metric("Conversion Rate", f"{conv_rate:.2%}")

st.subheader("Trends")
pivot = df.pivot_table(index="date", columns="metric", values="value", aggfunc="sum").reset_index()
st.line_chart(pivot.set_index("date"))

st.subheader("By Region")
region = st.selectbox("Region", sorted(df["region"].unique()))
sub = df[df["region"] == region].pivot_table(index="date", columns="metric", values="value", aggfunc="sum").reset_index()
st.area_chart(sub.set_index("date"))
