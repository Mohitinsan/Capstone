import streamlit as st
from analysis_core import survey

st.title("Explore survey responses")
_, data = survey()
field = st.selectbox("Compare reported treatment by", ["benefits", "remote_work",
    "tech_company", "care_options", "leave", "work_interfere", "family_history"],
    format_func=lambda s: s.replace("_", " ").capitalize())
lo, hi = st.slider("Age range", 18, 70, (18, 70))
sample = data[data.Age.between(lo, hi)]
if sample.empty:
    st.warning("No responses in this range. Widen the age range.")
    st.stop()
table = sample.treatment.eq("Yes").groupby(sample[field]).agg(["size", "sum"])
table.columns = ["Responses", "Reported treatment"]
table["Yes (%)"] = (100 * table["Reported treatment"] / table.Responses).round(1)
st.subheader(f"Reported treatment across {len(sample):,} responses")
st.bar_chart(table["Yes (%)"], color="#0D9488", y_label="Yes (%)")
st.dataframe(table)
st.caption("Each bar divides Yes answers by all responses in that row. Small groups can give unstable percentages. Differences do not establish cause.")
st.download_button("Download summary CSV", table.to_csv(), "survey_summary.csv", "text/csv")
