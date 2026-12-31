import streamlit as st
from analysis_core import survey

st.set_page_config(page_title="Workplace survey | OpenLearn", layout="wide")
st.caption("OPENLEARN   /   2025 CAPSTONE                                    •   MOHIT INSAN")
st.title("Mental health in the tech workplace")
st.write("Explore the 2014 survey and test what machine learning can learn from self-reported answers.")
n, data = survey()
a, b, c = st.columns(3)
a.metric("Survey responses", f"{n:,}")
b.metric("Ages 18–70", f"{len(data):,}")
c.metric("Reported seeking treatment", f"{data.treatment.eq('Yes').mean():.1%}")
st.divider()
for col, path, title, detail in zip(st.columns(3), ["EDA", "supervised", "unsupervised task"],
    ["01   Explore", "02   Predict", "03   Group"],
    ["Compare survey answers across workplace settings and download the counts.",
     "Check whether two models beat simple guesses on unseen responses.",
     "Change the number of clusters and see how distinct the groups are."]):
    with col.container(border=True):
        st.subheader(title)
        st.write(detail)
        st.page_link(f"pages/{path}.py", label="Open " + title.split()[-1].lower() + " →")
st.info(f"Following the classification notebook, we excluded {n-len(data)} ages outside 18–70. Missing answers remain a separate category. These results describe this sample only. They cannot diagnose anyone or determine who needs care.")
