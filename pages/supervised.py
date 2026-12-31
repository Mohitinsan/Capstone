import pandas as pd
import streamlit as st
from analysis_core import evaluate

st.title("Predict a known answer")
choice = st.radio("Task", ["Treatment classification", "Age regression"], horizontal=True)
classification = choice.startswith("Treatment")
score, base, pairs = evaluate("treatment" if classification else "Age")
st.subheader("Logistic regression" if classification else "Gradient boosting")
st.write("The model uses the other included answers to predict whether a respondent reported seeking treatment." if classification else
         "A sequence of small decision trees estimates age. Each tree tries to correct earlier errors.")
st.caption(f"80% training · 20% testing · {len(pairs)} unseen responses · fixed split")
a, b = st.columns(2)
if classification:
    a.metric("Accuracy", f"{score:.1%}")
    b.metric("Always guess the majority", f"{base:.1%}")
    st.write("Higher accuracy is better. The diagonal cells count correct predictions.")
    st.table(pd.crosstab(pairs.Reported, pairs.Predicted).rename_axis(
        index="Reported", columns="Predicted").add_prefix("Predicted "))
    st.caption("The survey records past treatment. This is a retrospective exercise, not a recommendation.")
else:
    a.metric("Mean absolute error", f"{score:.2f} years")
    b.metric("Always guess the median", f"{base:.2f} years")
    st.write("Lower error is better. Zero on the vertical axis means an exact prediction. Positive errors mean the model overestimated age.")
    pairs["Error (years)"] = pairs.Predicted - pairs.Reported
    st.scatter_chart(pairs, x="Reported", y="Error (years)", color="#0D9488")
st.info("The model beats the baseline on this split." if (score > base if classification else score < base)
        else "The model does not beat the baseline on this split.")
