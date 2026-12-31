import streamlit as st
from analysis_core import clusters

st.title("Find patterns without labels")
st.write("K-means groups similar survey responses without seeing the treatment answer. Try different group counts and compare separation.")
k = st.slider("Number of groups", 2, 10, 9)
plot, profile, score, dimensions, shown = clusters(k)
st.metric("Silhouette score", f"{score:.3f}")
st.caption("Values near 1 suggest distinct groups. Near 0 suggests overlap. Negative values suggest some responses may fit another group better.")
st.scatter_chart(plot, x="PC 1", y="PC 2", color="Group")
st.write(f"PCA compresses the answers into {dimensions} dimensions retaining at least 90% of variation. The two axes shown capture {shown:.1%}. Overlap in this view may hide differences in other dimensions.")
st.subheader("Group profiles")
st.dataframe(profile)
st.caption("Remote and benefits show the percentage answering Yes. Group numbers are arbitrary and can change when you move the slider.")
