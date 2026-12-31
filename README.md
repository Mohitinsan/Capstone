# Mental health in the tech workplace

OpenLearn 2025 capstone · Mohit Insan

An interactive Streamlit analysis of the 2014 workplace mental health survey in `survey.csv`. The app compares reported treatment across workplace settings, evaluates two prediction tasks and explores groups of similar responses.

## Run locally

Use Python 3.12 from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

Run `python test_app.py` to exercise navigation, empty filters, both prediction tasks and cluster changes. For Streamlit Community Cloud select the branch containing this dashboard, Python 3.12 and entry point `main.py`.

## Demo guide

1. Open Explore. Compare benefits and remote work, check the denominator for each percentage and download the summary. Associations cannot establish causality.
2. Open Predict. Switch between classification and regression. Both use 1,000 training and 250 test responses (seed 120, stratified for classification). The encoder learns categories from training rows only. Each task removes its own target and uses the remaining included columns.
3. Open Group. Compare nine clusters with three. PCA retains at least 90% of variance before K-means. The chart shows only two components. The silhouette score uses all retained components.

| Experiment | Observed result | Interpretation |
| --- | --- | --- |
| Logistic regression | 83.2% accuracy vs 50.4% majority | Better than always picking the common answer |
| Gradient boosting | 5.03 years MAE vs 5.01 median | No improvement over a simple estimate |
| K-means, nine groups | 0.059 silhouette | Weak separation |

## Data and limitations

The app follows the classification notebook's age filter (18–70 inclusive), retaining 1,250 of 1,259 rows. It omits comments, timestamp, location and free-text gender, keeps missing answers as a separate category, one-hot encodes categories and standardizes age when used as an input. Clustering excludes treatment. These choices can produce different metrics from the original notebooks.

The notebooks and serialized artifacts remain for reference. The app fits and caches models directly from the CSV without loading pickle files. Results reflect one split of a historical, self-reported sample. Answers were collected together and may reflect prior treatment. Do not use these models for clinical or employment decisions.
