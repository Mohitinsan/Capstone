from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


@st.cache_data
def survey():
    raw = pd.read_csv(Path(__file__).with_name("survey.csv"))
    data = raw.loc[raw.Age.between(18, 70)].drop(
        columns=["Timestamp", "comments", "Country", "state", "Gender"]
    )
    return len(raw), data.fillna("Missing")


def encoder(frame):
    parts = [("answers", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
              frame.select_dtypes(include="object").columns.tolist())]
    if "Age" in frame:
        parts.append(("age", StandardScaler(), ["Age"]))
    return ColumnTransformer(parts)


@st.cache_data
def evaluate(target):
    _, data = survey()
    x, y = data.drop(columns=target), data[target]
    classify = target == "treatment"
    train, test, labels, actual = train_test_split(
        x, y, test_size=.2, random_state=120, stratify=y if classify else None
    )
    if classify:
        model = LogisticRegression(max_iter=1000)
        dummy, score = DummyClassifier(strategy="most_frequent"), accuracy_score
    else:
        model = GradientBoostingRegressor(random_state=110)
        dummy, score = DummyRegressor(strategy="median"), mean_absolute_error
    with threadpool_limits(limits=1):
        predicted = make_pipeline(encoder(x), model).fit(train, labels).predict(test)
        baseline = dummy.fit(train, labels).predict(test)
    pairs = pd.DataFrame({"Reported": actual, "Predicted": predicted})
    return score(actual, predicted), score(actual, baseline), pairs


@st.cache_data
def clusters(k):
    _, data = survey()
    x = data.drop(columns="treatment")
    with threadpool_limits(limits=1):
        matrix = encoder(x).fit_transform(x)
        pca = PCA(n_components=.90, svd_solver="full")
        points = pca.fit_transform(matrix)
        labels = KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(points)
        score = silhouette_score(points, labels)
    groups = pd.Series(labels + 1, index=data.index).map("Group {}".format)
    plot = pd.DataFrame(points[:, :2], columns=["PC 1", "PC 2"], index=data.index)
    plot["Group"] = groups
    profile = data.assign(Remote=data.remote_work.eq("Yes") * 100,
                          Benefits=data.benefits.eq("Yes") * 100).groupby(groups).agg(
        Responses=("Age", "size"), **{"Median age": ("Age", "median"),
        "Remote (%)": ("Remote", "mean"), "Benefits (%)": ("Benefits", "mean")})
    return plot, profile.round(1), score, pca.n_components_, pca.explained_variance_ratio_[:2].sum()
