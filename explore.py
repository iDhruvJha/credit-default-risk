"""Browse Kaggle's unlabelled applicants, scored and explained. Local only.

Needs the local database, so it cannot be deployed (see app.py for the version
that can). Run from the project root, after src.score_test:
    streamlit run explore.py

Applicants come from Kaggle's application_test table: real applications whose
outcome is not in the data, so the model has never seen them.
"""

import duckdb
import pandas as pd
import streamlit as st

from src.charts import effect_chart, fmt
from src.config import DB_PATH
from src.features import build_features
from src.predict import contributions, load_model, model_inputs, reasons
from src.prepare import ID

st.set_page_config(page_title="Credit default risk", layout="wide")


@st.cache_resource(show_spinner="Scoring every new applicant (about a minute, once)...")
def score_everyone():
    model, cutoff = load_model()
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        apps = con.execute(f"SELECT * FROM application_test ORDER BY {ID}").df()
    x = build_features(apps)
    x.index = apps[ID]
    p = pd.Series(model.predict(model_inputs(model, x)), index=x.index)
    return model, cutoff, x, p


model, cutoff, x, p = score_everyone()

st.title("Credit default risk")
st.caption(
    "Predicted chance that an applicant has repayment difficulties, from the "
    "Home Credit Default Risk data. Gender and age are not model inputs."
)

with st.sidebar:
    st.header("Applicant")
    how = st.radio("Pick", ["Riskiest", "Safest", "Near the cutoff", "By ID"])
    if how == "By ID":
        applicant = st.selectbox("Applicant ID", p.index)
    else:
        if how == "Riskiest":
            pool = p.nlargest(50)
        elif how == "Safest":
            pool = p.nsmallest(50)
        else:
            pool = p.iloc[(p - cutoff).abs().argsort()[:50]]
        applicant = st.selectbox("Applicant ID", pool.index)
    st.divider()
    st.metric("New applicants scored", f"{len(p):,}")
    st.metric("Would be approved", f"{(p < cutoff).mean():.0%}")

risk = p[applicant]
approved = risk < cutoff
left, mid, right = st.columns(3)
left.metric("Predicted risk", f"{risk:.1%}")
mid.metric("Approval cutoff", f"{cutoff:.1%}")
right.metric("Decision", "Approve" if approved else "Refer / reject")
st.write(
    f"This applicant is riskier than **{(p < risk).mean():.0%}** of new applicants. "
    + ("Below the cutoff, so approving is expected to cost less than rejecting."
       if approved else
       "At or above the cutoff, so rejecting is expected to cost less than approving.")
)

st.subheader("Why")
contrib = contributions(model, x.loc[[applicant]]).iloc[0]
r = reasons(contrib, x.loc[applicant], top=6)
st.altair_chart(effect_chart(r), width="stretch")
with st.expander("As a table"):
    st.dataframe(
        r.assign(value=r["value"].map(fmt))[["description", "feature", "value", "effect"]],
        hide_index=True, width="stretch",
    )
st.caption(
    "Each bar is the feature's SHAP value: how far it moved this applicant's score "
    "away from the average applicant's. Red pushes towards rejection, blue towards "
    "approval. These describe the model, not causes. The cutoff assumes a default "
    f"costs {1 / cutoff - 1:.0f} times as much as turning away a good customer."
)
