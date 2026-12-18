"""Score a loan applicant typed into a form, and explain the decision.

Needs only models/lightgbm.txt and models/app_defaults.json, so it can be
deployed without the Kaggle data. Run from the project root:
    streamlit run app.py
"""

import lightgbm as lgb
import streamlit as st

from src.applicant import fill, load_defaults, policy_flags, share_below, typical
from src.charts import effect_chart, fmt
from src.predict import MODEL_PATH, contributions, describe, model_inputs, reasons

st.set_page_config(page_title="Credit default risk", layout="wide")


@st.cache_resource
def load():
    return lgb.Booster(model_file=str(MODEL_PATH)), load_defaults()


model, d = load()
cutoff = d["cutoff"]
cats = d["categories"]

st.title("Credit default risk")
st.caption(
    "Enter an applicant to see the predicted chance of repayment difficulties, the "
    "decision, and why. A LightGBM model trained on the Home Credit Default Risk "
    "data (test ROC-AUC 0.790). Gender and age are not inputs. Fields not on the "
    "form take a typical applicant's value."
)


def pick(label, column, key=None):
    options = cats[column]
    default = d["mode"][column]
    return st.selectbox(label, options, index=options.index(default),
                        key=key, format_func=lambda v: v.replace("_", " "))


def money(label, column):
    return st.number_input(label, min_value=0.0, value=float(round(d["median"][column])),
                           step=1000.0, format="%.0f")


with st.sidebar:
    st.header("Applicant")
    st.subheader("Loan")
    inputs = {
        "NAME_CONTRACT_TYPE": pick("Type", "NAME_CONTRACT_TYPE"),
        "AMT_CREDIT": money("Loan amount", "AMT_CREDIT"),
        "AMT_ANNUITY": money("Regular repayment (annuity)", "AMT_ANNUITY"),
        "AMT_GOODS_PRICE": money("Price of the goods", "AMT_GOODS_PRICE"),
    }

    st.subheader("Income and work")
    inputs["AMT_INCOME_TOTAL"] = money("Income", "AMT_INCOME_TOTAL")
    inputs["NAME_INCOME_TYPE"] = pick("Source of income", "NAME_INCOME_TYPE")
    employed = st.checkbox("Has a job", value=True)
    inputs["years_employed"] = (
        st.slider("Years in current job", 0.0, 40.0,
                  round(-d["median"]["DAYS_EMPLOYED"] / 365.25, 1), 0.5)
        if employed else None
    )
    inputs["OCCUPATION_TYPE"] = pick("Occupation", "OCCUPATION_TYPE")
    inputs["ORGANIZATION_TYPE"] = pick("Type of employer", "ORGANIZATION_TYPE")

    st.subheader("Household")
    inputs["NAME_EDUCATION_TYPE"] = pick("Education", "NAME_EDUCATION_TYPE")
    inputs["NAME_FAMILY_STATUS"] = pick("Family status", "NAME_FAMILY_STATUS")
    inputs["NAME_HOUSING_TYPE"] = pick("Housing", "NAME_HOUSING_TYPE")
    inputs["CNT_CHILDREN"] = st.number_input("Children", 0, 20, 0)
    inputs["CNT_FAM_MEMBERS"] = st.number_input(
        "Family members, including the applicant", 1, 20,
        max(int(d["median"]["CNT_FAM_MEMBERS"]), inputs["CNT_CHILDREN"] + 1))
    inputs["FLAG_OWN_REALTY"] = "Y" if st.checkbox("Owns a home", value=True) else "N"
    owns_car = st.checkbox("Owns a car", value=False)
    inputs["FLAG_OWN_CAR"] = "Y" if owns_car else "N"
    if owns_car:
        inputs["OWN_CAR_AGE"] = st.number_input("Age of car, in years", 0, 60, 9)
    rating = st.radio("Home region rating", [1, 2, 3], index=1, horizontal=True,
                      help="1 is the best-rated region, 3 the worst.")
    inputs["REGION_RATING_CLIENT"] = inputs["REGION_RATING_CLIENT_W_CITY"] = rating

    st.subheader("External credit scores")
    st.caption("From 0 (worst) to 1 (best). Prefilled where most applicants have "
               "one; clear a score if unknown.")
    for i in (1, 2, 3):
        c = f"EXT_SOURCE_{i}"
        typical_score = round(d["median"][c], 2) if d["missing_share"][c] <= 0.5 else None
        inputs[c] = st.number_input(f"Score {i}", 0.0, 1.0, value=typical_score,
                                    step=0.05, format="%.2f")

    st.subheader("Credit history")
    history = {
        "bureau": st.checkbox("Has credits with other lenders", value=True),
        "previous": st.checkbox("Has borrowed from Home Credit before", value=True),
        "card": st.checkbox("Has a Home Credit card", value=False),
    }
    if history["bureau"]:
        inputs["BUREAU_COUNT"] = st.number_input("Credits with other lenders", 1, 100, 4)
        inputs["BUREAU_ACTIVE_COUNT"] = st.number_input(
            "Of which still open", 0, inputs["BUREAU_COUNT"],
            min(2, inputs["BUREAU_COUNT"]))
        inputs["BUREAU_DEBT_RATIO"] = st.slider(
            "Share of that credit still owed", 0.0, 1.0,
            round(d["median"]["BUREAU_DEBT_RATIO"], 2), 0.01)
    if history["previous"]:
        inputs["PREV_COUNT"] = st.number_input("Earlier applications to Home Credit",
                                               1, 100, 3)
        inputs["PREV_REFUSED_SHARE"] = st.slider("Share of them refused", 0.0, 1.0,
                                                 0.0, 0.05)
        inputs["INST_LATE_SHARE_LAST_YEAR"] = st.slider(
            "Share of repayments late in the last year", 0.0, 1.0, 0.0, 0.01)
    if history["card"]:
        inputs["CARD_USE_MEAN"] = st.slider("Average share of card limit used",
                                            0.0, 1.0, 0.3, 0.05)

x = fill(typical(d, history), inputs, d)
risk = float(model.predict(model_inputs(model, x))[0])
approved = risk < cutoff
flags = policy_flags(x, d)

left, mid, right = st.columns(3)
left.metric("Predicted risk", f"{risk:.1%}" + (" (unreliable)" if flags else ""))
mid.metric("Approval cutoff", f"{cutoff:.1%}")
if flags:
    right.metric("Decision", "Refer for review")
    st.warning(
        "**Policy check failed, so the model is not trusted for this applicant.** "
        "It learned only from loans Home Credit had approved, so it has never seen "
        "an applicant like this:\n\n" + "\n".join(f"- {f}" for f in flags)
    )
else:
    right.metric("Decision", "Approve" if approved else "Refer / reject")
st.write(
    f"Riskier than about **{share_below(risk, d):.0%}** of real new applicants. "
    + (f"**{(cutoff - risk) * 100:.1f} points below** the cutoff, so approving is "
       "expected to cost less than rejecting."
       if approved else
       f"**{(risk - cutoff) * 100:.1f} points above** the cutoff, so rejecting is "
       "expected to cost less than approving.")
)
st.caption(
    "The external credit scores carry the most weight. With good scores, a single "
    "problem in the credit history rarely crosses the cutoff on its own; several "
    "together, or lower scores, do. Most real applicants (about 73%) are approved. "
    "Amounts are in the dataset's own currency, which it does not name."
)

st.subheader("Why")
contrib = contributions(model, x).iloc[0]
r = reasons(contrib, x.iloc[0], top=6)
st.altair_chart(effect_chart(r), width="stretch")
with st.expander("As a table"):
    st.dataframe(
        r.assign(value=r["value"].map(fmt))[["description", "feature", "value", "effect"]],
        hide_index=True, width="stretch",
    )
with st.expander("All model inputs for this applicant"):
    st.dataframe(
        x.T.rename(columns={0: "value"}).assign(
            value=lambda t: t["value"].map(fmt),
            description=lambda t: [describe(c) for c in t.index],
        ),
        width="stretch",
    )
st.caption(
    "Each bar is the feature's SHAP value: how far it moved this applicant's score "
    "away from the average applicant's. Red pushes towards rejection, blue towards "
    "approval. These describe the model, not causes. The cutoff assumes a default "
    f"costs {1 / cutoff - 1:.0f} times as much as turning away a good customer. "
    "A demonstration on public data, not a lending tool."
)
