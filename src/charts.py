"""Charts shared by the apps."""

import altair as alt
import pandas as pd

RAISES, LOWERS = "#ec4647", "#257de0"  # diverging pair: red raises risk, blue lowers


def fmt(v) -> str:
    """Show a feature value briefly, with "missing" for NaN."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "missing"
    if isinstance(v, float):
        return f"{v:,.3f}" if abs(v) < 10 else f"{v:,.0f}"
    return str(v)


def effect_chart(r: pd.DataFrame) -> alt.Chart:
    """Bar chart of the reasons from src.predict.reasons."""
    shown = r["value"].map(fmt)
    data = r.assign(value=shown, label=r["description"] + "  = " + shown)
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, height=14)
        .encode(
            x=alt.X("effect:Q", title="Push on the score (log-odds)"),
            y=alt.Y("label:N", sort="-x", title=None,
                    axis=alt.Axis(labelLimit=420, labelFontSize=12)),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(domain=["raises risk", "lowers risk"],
                                range=[RAISES, LOWERS]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("description:N", title="Feature"),
                alt.Tooltip("feature:N", title="Column"),
                alt.Tooltip("value:N", title="Value"),
                alt.Tooltip("effect:Q", title="Push", format="+.3f"),
            ],
        )
        .properties(height=34 * len(data))
    )
