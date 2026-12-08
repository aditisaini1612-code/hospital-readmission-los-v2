"""Matplotlib and seaborn charts for the Streamlit dashboard."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")


def outcome_chart(frame: pd.DataFrame):
    counts = frame["readmitted"].value_counts(dropna=False)
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    sns.barplot(x=counts.index, y=counts.values, ax=ax, color="#4c84c3")
    ax.set(title="Readmission outcome counts", xlabel="Source outcome label", ylabel="Encounters")
    fig.tight_layout()
    return fig


def los_chart(frame: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    sns.histplot(data=frame, x="los_days", bins=14, ax=ax, color="#50a392")
    ax.set(title="Length-of-stay distribution", xlabel="Days in hospital", ylabel="Encounters")
    fig.tight_layout()
    return fig


def age_readmission_chart(frame: pd.DataFrame):
    if "age" not in frame.columns:
        return None
    rate = frame.groupby("age", observed=False)["readmit_30d"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8.2, 3.2))
    sns.barplot(data=rate, x="age", y="readmit_30d", ax=ax, color="#7b8fca")
    ax.set(title="Observed 30-day readmission rate by age band", xlabel="Age band", ylabel="Rate")
    ax.tick_params(axis="x", rotation=30)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    fig.tight_layout()
    return fig
