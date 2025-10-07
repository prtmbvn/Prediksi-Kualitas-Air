import pandas as pd
import plotly.express as px

def numeric_columns(df: pd.DataFrame):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]

def hist_figure(df: pd.DataFrame, col: str):
    return px.histogram(df, x=col, nbins=30, title=f"Histogram — {col}")

def scatter_figure(df: pd.DataFrame, xcol: str, ycol: str, color=None):
    return px.scatter(df, x=xcol, y=ycol, color=color, title=f"Scatter — {xcol} vs {ycol}")
