# Visualization & analysis functions
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import missingno as msno
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------
# 1. Target Variable Distribution
# --------------------------
def plot_target_distribution(df, target):
    """
    Plot distribution of target variable (categorical).
    """
    fig = px.histogram(df, x=target, color=target, text_auto=True,
                       title=f"Distribution of Target: {target}")
    fig.update_layout(bargap=0.2)
    fig.show()


# --------------------------
# 2. Categorical Variables
# --------------------------
def plot_categorical_distributions(df, categorical_cols, max_cols=3):
    """
    Plot bar plots of categorical variables using subplots.
    """
    rows = -(-len(categorical_cols) // max_cols)  # ceiling division
    fig = make_subplots(rows=rows, cols=max_cols, subplot_titles=categorical_cols)

    for i, col in enumerate(categorical_cols):
        row, col_pos = divmod(i, max_cols)
        value_counts = df[col].value_counts().reset_index()
        value_counts.columns = [col, "count"]

        bar = go.Bar(x=value_counts[col], y=value_counts["count"], name=col)
        fig.add_trace(bar, row=row + 1, col=col_pos + 1)

    fig.update_layout(height=300 * rows, title="Categorical Variable Distributions")
    fig.show()


# --------------------------
# 3. Numerical Variables
# --------------------------
def plot_numerical_distributions(df, numeric_cols, max_cols=2):
    """
    Plot histograms and boxplots for numeric variables using subplots.
    """
    rows = len(numeric_cols)
    fig = make_subplots(rows=rows, cols=max_cols,
                        subplot_titles=[f"{col} Histogram" for col in numeric_cols] +
                                       [f"{col} Boxplot" for col in numeric_cols])

    for i, col in enumerate(numeric_cols):
        hist = go.Histogram(x=df[col], name=f"{col} Histogram")
        box = go.Box(y=df[col], name=f"{col} Boxplot")

        fig.add_trace(hist, row=i + 1, col=1)
        fig.add_trace(box, row=i + 1, col=2)

    fig.update_layout(height=300 * rows, title="Numerical Variable Distributions")
    fig.show()


# --------------------------
# 4. Correlation Heatmap
# --------------------------
def plot_correlation_heatmap(df, numeric_cols):
    """
    Plot correlation heatmap for numeric variables.
    """
    corr = df[numeric_cols].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Set2", center=0)
    plt.title("Correlation Heatmap")
    plt.show()


# --------------------------
# 5. Missing Data
# --------------------------
def plot_missing_data(df):
    """
    Plot missing data patterns using missingno.
    """
    msno.matrix(df)
    plt.show()

    msno.bar(df)
    plt.show()

    msno.heatmap(df)
    plt.show()
