# Visualization & analysis functions
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import missingno as msno
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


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

# Categorical Distributions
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

# Categorical Frequency (Relative & Cumulative)
def plot_categorical_frequency(df, categorical_cols, top_n=None):
    """
    Plot relative and cumulative frequency for multiple categorical features.
    """
    rows = len(categorical_cols)

    if rows > 1:
        vertical_spacing = min(0.05, 1 / (rows - 1) - 0.01)
    else:
        vertical_spacing = 0.1

    fig = make_subplots(
        rows=rows, cols=1, 
        subplot_titles=[f"{col} Frequency" for col in categorical_cols],
        shared_xaxes=False,
        vertical_spacing=vertical_spacing,
        specs=[[{"secondary_y": True}] for _ in categorical_cols]
    )

    for i, column in enumerate(categorical_cols):
        freq = df[column].value_counts(normalize=False).reset_index()
        freq.columns = [column, "Count"]

        freq["Relative (%)"] = (freq["Count"] / freq["Count"].sum() * 100).round(2)
        freq["Cumulative (%)"] = freq["Relative (%)"].cumsum()

        if top_n:
            freq = freq.head(top_n)

        y_max = freq["Relative (%)"].max()

        # ✅ Show legend only in first subplot
        showlegend_flag = (i == 0)

        # Bar chart (Relative %)
        fig.add_trace(
            go.Bar(
                x=freq[column], 
                y=freq["Relative (%)"], 
                name="Relative Frequency", 
                marker_color="steelblue",
                text=freq["Relative (%)"],
                textposition="outside",
                showlegend=showlegend_flag  # only first subplot
            ),
            row=i+1, col=1, secondary_y=False
        )

        # Line chart (Cumulative %)
        fig.add_trace(
            go.Scatter(
                x=freq[column], 
                y=freq["Cumulative (%)"], 
                name="Cumulative Frequency", 
                mode="lines+markers",
                line=dict(color="firebrick", width=2),
                showlegend=showlegend_flag  # only first subplot
            ),
            row=i+1, col=1, secondary_y=True
        )

        fig.update_yaxes(
            title_text="Relative Frequency (%)", 
            range=[0, y_max * 1.2],
            row=i+1, col=1, secondary_y=False
        )
        fig.update_yaxes(
            title_text="Cumulative (%)", 
            range=[0, 100], 
            row=i+1, col=1, secondary_y=True
        )
        fig.update_xaxes(tickangle=-45, row=i+1, col=1)

    fig.update_layout(
        title="Relative & Cumulative Frequency of Categorical Variables",
        height=400 * rows,
        showlegend=True
    )

    fig.show()

# Unique Categories
def plot_unique_categories(df, categorical_cols):
    """
    Plot the number of unique categories for each categorical column.
    """
    # Calculate unique counts
    unique_counts = {col: df[col].nunique() for col in categorical_cols}
    unique_df = pd.DataFrame(list(unique_counts.items()), columns=["Column", "Unique Categories"])

    # Create bar chart
    fig = px.bar(
        unique_df, 
        x="Column", 
        y="Unique Categories", 
        text="Unique Categories",
        title="Unique Categories per Categorical Feature"
    )

    # Ensure labels are outside and fully visible
    fig.update_traces(textposition="outside")

    # Add extra headroom to y-axis
    max_val = unique_df["Unique Categories"].max()
    fig.update_layout(
        xaxis_title="Categorical Features", 
        yaxis_title="Number of Unique Categories",
        xaxis_tickangle=-45,
        yaxis=dict(range=[0, max_val * 1.2])  # add 20% extra space above bars
    )

    fig.show()


# --------------------------
# 3. Numerical Variables
# --------------------------

# Histograms
def plot_numerical_histograms(df, numeric_cols, bin_size=15, max_cols=2):
    """
    Plot histograms for numeric variables using subplots.
    """
    rows = -(-len(numeric_cols) // max_cols)  # ceiling division
    fig = make_subplots(rows=rows, cols=max_cols,
                        subplot_titles=[f"{col} Histogram" for col in numeric_cols])

    for i, col in enumerate(numeric_cols):
        row, col_pos = divmod(i, max_cols)
        hist = go.Histogram(x=df[col], nbinsx=bin_size, name=f"{col} Histogram")

        fig.add_trace(hist, row=row + 1, col=col_pos + 1)

    fig.update_layout(height=300 * rows, title="Numerical Variable Histograms")
    fig.show()

# Boxplots
def plot_numerical_boxplots(df, numeric_cols, max_cols=2):
    """
    Plot boxplots for numeric variables using subplots.
    """
    rows = -(-len(numeric_cols) // max_cols)  # ceiling division
    fig = make_subplots(rows=rows, cols=max_cols,
                        subplot_titles=[f"{col} Boxplot" for col in numeric_cols])

    for i, col in enumerate(numeric_cols):
        row, col_pos = divmod(i, max_cols)
        box = go.Box(y=df[col], name=f"{col} Boxplot")

        fig.add_trace(box, row=row + 1, col=col_pos + 1)

    fig.update_layout(height=300 * rows, title="Numerical Variable Boxplots")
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

    plt.show()
