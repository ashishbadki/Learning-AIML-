
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_PATH = "data/raw/Telco-Customer-Churn.csv"
OUTPUT_DIR = Path("reports/eda/complete")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD AND PREPARE DATA
# ==========================================

df = pd.read_csv(DATA_PATH)

# Convert TotalCharges into numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
).fillna(0)

# Identify feature types
numerical_columns = df.select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

if "customerID" in categorical_columns:
    categorical_columns.remove("customerID")

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("Numerical:", numerical_columns)
print("Categorical:", categorical_columns)


# ==========================================
# 3. UNIVARIATE ANALYSIS
# ==========================================

print("\n========== UNIVARIATE ANALYSIS ==========")

# Categorical variables
for column in categorical_columns:

    print(f"\n--- {column.upper()} ---")

    print("\nFrequency:")
    print(df[column].value_counts(dropna=False))

    print("\nPercentage:")
    print(
        (df[column].value_counts(normalize=True, dropna=False) * 100)
        .round(2)
    )

    plt.figure(figsize=(8, 5))

    df[column].value_counts(dropna=False).plot(kind="bar")

    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / f"univariate_{column}.png")
    plt.close()


# Numerical variables
for column in numerical_columns:

    series = df[column].dropna()

    print(f"\n--- {column.upper()} ---")

    print("Mean:", series.mean())
    print("Median:", series.median())
    print("Mode:", series.mode().tolist())
    print("Variance:", series.var())
    print("Standard deviation:", series.std())
    print("Minimum:", series.min())
    print("Maximum:", series.max())
    print("Range:", series.max() - series.min())
    print("Skewness:", series.skew())
    print("Kurtosis:", series.kurt())

    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = series[
        (series < lower_bound) | (series > upper_bound)
    ]

    print("IQR:", IQR)
    print("Outlier count:", len(outliers))

    # Histogram
    plt.figure(figsize=(8, 5))
    plt.hist(series, bins=20, edgecolor="black")
    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"univariate_{column}_histogram.png")
    plt.close()

    # Boxplot
    plt.figure(figsize=(8, 4))
    plt.boxplot(series, vert=False)
    plt.title(f"Boxplot of {column}")
    plt.xlabel(column)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"univariate_{column}_boxplot.png")
    plt.close()


# ==========================================
# 4. BIVARIATE ANALYSIS
# ==========================================

print("\n========== BIVARIATE ANALYSIS ==========")

# A. Numerical vs Numerical
# Correlation and scatter plots

print("\n--- Numerical vs Numerical ---")

print("\nCorrelation matrix:")
print(df[numerical_columns].corr())

for i, col1 in enumerate(numerical_columns):
    for col2 in numerical_columns[i + 1:]:

        correlation = df[col1].corr(df[col2])

        print(f"{col1} vs {col2}: {correlation:.3f}")

        plt.figure(figsize=(7, 5))
        plt.scatter(df[col1], df[col2], alpha=0.3)
        plt.title(f"{col1} vs {col2}")
        plt.xlabel(col1)
        plt.ylabel(col2)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"bivariate_{col1}_vs_{col2}.png"
        )
        plt.close()


# B. Categorical vs Categorical
# Cross-tabulation

print("\n--- Categorical vs Categorical ---")

for i, col1 in enumerate(categorical_columns):

    for col2 in categorical_columns[i + 1:]:

        table = pd.crosstab(df[col1], df[col2])

        print(f"\n{col1} vs {col2}:")
        print(table)


# C. Numerical vs Categorical
# Compare numerical distributions across categories

print("\n--- Numerical vs Categorical ---")

for numerical in numerical_columns:

    for categorical in categorical_columns:

        grouped = df.groupby(
            categorical,
            observed=True
        )[numerical].agg(["count", "mean", "median"])

        print(f"\n{numerical} grouped by {categorical}:")
        print(grouped)


# D. Feature vs Target: Churn

print("\n--- Feature vs Churn ---")

for column in categorical_columns:

    if column == "Churn":
        continue

    churn_table = pd.crosstab(
        df[column],
        df["Churn"],
        normalize="index"
    ) * 100

    print(f"\n{column} vs Churn (%):")
    print(churn_table.round(2))

    churn_table.plot(
        kind="bar",
        stacked=True,
        figsize=(8, 5)
    )

    plt.title(f"{column} vs Churn")
    plt.ylabel("Percentage")
    plt.xlabel(column)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"bivariate_{column}_vs_churn.png"
    )
    plt.close()


# Numerical features vs Churn

for column in numerical_columns:

    grouped = df.groupby("Churn")[column].agg(
        ["count", "mean", "median", "std"]
    )

    print(f"\n{column} vs Churn:")
    print(grouped)

    plt.figure(figsize=(7, 5))

    df.boxplot(
        column=column,
        by="Churn"
    )

    plt.title(f"{column} vs Churn")
    plt.suptitle("")
    plt.xlabel("Churn")
    plt.ylabel(column)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"bivariate_{column}_vs_churn.png"
    )
    plt.close()


# ==========================================
# 5. MULTIVARIATE ANALYSIS
# ==========================================

print("\n========== MULTIVARIATE ANALYSIS ==========")

# A. Correlation heatmap

correlation_matrix = df[numerical_columns].corr()

plt.figure(figsize=(10, 8))

plt.imshow(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(numerical_columns)),
    numerical_columns,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(numerical_columns)),
    numerical_columns
)

plt.title("Multivariate Correlation Heatmap")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "multivariate_correlation_heatmap.png")
plt.close()

print("\nCorrelation heatmap:")
print(correlation_matrix)


# B. Multiple categorical features vs Churn

print("\n--- Multi-feature Churn Analysis ---")

group_columns = [
    "Contract",
    "InternetService",
    "PaymentMethod"
]

grouped_churn = (
    df.groupby(group_columns, observed=True)["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .reset_index(name="ChurnPercentage")
)

print(grouped_churn.sort_values(
    "ChurnPercentage",
    ascending=False
))

grouped_churn.to_csv(
    OUTPUT_DIR / "multivariate_churn_combinations.csv",
    index=False
)


# C. Numerical features combined by churn

print("\n--- Numerical Feature Combinations by Churn ---")

print(
    df.groupby("Churn")[numerical_columns]
    .agg(["mean", "median"])
)


# ==========================================
# 6. FINAL SUMMARY
# ==========================================

print("\n========== COMPLETE EDA FINISHED ==========")

print("Total rows:", len(df))
print("Numerical features:", len(numerical_columns))
print("Categorical features:", len(categorical_columns))
print("Output directory:", OUTPUT_DIR)
