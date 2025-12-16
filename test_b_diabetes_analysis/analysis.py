import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

DATA_PATH = "data/clean/diabetes_eda.csv"
PLOT_DIR = "out/plots"

os.makedirs(PLOT_DIR, exist_ok=True)

NUMERIC_COLS = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]

df = pd.read_csv(DATA_PATH)


# Summary Statistics

summary = []

for col in NUMERIC_COLS:
    summary.append({
        "Feature": col,
        "Mean": df[col].mean(),
        "Std": df[col].std(),
        "Min": df[col].min(),
        "Median": df[col].median(),
        "Max": df[col].max(),
        "% Missing": df[col].isnull().mean() * 100
    })

summary_df = pd.DataFrame(summary)
print("\nSummary Statistics:")
print(summary_df.to_string(index=False))

print("\nGender Counts:")
print(df["gender"].value_counts())

print("\nSmoking History Counts:")
print("\nSmoking History Counts:")
print(df["smoking_history"].value_counts())


diabetes_prevalence = df["diabetes"].mean() * 100
print(f"\nDiabetes Prevalence: {diabetes_prevalence:.2f}%")


# Correlation Analysis
correlations = {}

for col in NUMERIC_COLS:
    correlations[col] = df[col].corr(df["diabetes"])

correlations = dict(sorted(
    correlations.items(),
    key=lambda x: abs(x[1]),
    reverse=True
))

with open("correlation.json", "w") as f:
    json.dump(correlations, f, indent=2)

# heatmap
plt.figure(figsize=(6, 4))
sns.heatmap(df[NUMERIC_COLS + ["diabetes"]].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/correlation_heatmap.png")
plt.close()


# Risk Group Statistics
risk_groups = []

def add_group(name, condition):
    subset = df[condition]
    risk_groups.append({
        "Cohort": name,
        "N": len(subset),
        "Diabetes %": subset["diabetes"].mean() * 100
    })

add_group("Elderly", df["age"] >= 60)
add_group("Overweight", df["bmi"] >= 30)
add_group("Hypertension", df["hypertension"] == 1)
add_group("Heart Disease", df["heart_disease"] == 1)
add_group("High Glucose", df["blood_glucose_level"] >= 180)
add_group(
    "Smokers",
    df["smoking_history"].isin(["current", "former", "ever"])

)

risk_df = pd.DataFrame(risk_groups)
risk_df.to_csv("risk_groups.csv", index=False)


# Feature Distributions

for col in NUMERIC_COLS:
    plt.figure()
    sns.histplot(df[col], kde=True)
    plt.title(f"Histogram of {col}")
    plt.savefig(f"{PLOT_DIR}/hist_{col}.png")
    plt.close()

    plt.figure()
    sns.boxplot(x=df["diabetes"], y=df[col])
    plt.title(f"{col} by Diabetes")
    plt.savefig(f"{PLOT_DIR}/box_{col}.png")
    plt.close()

# Smoking vs diabetes
plt.figure()
smoking_df = df.copy()
smoking_df["is_smoker"] = df["smoking_history"].isin(
    ["current", "former", "ever"]
).astype(int)

sns.barplot(x="is_smoker", y="diabetes", data=smoking_df)
plt.title("Smoking vs Diabetes Prevalence")
plt.savefig(f"{PLOT_DIR}/smoking_vs_diabetes.png")
plt.close()



# Multicollinearity Check

corr_matrix = df[NUMERIC_COLS].corr()
warnings = []

for i in range(len(NUMERIC_COLS)):
    for j in range(i + 1, len(NUMERIC_COLS)):
        val = corr_matrix.iloc[i, j]
        if abs(val) > 0.8:
            warnings.append(
                f"High correlation detected between "
                f"{NUMERIC_COLS[i]} and {NUMERIC_COLS[j]} (r={val:.2f})"
            )

with open("multicollinearity.txt", "w") as f:
    for w in warnings:
        f.write(w + "\n")

print("\nMulticollinearity Warnings:")
for w in warnings:
    print("⚠️", w)
