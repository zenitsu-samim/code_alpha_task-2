import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid")
os.makedirs("outputs", exist_ok=True)

# 1. Load Dataset
df = pd.read_csv("data/Reviews.csv")
print(f"Dataset Loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")
print(df.info())
print(df.describe())

# 2. Data Quality Checks
print("\nMissing Values:\n", df.isnull().sum())
review_dupes = df.duplicated(subset=["UserId", "ProfileName", "Time", "Text"]).sum()
print(f"Duplicate reviews: {review_dupes:,}")
anomalies = df[df["HelpfulnessNumerator"] > df["HelpfulnessDenominator"]]
print(f"Anomalies (Numerator > Denominator): {len(anomalies)}")

# 3. Cleaning & Feature Engineering
df_clean = df[df["HelpfulnessNumerator"] <= df["HelpfulnessDenominator"]].copy()
df_clean = df_clean.drop_duplicates(subset=["UserId", "ProfileName", "Time", "Text"])
df_clean = df_clean.dropna(subset=["Text", "Score"])
df_clean["Summary"] = df_clean["Summary"].fillna("No Summary")
df_clean["ProfileName"] = df_clean["ProfileName"].fillna("Anonymous")
df_clean["ReviewDate"] = pd.to_datetime(df_clean["Time"], unit="s")
df_clean["Year"] = df_clean["ReviewDate"].dt.year
df_clean["WordCount"] = df_clean["Text"].astype(str).apply(lambda x: len(x.split()))

# 4. Outlier Detection (IQR)
Q1 = df_clean["WordCount"].quantile(0.25)
Q3 = df_clean["WordCount"].quantile(0.75)
IQR = Q3 - Q1
upper_bound = Q3 + 1.5 * IQR
outliers = df_clean[df_clean["WordCount"] > upper_bound]
print(f"Outliers (> {upper_bound:.1f} words): {len(outliers):,}")

# 5. Visualizations
plt.figure(figsize=(8, 5))
ax = sns.countplot(data=df_clean, x="Score", palette="viridis")
plt.title("Distribution of Customer Star Ratings", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/star_rating_distribution.png", dpi=150)
plt.close()

plt.figure(figsize=(10, 5))
df_clean.groupby("Year").size().plot(kind="line", marker="o", color="#2b5c8f", linewidth=2.5)
plt.title("Growth of Amazon Fine Food Reviews Over Time", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/yearly_review_trend.png", dpi=150)
plt.close()

# 6. Hypothesis Testing
corr, p_val_corr = stats.pearsonr(df_clean["WordCount"], df_clean["HelpfulnessNumerator"])
print(f"Hypothesis 1 (WordCount vs Helpful Votes): r = {corr:.4f}, p = {p_val_corr:.4e}")

words_5star = df_clean[df_clean["Score"] == 5]["WordCount"]
words_1star = df_clean[df_clean["Score"] == 1]["WordCount"]
t_stat, p_val_t = stats.ttest_ind(words_1star, words_5star, equal_var=False)
print(f"Hypothesis 2 (1-Star mean={words_1star.mean():.2f}, 5-Star mean={words_5star.mean():.2f}): t = {t_stat:.2f}, p = {p_val_t:.4e}")

plt.figure(figsize=(9, 5))
sns.boxplot(data=df_clean[df_clean["WordCount"] <= 300], x="Score", y="WordCount", palette="coolwarm")
plt.title("Review Word Count by Star Rating (<= 300 words)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/wordcount_by_rating_boxplot.png", dpi=150)
plt.close()
print("Task 2 EDA complete! Charts saved in outputs/.")
