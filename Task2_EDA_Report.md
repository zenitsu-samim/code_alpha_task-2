# Internship Project Report – Task 2: Exploratory Data Analysis (EDA)

## 1. Introduction
Exploratory Data Analysis (EDA) is the foundational step of any data analytics workflow. In this task, we analyze the Amazon Fine Food Reviews dataset (568,454 customer reviews) to inspect structure, resolve data quality issues, visualize trends, and test statistical hypotheses.

## 2. Objectives
- Formulate analytical questions prior to exploration.
- Inspect dataset shape, column types, and descriptive statistics.
- Detect and clean missing values, duplicate records, logical anomalies, and outliers.
- Visualize rating distributions and temporal growth.
- Validate hypotheses using statistical tests.

## 3. Tools and Technologies
- Python 3, Pandas, NumPy, Matplotlib, Seaborn, SciPy, Jupyter Notebook / Google Colab.

## 4. Methodology
1. **Data Auditing:** Checked null counts (`ProfileName`, `Summary`), duplicate reviews across product variations, and impossible helpfulness counts (`HelpfulnessNumerator > HelpfulnessDenominator`).
2. **Cleaning & Feature Engineering:** Removed duplicates and anomalies, converted Unix timestamps into `Year`, and computed `WordCount`.
3. **Outlier Detection:** Used the IQR rule ($Q3 + 1.5 \times IQR$) on `WordCount`.
4. **Hypothesis Testing:** Used Pearson correlation and Welch's t-test.

## 5. Results and Discussion
- **Data Quality:** Removing duplicate product-variant reviews reduced 568,454 rows to ~393,000 unique reviews and removed 2 helpfulness anomalies.
- **Rating Skew:** Over 77% of reviews are 4 or 5 stars, showing strong positive skew.
- **Hypotheses:** Longer reviews correlate positively with helpfulness votes ($p < 0.001$), and 1-star reviews are significantly longer on average than 5-star reviews ($p < 0.001$).

## 6. Conclusion
Structured EDA uncovered hidden duplicates and behavioral patterns that directly improve downstream modeling and business reporting.
