# ============================================
# HEART DISEASE DATA ANALYSIS PROJECT
# ============================================

# -------------------------------
# 1. IMPORTING LIBRARIES
# -------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA

# -------------------------------
# 2. LOAD DATASET
# -------------------------------

# Make sure heart.csv is in same folder
df = pd.read_csv("heart.csv")

print("\nDataset Loaded Successfully")
print(df.head())


# -------------------------------
# 3. RENAMING COLUMNS
# -------------------------------

print("\n--- Op 1: Renaming Columns ---")

df.rename(columns={
    'trestbps': 'Resting_BP',
    'chol': 'Cholesterol',
    'thalach': 'Max_Heart_Rate',
    'target': 'Heart_Disease_Status'
}, inplace=True)

print(df[['Resting_BP', 'Cholesterol', 'Max_Heart_Rate']].head())


# -------------------------------
# 4. DATATYPE CONVERSION
# -------------------------------

print("\n--- Op 2: Datatype Conversion ---")
print("Before Dtype:", df['age'].dtype)

df['age'] = df['age'].astype(int)

print("After Dtype:", df['age'].dtype)


# -------------------------------
# 5. CREATE HEALTH RISK SCORE
# -------------------------------

print("\n--- Op 3: Creating Health Risk Score ---")

df['Health_Risk_Score'] = (
    df['Resting_BP'] +
    df['Cholesterol'] +
    df['Max_Heart_Rate']
)

print(df[['Health_Risk_Score']].head())


# -------------------------------
# 6. MEAN, MEDIAN, MODE
# -------------------------------

print("\n--- Op 4: Mean ---")
print("Mean Age:", df['age'].mean())

print("\n--- Op 5: Median ---")
print("Median Age:", df['age'].median())

print("\n--- Op 6: Mode ---")
print("Mode Age:", df['age'].mode()[0])


# -------------------------------
# 7. DETECTING OUTLIERS (IQR)
# -------------------------------

print("\n--- Op 7: Detecting Outliers ---")

Q1 = df['Cholesterol'].quantile(0.25)
Q3 = df['Cholesterol'].quantile(0.75)
IQR = Q3 - Q1

outliers = df[
    (df['Cholesterol'] < Q1 - 1.5 * IQR) |
    (df['Cholesterol'] > Q3 + 1.5 * IQR)
]

print("Number of Outliers:", len(outliers))


# -------------------------------
# 8. BINNING
# -------------------------------

print("\n--- Op 8: Binning ---")

bins = [0, 40, 60, 100]
labels = ['Young', 'Middle_Age', 'Old']

df['Age_Group'] = pd.cut(df['age'], bins=bins, labels=labels)

print(df[['age', 'Age_Group']].head())


# -------------------------------
# 9. AGGREGATION
# -------------------------------

print("\n--- Op 9: Aggregation ---")

agg = df.groupby('sex')['Cholesterol'].mean()
print(agg)


# -------------------------------
# 10. LABEL ENCODING
# -------------------------------

print("\n--- Op 10: Label Encoding ---")

df['sex_encoded'] = df['sex'].map({0: 'Female', 1: 'Male'})

print(df[['sex', 'sex_encoded']].head())


# -------------------------------
# 11. ONE HOT ENCODING
# -------------------------------

print("\n--- Op 11: One-Hot Encoding ---")

df_encoded = pd.get_dummies(df, columns=['cp'], prefix='ChestPain')
print(df_encoded.head())


# -------------------------------
# 12. HISTOGRAM
# -------------------------------

print("\n--- Op 12: Histogram ---")

plt.hist(df['age'])
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()


# -------------------------------
# 13. BOXPLOT
# -------------------------------

print("\n--- Op 13: Boxplot ---")

plt.boxplot(df['Cholesterol'])
plt.title("Cholesterol Boxplot")
plt.show()


# -------------------------------
# 14. SCATTER PLOT
# -------------------------------

print("\n--- Op 14: Scatter Plot ---")

plt.scatter(df['age'], df['Cholesterol'])
plt.xlabel("Age")
plt.ylabel("Cholesterol")
plt.title("Age vs Cholesterol")
plt.show()


# -------------------------------
# 15. FEATURE EXTRACTION
# -------------------------------

print("\n--- Op 15: Feature Extraction ---")

features = df[['age', 'Cholesterol', 'Resting_BP']]
print(features.head())


# -------------------------------
# 16. PCA (Principal Component Analysis)
# -------------------------------

print("\n--- Op 16: PCA ---")

pca = PCA(n_components=2)
principal_components = pca.fit_transform(features)

print("PCA Result (First 5 Rows):")
print(principal_components[:5])


# -------------------------------
# 17. FEATURE CONSTRUCTION
# -------------------------------

print("\n--- Op 17: Feature Construction ---")

df['Health_Index'] = (
    df['age'].astype(str) + "_" +
    df['Cholesterol'].astype(str)
)

print(df['Health_Index'].head())


# -------------------------------
# 18. TOKENIZATION
# -------------------------------

print("\n--- Op 18: Tokenization ---")

df['Health_Index'] = (
    df['age'].astype(str) + "_" +
    df['Resting_BP'].astype(str) + "_" +
    df['Cholesterol'].astype(str)
)

df['Health_Tokens'] = df['Health_Index'].apply(lambda x: x.split("_"))

print(df[['Health_Index', 'Health_Tokens']].head())


# -------------------------------
# 19. LOWER CASING COLUMN NAMES
# -------------------------------

print("\n--- Op 19: Lowercasing Column Names ---")

df.columns = df.columns.str.lower()

print(df.columns.tolist())


# -------------------------------
# 20. NORMALIZATION (StandardScaler)
# -------------------------------

print("\n--- Op 20: Normalization ---")

num_cols = ['age', 'resting_bp', 'cholesterol',
            'max_heart_rate', 'oldpeak']

scaler = StandardScaler()

df[num_cols] = scaler.fit_transform(df[num_cols])

print(df[num_cols].head())


print("\n=== PROJECT COMPLETED SUCCESSFULLY ===")
