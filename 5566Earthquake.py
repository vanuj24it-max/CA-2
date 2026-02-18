# =====================================================
# EARTHQUAKE DATA ANALYSIS & MAGNITUDE TRENDS
# =====================================================

# 1️⃣ IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA

# 2️⃣ LOAD DATASET
# Keep your CSV file in same folder and change name if needed
df = pd.read_csv("earthquake.csv")

print("\nFirst 5 Rows:\n", df.head())
print("\nDataset Info:\n")
print(df.info())

# =====================================================
# OP 1: Rename Columns
# =====================================================
print("\n--- Op 1: Renaming Columns ---")

df.rename(columns={
    "Latitude": "Lat",
    "Longitude": "Long",
    "Magnitude": "Mag",
    "Depth": "Depth_km"
}, inplace=True)

print(df[['Lat', 'Long', 'Mag', 'Depth_km']].head())

# =====================================================
# OP 2: Datatype Conversion
# =====================================================
print("\n--- Op 2: Datatype Conversion ---")

print("Before:", df['Date'].dtype)
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
print("After:", df['Date'].dtype)

# =====================================================
# OP 3: Create Magnitude Category
# =====================================================
print("\n--- Op 3: Magnitude Category ---")

bins = [0, 4, 6, 10]
labels = ['Minor', 'Moderate', 'Strong']

df['Mag_Category'] = pd.cut(df['Mag'], bins=bins, labels=labels)

print(df[['Mag', 'Mag_Category']].head())

# =====================================================
# OP 4: Mean, Median, Mode
# =====================================================
print("\n--- Op 4: Statistics ---")

print("Mean Magnitude:", df['Mag'].mean())
print("Median Depth:", df['Depth_km'].median())
print("Mode Magnitude:", df['Mag'].mode()[0])

# =====================================================
# OP 5: Detect Outliers (IQR Method)
# =====================================================
print("\n--- Op 5: Detecting Outliers ---")

Q1 = df['Depth_km'].quantile(0.25)
Q3 = df['Depth_km'].quantile(0.75)
IQR = Q3 - Q1

outliers = df[(df['Depth_km'] < (Q1 - 1.5 * IQR)) |
              (df['Depth_km'] > (Q3 + 1.5 * IQR))]

print("Outliers detected:", len(outliers))

# =====================================================
# OP 6: Depth Binning
# =====================================================
print("\n--- Op 6: Depth Category ---")

bins = [0, 70, 300, 700]
labels = ['Shallow', 'Intermediate', 'Deep']

df['Depth_Category'] = pd.cut(df['Depth_km'], bins=bins, labels=labels)

print(df[['Depth_km', 'Depth_Category']].head())

# =====================================================
# OP 7: Aggregation
# =====================================================
print("\n--- Op 7: Aggregation ---")

print(df.groupby('Mag_Category')['Mag'].mean())

# =====================================================
# OP 8: Label Encoding
# =====================================================
print("\n--- Op 8: Label Encoding ---")

le = LabelEncoder()
df['Type_Encoded'] = le.fit_transform(df['Type'])

print(df[['Type', 'Type_Encoded']].head())

# =====================================================
# OP 9: One Hot Encoding
# =====================================================
print("\n--- Op 9: One Hot Encoding ---")

df_encoded = pd.get_dummies(df, columns=['Status'])
print(df_encoded.filter(like='Status').head())

# =====================================================
# OP 10: Normalization
# =====================================================
print("\n--- Op 10: Normalization ---")

scaler = MinMaxScaler()
df['Mag_Normalized'] = scaler.fit_transform(df[['Mag']])

print(df[['Mag', 'Mag_Normalized']].head())

# =====================================================
# OP 11: Correlation
# =====================================================
print("\n--- Op 11: Correlation ---")

print(df[['Mag', 'Depth_km']].corr())

# =====================================================
# OP 12: Histogram
# =====================================================
print("\n--- Op 12: Histogram ---")

plt.hist(df['Mag'], bins=20)
plt.title("Magnitude Distribution")
plt.xlabel("Magnitude")
plt.ylabel("Frequency")
plt.show()

# =====================================================
# OP 13: Boxplot
# =====================================================
print("\n--- Op 13: Boxplot ---")

plt.boxplot(df['Depth_km'])
plt.title("Depth Distribution")
plt.show()

# =====================================================
# OP 14: Scatter Plot
# =====================================================
print("\n--- Op 14: Scatter Plot ---")

plt.scatter(df['Depth_km'], df['Mag'])
plt.xlabel("Depth (km)")
plt.ylabel("Magnitude")
plt.show()

# =====================================================
# OP 15: Feature Extraction (Energy Index)
# =====================================================
print("\n--- Op 15: Feature Extraction ---")

df['Energy_Index'] = df['Mag'] * df['Depth_km']
print(df[['Mag', 'Depth_km', 'Energy_Index']].head())

# =====================================================
# OP 16: PCA
# =====================================================
print("\n--- Op 16: PCA ---")

cols = ['Mag', 'Depth_km']
scaled = StandardScaler().fit_transform(df[cols])

pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled)

df['PCA_1'] = pca_result[:, 0]
df['PCA_2'] = pca_result[:, 1]

print(df[['PCA_1', 'PCA_2']].head())

# =====================================================
# OP 17: Feature Construction
# =====================================================
print("\n--- Op 17: Feature Construction ---")

df['Location_Profile'] = df['Source'].astype(str) + " " + df['Location Source'].astype(str)
print(df[['Location_Profile']].head())

# =====================================================
# OP 18: Tokenization
# =====================================================
print("\n--- Op 18: Tokenization ---")

df['Location_Tokens'] = df['Location_Profile'].str.lower().str.split()
print(df[['Location_Tokens']].head())

print("\n========== PROJECT COMPLETED SUCCESSFULLY ==========")
