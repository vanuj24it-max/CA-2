# ============================================
# ROAD ACCIDENT ANALYSIS AND SEVERITY PREDICTION
# ============================================

# 1️⃣ IMPORTING LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA

# 2️⃣ LOAD DATASET
df = pd.read_csv("Road.csv")   # Change path if needed

print("\nFirst 5 Rows:\n", df.head())
print("\nDataset Info:\n")
print(df.info())

# =========================================================
# OP 1: Renaming Columns
# =========================================================
print("\n--- Op 1: Renaming Columns ---")
df.rename(columns={
    'Age_band_of_driver': 'Driver_Age_Band',
    'Sex_of_driver': 'Driver_Sex',
    'Accident_severity': 'Severity'
}, inplace=True)

print(df[['Driver_Age_Band', 'Driver_Sex', 'Severity']].head())

# =========================================================
# OP 2: Datatype Conversion
# =========================================================
print("\n--- Op 2: Datatype Conversion ---")
df['Number_of_vehicles_involved'] = pd.to_numeric(df['Number_of_vehicles_involved'], errors='coerce')
df['Number_of_casualties'] = pd.to_numeric(df['Number_of_casualties'], errors='coerce')

print(df[['Number_of_vehicles_involved', 'Number_of_casualties']].dtypes)

# =========================================================
# OP 3: Creating Total Impact
# =========================================================
print("\n--- Op 3: Creating Total Impact ---")
df['Total_Impact'] = df['Number_of_vehicles_involved'] + df['Number_of_casualties']
print(df[['Number_of_vehicles_involved','Number_of_casualties','Total_Impact']].head())

# =========================================================
# OP 4: Mean
# =========================================================
print("\n--- Op 4: Mean ---")
print("Mean Casualties:", df['Number_of_casualties'].mean())

# =========================================================
# OP 5: Median
# =========================================================
print("\n--- Op 5: Median ---")
print("Median Vehicles Involved:", df['Number_of_vehicles_involved'].median())

# =========================================================
# OP 6: Mode
# =========================================================
print("\n--- Op 6: Mode ---")
print("Mode Severity:", df['Severity'].mode()[0])

# =========================================================
# OP 7: Detecting Outliers (IQR Method)
# =========================================================
print("\n--- Op 7: Detecting Outliers ---")
Q1 = df['Number_of_casualties'].quantile(0.25)
Q3 = df['Number_of_casualties'].quantile(0.75)
IQR = Q3 - Q1

outliers = df[(df['Number_of_casualties'] < Q1 - 1.5*IQR) |
              (df['Number_of_casualties'] > Q3 + 1.5*IQR)]

print("Outliers Detected:", len(outliers))

# =========================================================
# OP 8: Binning
# =========================================================
print("\n--- Op 8: Binning ---")
bins = [0,1,3,10]
labels = ['Low','Medium','High']
df['Casualty_Level'] = pd.cut(df['Number_of_casualties'], bins=bins, labels=labels)

print(df[['Number_of_casualties','Casualty_Level']].head())

# =========================================================
# OP 9: Aggregation
# =========================================================
print("\n--- Op 9: Aggregation ---")
print(df.groupby('Driver_Sex')['Number_of_casualties'].mean())

# =========================================================
# OP 10: Label Encoding
# =========================================================
print("\n--- Op 10: Label Encoding ---")
le = LabelEncoder()
df['Severity_Encoded'] = le.fit_transform(df['Severity'])

print(df[['Severity', 'Severity_Encoded']].head())

# =========================================================
# OP 11: One Hot Encoding
# =========================================================
print("\n--- Op 11: One Hot Encoding ---")
df_encoded = pd.get_dummies(df, columns=['Weather_conditions'])
print(df_encoded.filter(like='Weather_conditions').head())

# =========================================================
# OP 12: Normalization (MinMax Scaling)
# =========================================================
print("\n--- Op 12: Normalization ---")
scaler = MinMaxScaler()
df['Casualties_Normalized'] = scaler.fit_transform(df[['Number_of_casualties']])

print(df[['Number_of_casualties','Casualties_Normalized']].head())

# =========================================================
# OP 13: Correlation
# =========================================================
print("\n--- Op 13: Correlation ---")
correlation = df[['Number_of_vehicles_involved',
                  'Number_of_casualties',
                  'Total_Impact']].corr()

print(correlation)

# =========================================================
# OP 14: Histogram
# =========================================================
print("\n--- Op 14: Histogram ---")
plt.hist(df['Number_of_casualties'], bins=10)
plt.title("Distribution of Casualties")
plt.xlabel("Number of Casualties")
plt.ylabel("Frequency")
plt.show()

# =========================================================
# OP 15: Boxplot
# =========================================================
print("\n--- Op 15: Boxplot ---")
plt.boxplot(df['Number_of_casualties'])
plt.title("Boxplot of Casualties")
plt.show()

# =========================================================
# OP 16: Scatter Plot
# =========================================================
print("\n--- Op 16: Scatter Plot ---")
plt.scatter(df['Number_of_vehicles_involved'],
            df['Number_of_casualties'])
plt.xlabel("Vehicles Involved")
plt.ylabel("Casualties")
plt.show()

# =========================================================
# OP 17: Feature Extraction (High Risk)
# =========================================================
print("\n--- Op 17: Feature Extraction ---")
df['High_Risk'] = df['Severity'].apply(
    lambda x: 1 if x == 'Fatal injury' else 0
)

print(df[['Severity', 'High_Risk']].head())

# =========================================================
# OP 18: PCA
# =========================================================
print("\n--- Op 18: PCA ---")
cols = ['Number_of_vehicles_involved','Number_of_casualties']
scaled = StandardScaler().fit_transform(df[cols])

pca = PCA(n_components=2)
result = pca.fit_transform(scaled)

df['PCA1'] = result[:,0]
df['PCA2'] = result[:,1]

print(df[['PCA1','PCA2']].head())

# =========================================================
# OP 19: Feature Construction
# =========================================================
print("\n--- Op 19: Feature Construction ---")
df['Accident_Profile'] = (
    df['Driver_Sex'].astype(str) + " " +
    df['Driver_Age_Band'].astype(str) + " " +
    df['Weather_conditions'].astype(str)
)

print(df['Accident_Profile'].head())

# =========================================================
# OP 20: Tokenization
# =========================================================
print("\n--- Op 20: Tokenization ---")

df['Profile_Lower'] = df['Accident_Profile'].str.lower()
df['Profile_Tokens'] = df['Profile_Lower'].apply(lambda x: x.split())

print(df[['Accident_Profile', 'Profile_Tokens']].head())

print("\n========== PROJECT COMPLETED SUCCESSFULLY ==========")
