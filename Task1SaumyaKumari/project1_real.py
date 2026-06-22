import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ====================================
# LOAD DATASET
# ====================================

df = pd.read_csv("titanic.csv")

print("===== DATASET SHAPE =====")
print(df.shape)

# ====================================
# MISSING VALUE HANDLING
# ====================================

print("\n===== MISSING VALUES BEFORE =====")
print(df.isnull().sum())

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Cabin"] = df["Cabin"].fillna("Unknown")

print("\n===== MISSING VALUES AFTER =====")
print(df.isnull().sum())

# ====================================
# OUTLIER DETECTION USING IQR
# ====================================

Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("\n===== OUTLIER ANALYSIS =====")
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

outliers = df[
    (df["Fare"] < lower_limit) |
    (df["Fare"] > upper_limit)
]

print("\nNumber of Outliers:", len(outliers))

# Remove Outliers
df = df[
    (df["Fare"] >= lower_limit) &
    (df["Fare"] <= upper_limit)
]

print("\nDataset Shape After Outlier Removal:")
print(df.shape)

# ====================================
# FEATURE ENGINEERING
# ====================================

df["FamilySize"] = (
    df["SibSp"] +
    df["Parch"] +
    1
)

df["IsAlone"] = (
    df["FamilySize"] == 1
).astype(int)

df["FarePerPerson"] = (
    df["Fare"] /
    df["FamilySize"]
)

print("\n===== FEATURES CREATED =====")
print(
    df[
        [
            "FamilySize",
            "IsAlone",
            "FarePerPerson"
        ]
    ].head()
)

# ====================================
# VISUALIZATIONS
# ====================================

# Fare Boxplot
plt.figure(figsize=(8,5))
sns.boxplot(x=df["Fare"])
plt.title("Fare Distribution After Outlier Removal")
plt.savefig("fare_boxplot.png")
plt.show()

# Age Histogram
plt.figure(figsize=(8,5))
plt.hist(df["Age"], bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.savefig("age_distribution.png")
plt.show()

# Survival Count
plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.savefig("survival_count.png")
plt.show()

# Passenger Class Distribution
plt.figure(figsize=(6,4))
sns.countplot(x="Pclass", data=df)
plt.title("Passenger Class Distribution")
plt.savefig("pclass_distribution.png")
plt.show()

# ====================================
# CORRELATION ANALYSIS
# ====================================

corr = df[
    [
        "Survived",
        "Pclass",
        "Age",
        "Fare",
        "FamilySize",
        "IsAlone"
    ]
].corr()

print("\n===== CORRELATION MATRIX =====")
print(corr)

plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True)
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()

# ====================================
# SAVE FINAL DATASET
# ====================================

df.to_csv(
    "cleaned_titanic_final.csv",
    index=False
)

print("\nPROJECT COMPLETED SUCCESSFULLY")
print("Final dataset saved as cleaned_titanic_final.csv")