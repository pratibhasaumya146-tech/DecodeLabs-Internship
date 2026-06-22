import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load Dataset
df = pd.read_csv("Mall_Customers.csv")

print("\n===== DATASET INFO =====")
print(df.head())

# Select only numeric columns
X = df.select_dtypes(include=np.number)

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA (Reduce dimensions)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("\n===== PCA EXPLAINED VARIANCE =====")
print(pca.explained_variance_ratio_)

# Elbow Method
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X_pca)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.show()

# Silhouette Scores
print("\n===== SILHOUETTE SCORES =====")

best_score = -1
best_k = 2

for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_pca)

    score = silhouette_score(X_pca, labels)
    print(f"K = {k}  -->  Score = {score:.4f}")

    if score > best_score:
        best_score = score
        best_k = k

print("\nBest Number of Clusters:", best_k)

# Final Model
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_pca)

df["Cluster"] = clusters

# Save Output
df.to_csv("customer_segments_output.csv", index=False)

# Visualization
plt.figure(figsize=(8, 6))
plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=clusters
)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.grid(True)
plt.show()

print("\n===== CLUSTER SUMMARY =====")
print(df.groupby("Cluster").mean(numeric_only=True))

print("\nProject Completed Successfully!")
print("Output File Saved: customer_segments_output.csv")