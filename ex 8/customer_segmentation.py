import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
# -------------------------------
# Step 1: Load Dataset
# -------------------------------
dataset = pd.read_csv("Mall_Customers.csv")
print(dataset.head())
# -------------------------------
# Step 2: Select Features
# Basis: Income vs Spending
# -------------------------------
X = dataset.iloc[:, [3, 4]].values
# -------------------------------
# Step 3: Elbow Method
# -------------------------------
wcss = []
for i in range(1, 11):
   kmeans = KMeans(n_clusters=i, init="k-means++",random_state=42)
   kmeans.fit(X)
   wcss.append(kmeans.inertia_)
plt.figure(figsize=(8,5))
plt.plot(range(1, 11), wcss, marker="o")
plt.title("elbow method")
plt.xlabel("number of clusters")
plt.ylabel("WCSS")
plt.show()
# -------------------------------
# Step 4: Train Model
# -------------------------------
kmeans = KMeans(n_clusters=5, init="kmeans++",random_state=42)
y_kmeans = kmeans.fit_predict(X)
# -------------------------------
# Step 5: Silhouette Score
# -------------------------------
score = silhouette_score(X, y_kmeans)
print("silhouette score:",score)
# -------------------------------

# Step 6: Cluster Names
# -------------------------------
cluster_names = {
0:"premium customers",
1:"careful customers",
2:"impulsive customers",
3:"budget customers",
4:"standard customers"
}
# Add cluster column
dataset["cluster"]=y_kmeans
dataset["cluster name"]=dataset["cluster"].map(cluster_names)
print(dataset.head())
# -------------------------------
# Step 7: Visualization
# -------------------------------
plt.figure(figsize=(10,7))
plt.scatter(X[y_kmeans == 0, 0], X[y_kmeans == 0, 1], s=100, label=cluster_names[0])
plt.scatter(X[y_kmeans == 1, 0], X[y_kmeans == 1, 1], s=100, label=cluster_names[1])
plt.scatter(X[y_kmeans == 2, 0], X[y_kmeans == 2, 1], s=100, label=cluster_names[2])
plt.scatter(X[y_kmeans == 3, 0], X[y_kmeans == 3, 1], s=100, label=cluster_names[3])
plt.scatter(X[y_kmeans == 4, 0], X[y_kmeans == 4, 1], s=100, label=cluster_names[4])
# Centroids
plt.scatter(kmeans.cluster_centers_[:, 0],
            kmeans.cluster_centers_[:, 1],
            s=300,
            label=&#39;Centroids&#39;)
plt.title(&#39;Customer Segmentation&#39;)
plt.xlabel(&#39;Annual Income (k$)&#39;)
plt.ylabel(&#39;Spending Score (1–100)&#39;)
plt.legend()
plt.show()