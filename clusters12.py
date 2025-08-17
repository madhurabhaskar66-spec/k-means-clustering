
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans


url = "https://www.kaggleusercontent.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python"
df = pd.read_csv("Mall_Customers.csv")  


print(df.head())
print(df.describe())
print(df.info())


data = df.drop(['CustomerID', 'Gender'], axis=1)


sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', data=data)
plt.title("Customers by Income and Spending Score")
plt.show()


inertia = []
K = range(1, 11)
for k in K:
    model = KMeans(n_clusters=k, random_state=42)
    model.fit(data)
    inertia.append(model.inertia_)

plt.plot(K, inertia, 'bx-')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.title('Elbow Method For Optimal k')
plt.show()


kmeans = KMeans(n_clusters=5, random_state=42)
data['Cluster'] = kmeans.fit_predict(data)


plt.figure(figsize=(8, 5))
sns.scatterplot(
    x='Annual Income (k$)', y='Spending Score (1-100)',
    hue='Cluster', data=data, palette='Set2'
)
plt.title("Customer Segments")
plt.legend()
plt.show()
