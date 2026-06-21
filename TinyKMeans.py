import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

iris = load_iris()
X = iris.data[:, :2]

def Visualize(X, Centriods, labels):
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=50)
    plt.scatter(Centriods[:, 0], Centriods[:, 1], c='red', s=200, marker='x')
    plt.show()

def KMeans(X, k, iterations=100):
    Centriods = X[np.random.choice(X.shape[0], k, replace=False)]
    for _ in range(iterations):
        labels = np.argmin(np.linalg.norm(X[:, np.newaxis] - Centriods, axis=2), axis=1)
        Visualize(X, Centriods, labels)
        new_Centriods = np.array([X[labels == i].mean(axis=0) for i in range(k)])
        
        if np.all(Centriods == new_Centriods):
            break
        Centriods = new_Centriods
    return Centriods, labels

k = 3
Centriods, labels = KMeans(X, k)
