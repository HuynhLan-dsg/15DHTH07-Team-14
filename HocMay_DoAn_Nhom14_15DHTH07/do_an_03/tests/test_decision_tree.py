import numpy as np

from models.decision_tree import DecisionTree

tree = DecisionTree()

y = np.array([
    0,0,0,1,1
])

print(
    tree.gini(y)
)
import numpy as np

from models.decision_tree import DecisionTree

X = np.array([
    [20],
    [30],
    [40],
    [60],
    [70]
])

y = np.array([
    0,
    0,
    0,
    1,
    1
])

tree = DecisionTree()

tree.fit(X, y)

pred = tree.predict(X)

print("Ket qua du doan:")
print(pred)