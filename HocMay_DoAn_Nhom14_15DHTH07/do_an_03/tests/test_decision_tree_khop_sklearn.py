import numpy as np

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score

from sklearn.metrics import f1_score

from models.decision_tree import DecisionTree

from data.tien_xu_ly import prepare_data


X_train, X_test, y_train, y_test = prepare_data()


# Decision Tree tu viet
my_tree = DecisionTree(
    max_depth=5
)

my_tree.fit(
    X_train,
    y_train.values
)

my_pred = my_tree.predict(
    X_test
)


# Decision Tree sklearn
sk_tree = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

sk_tree.fit(
    X_train,
    y_train
)

sk_pred = sk_tree.predict(
    X_test
)


print("So mau test:")
print(len(X_test))

print("\nSo ket qua du doan tu viet:")
print(len(my_pred))

print("\nSo ket qua sklearn:")
print(len(sk_pred))

#accurary của cây tự quyết
my_acc = accuracy_score(
    y_test,
    my_pred
)

#accurary của sklearn
sk_acc = accuracy_score(
    y_test,
    sk_pred
)

print("\nAccuracy tu viet:")
print(my_acc)

print("\nAccuracy sklearn:")
print(sk_acc)

#f1
my_f1 = f1_score(
    y_test,
    my_pred,
    average="weighted"
)

sk_f1 = f1_score(
    y_test,
    sk_pred,
    average="weighted"
)

print("\nF1 Score tu viet:")
print(my_f1)

print("\nF1 Score sklearn:")
print(sk_f1)