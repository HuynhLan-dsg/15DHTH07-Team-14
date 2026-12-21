# tu viet code decision tree tu dau bang numpy
"""
Nguoi phu trach:
Pham Luong Minh Tien

Nhiem vu:
- Gini Index
- Best Split
- Build Tree
- Predict
"""
import numpy as np


class Node:

    def __init__(
        self,
        feature=None,
        threshold=None,
        left=None,
        right=None,
        value=None
    ):

        self.feature = feature
        self.threshold = threshold

        self.left = left
        self.right = right

        self.value = value

class DecisionTree:

    def __init__(
        self,
        max_depth=6,
        min_samples_split=2
    ):

        self.max_depth = max_depth

        self.min_samples_split = min_samples_split

        self.root = None
    def gini(self, y):

        classes = np.unique(y)

        impurity = 1

        for c in classes:

            p = np.sum(y == c) / len(y)

            impurity -= p ** 2

        return impurity
    def split(
        self,
        X_column,
        threshold
    ):

        left_idx = np.where(
            X_column <= threshold
        )[0]

        right_idx = np.where(
            X_column > threshold
        )[0]

        return (
            left_idx,
            right_idx
        )
    def weighted_gini(
        self,
        y,
        left_idx,
        right_idx
    ):

        n = len(y)

        n_left = len(left_idx)

        n_right = len(right_idx)

        if n_left == 0 or n_right == 0:
            return float("inf")

        gini_left = self.gini(
            y[left_idx]
        )

        gini_right = self.gini(
            y[right_idx]
        )

        return (

            (n_left / n) * gini_left

            +

            (n_right / n) * gini_right

        )
    def best_split(
        self,
        X,
        y
    ):

        best_gini = float("inf")

        best_feature = None

        best_threshold = None

        n_features = X.shape[1]

        for feature in range(n_features):

            X_column = X[:, feature]

            thresholds = np.unique(X_column)

            for threshold in thresholds:

                left_idx, right_idx = (
                    self.split(
                        X_column,
                        threshold
                    )
                )

                gini = self.weighted_gini(
                    y,
                    left_idx,
                    right_idx
                )

                if gini < best_gini:

                    best_gini = gini

                    best_feature = feature

                    best_threshold = threshold

        return (
            best_feature,
            best_threshold
        )
    def most_common_label(
        self,
        y
    ):

        values, counts = np.unique(
            y,
            return_counts=True
        )

        return values[
            np.argmax(counts)
        ]
    #hàm build tree
    def build_tree(
        self,
        X,
        y,
        depth=0
    ):
        #điều kiện dừng
        num_samples = len(y)

        num_classes = len(
            np.unique(y)
        )
        if (
            depth >= self.max_depth
            or num_classes == 1
            or num_samples < self.min_samples_split
        ):
            return Node(
                value=self.most_common_label(y)
            )
        #tim điểm chia tốt nhất
        feature, threshold = self.best_split(
            X,
            y
        )

        #tách dữ liệu
        left_idx, right_idx = (
            self.split(
                X[:, feature],
                threshold
            )
        )
        if len(left_idx) == 0 or len(right_idx) == 0:
            return Node(
                value=self.most_common_label(y)
            )

        #gọi đệ quy
        left_child = self.build_tree(
            X[left_idx],
            y[left_idx],
            depth + 1
        )
        right_child = self.build_tree(
            X[right_idx],
            y[right_idx],
            depth + 1
        )

        return Node(
            feature=feature,
            threshold=threshold,
            left=left_child,
            right=right_child
        )

    def fit(
        self,
        X,
        y
    ):

        self.root = self.build_tree(
            X,
            y
        )
    def traverse_tree(
        self,
        x,
        node
    ):

        if node.value is not None:

            return node.value

        if x[node.feature] <= node.threshold:

            return self.traverse_tree(
                x,
                node.left
            )

        return self.traverse_tree(
            x,
            node.right
        )
    def predict(
        self,
        X
    ):

        predictions = [

            self.traverse_tree(
                x,
                self.root
            )

            for x in X

        ]

        return np.array(
            predictions
        )
    def extract_rules(
        self,
        node=None,
        conditions=""
    ):

        if node is None:
            node = self.root

        # Node lá
        if node.value is not None:

            print(
                f"NEU {conditions} "
                f"THI prediction = {node.value}"
            )

            return

        feature = node.feature

        threshold = round(
            node.threshold,
            4
        )

        self.extract_rules(
            node.left,
            conditions +
            f"X[{feature}] <= {threshold} VA "
        )

        self.extract_rules(
            node.right,
            conditions +
            f"X[{feature}] > {threshold} VA "
        )
        # Giai thich duong di cua mot mau qua cay
    def get_all_rules(self, feature_names=None):
        # """
        # Xuat tat ca cac luat tu Decision Tree.

        # Moi duong di tu node goc den node la
        # tuong ung voi mot luat NEU ... THI ...
        # """

        if self.root is None:
            raise ValueError(
                "Can huan luyen Decision Tree truoc khi xuat luat."
            )

        rules = []

        def traverse(node, conditions):

            # Neu la node la
            if node.value is not None:

                prediction = int(node.value)

                if prediction == 0:
                    conclusion = "Khong co benh tim theo nhan du lieu"
                else:
                    conclusion = (
                        f"Co benh tim theo mo hinh "
                        f"(nhan {prediction})"
                    )

                rules.append({
                    "conditions": conditions.copy(),
                    "prediction": prediction,
                    "conclusion": conclusion
                })

                return

            # Lay ten thuoc tinh
            if feature_names is not None:
                feature = feature_names[node.feature]
            else:
                feature = f"X[{node.feature}]"

            threshold = float(node.threshold)

            # Nhanh trai
            left_condition = (
                f"{feature} <= {threshold:.4f}"
            )

            traverse(
                node.left,
                conditions + [left_condition]
            )

            # Nhanh phai
            right_condition = (
                f"{feature} > {threshold:.4f}"
            )

            traverse(
                node.right,
                conditions + [right_condition]
            )

        traverse(self.root, [])

        return rules
    def explain_prediction(self, x, feature_names=None):

        # Kiem tra cay da duoc huan luyen chua
        if self.root is None:
            raise ValueError(
                "Decision Tree chua duoc huan luyen"
            )

        # Bat dau tu node goc
        node = self.root

        # Danh sach luu cac dieu kien
        rules = []

        # Lap den khi gap node la
        while node.value is None:

            feature = node.feature
            threshold = node.threshold

            # Lay ten thuoc tinh
            if feature_names is not None:
                feature_name = feature_names[feature]
            else:
                feature_name = f"X[{feature}]"

            # Lay gia tri thuoc tinh cua benh nhan
            value = x[feature]

            # Kiem tra dieu kien chia nhanh
            if value <= threshold:

                rules.append(
                    f"{feature_name} = {value:.4f} "
                    f"<= {threshold:.4f} -> Trai"
                )

                node = node.left

            else:

                rules.append(
                    f"{feature_name} = {value:.4f} "
                    f"> {threshold:.4f} -> Phai"
                )

                node = node.right

        return {
            "prediction": int(node.value),
            "rules": rules
        }