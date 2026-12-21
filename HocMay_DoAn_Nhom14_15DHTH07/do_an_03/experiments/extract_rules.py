"""
DA03 - TRAI TIM KE CHUYEN

Xuat tat ca luat Decision Tree
ra file TXT de doc va dua vao bao cao.

Tranh Data Leakage:
- Preprocessor chi fit tren Train
- StandardScaler chi fit tren Train
- Lay feature_names tu pipeline da fit
"""

from pathlib import Path

from data.tien_xu_ly import prepare_data
from models.decision_tree import DecisionTree


# ==========================================
# 1. LAY DU LIEU VA TEN DAC TRUNG
# ==========================================

(
    X_train,
    X_test,
    y_train,
    y_test,
    scaler,
    feature_names
) = prepare_data(return_preprocessor=True)


# ==========================================
# 2. HUAN LUYEN DECISION TREE
# ==========================================

tree = DecisionTree(
    max_depth=6,
    min_samples_split=2
)

tree.fit(
    X_train,
    y_train.to_numpy()
)


# ==========================================
# 3. LAY TOAN BO LUAT
# ==========================================

rules = tree.get_all_rules(
    feature_names
)


# ==========================================
# 4. TAO THU MUC KET QUA
# ==========================================

output_dir = Path("results")

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

output_file = (
    output_dir / "decision_tree_rules.txt"
)


# ==========================================
# 5. GHI LUAT RA FILE TXT
# ==========================================

with open(
    output_file,
    "w",
    encoding="utf-8"
) as f:

    f.write("DANH SACH LUAT DECISION TREE\n")
    f.write("=" * 60 + "\n\n")

    f.write(
        f"Max Depth: {tree.max_depth}\n"
    )

    f.write(
        f"So dac trung: {len(feature_names)}\n"
    )

    f.write(
        f"Tong so luat: {len(rules)}\n\n"
    )

    f.write(
        "Luu y: Cac nguong duoc tinh tren "
        "du lieu da chuan hoa.\n"
    )

    f.write(
        "Day la luat phan loai cua mo hinh, "
        "khong phai tieu chuan chan doan y khoa.\n\n"
    )

    for i, rule in enumerate(rules, start=1):

        f.write(f"LUAT {i}\n")

        for j, condition in enumerate(
            rule["conditions"]
        ):

            prefix = "NEU" if j == 0 else "VA"

            f.write(
                f"  {prefix} {condition}\n"
            )

        f.write(
            f"THI: {rule['conclusion']}\n"
        )

        f.write("-" * 60 + "\n")


# ==========================================
# 6. THONG BAO KET QUA
# ==========================================

print("=" * 50)
print("XUAT LUAT DECISION TREE")
print("=" * 50)

print("Max Depth:", tree.max_depth)

print("So dac trung:", len(feature_names))

print("Tong so luat:", len(rules))

print("\nDa luu file:")
print(output_file)