"""
experiments/baseline_experiment.py
Nguoi phu trach: Doan Duong Gia

Danh gia 3 baseline bang CV phan tang 5 phan x lap 10 lan (= 50 lan do / mo hinh),
cho CA bai nhi phan va bai 5 muc benh. Chi GHI SO ra results/ (khong ve hinh;
viec ve hinh la cua analysis/ve_hinh.py).

Chay (tu thu muc goc du an):
    python -m experiments.baseline_experiment          # danh gia + ghi results/
    python -m experiments.baseline_experiment --luu    # them: luu mo hinh cho app/models/

Dau ra:
    results/baseline_diem.csv       diem tung fold (de kiem dinh ghep cap)
    results/baseline_tom_tat.csv    trung binh +- do lech chuan
    results/baseline_wilcoxon.csv   kiem dinh Wilcoxon ghep cap giua cac mo hinh
"""
import itertools
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score, make_scorer
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split

from models.baseline import (HAT_GIONG, TEN_HIEN_THI, TEN_MO_HINH, nap_X_y,
                             tao_bo_tinh_chinh)

SO_FOLD, SO_LAN = 5, 10
BAI_TOAN = {"nhi_phan": True, "5_muc": False}
DO_DO_CHINH = {"nhi_phan": "accuracy", "5_muc": "f1_macro"}  # chot truoc khi chay
KET_QUA = Path("results")
THU_MUC_APP = Path("app/models")

CHAM = {
    "accuracy": make_scorer(accuracy_score),
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
}


def chay_baseline():
    KET_QUA.mkdir(exist_ok=True)
    dong = []
    for bai, nhi_phan in BAI_TOAN.items():
        X, y = nap_X_y(nhi_phan)
        # cung random_state => MOI mo hinh dung CUNG bo fold (can cho kiem dinh ghep cap)
        cv = RepeatedStratifiedKFold(n_splits=SO_FOLD, n_repeats=SO_LAN, random_state=HAT_GIONG)
        for ten in TEN_MO_HINH:
            print(f"[{bai}] {ten} ...", flush=True)
            est = tao_bo_tinh_chinh(ten, nhi_phan)
            kq = cross_validate(est, X, y, cv=cv, scoring=CHAM, n_jobs=-1,
                                return_estimator=True)
            for i in range(SO_FOLD * SO_LAN):
                e = kq["estimator"][i]
                tham_so = str(getattr(e, "best_params_", ""))
                dong.append({"bai_toan": bai, "mo_hinh": ten,
                             "lan": i // SO_FOLD + 1, "fold": i % SO_FOLD + 1,
                             "accuracy": kq["test_accuracy"][i],
                             "f1_macro": kq["test_f1_macro"][i],
                             "tham_so": tham_so})
    diem = pd.DataFrame(dong)
    diem.to_csv(KET_QUA / "baseline_diem.csv", index=False)

    tom_tat = (diem.groupby(["bai_toan", "mo_hinh"])[["accuracy", "f1_macro"]]
               .agg(["mean", "std"]).round(4))
    tom_tat.columns = ["accuracy_tb", "accuracy_std", "f1_macro_tb", "f1_macro_std"]
    tom_tat = tom_tat.reset_index()
    tom_tat["so_lan_do"] = SO_FOLD * SO_LAN
    tom_tat.to_csv(KET_QUA / "baseline_tom_tat.csv", index=False)

    kiem_dinh_ghep_cap(diem).to_csv(KET_QUA / "baseline_wilcoxon.csv", index=False)
    return diem, tom_tat


def kiem_dinh_ghep_cap(diem):
    """Wilcoxon tren diem cua cung fold, theo do do chinh cua tung bai.

    Luu y khi viet bao cao: 50 lan do khong doc lap hoan toan (cac lan lap dung
    chung du lieu), nen p-value hoi lac quan; nen noi ro dieu nay.
    """
    hang = []
    for bai, do_do in DO_DO_CHINH.items():
        d = diem[diem.bai_toan == bai]
        for a, b in itertools.combinations(TEN_MO_HINH, 2):
            xa = d[d.mo_hinh == a].sort_values(["lan", "fold"])[do_do].to_numpy()
            xb = d[d.mo_hinh == b].sort_values(["lan", "fold"])[do_do].to_numpy()
            try:
                p = wilcoxon(xa, xb).pvalue
            except ValueError:  # hai day giong het nhau
                p = np.nan
            hang.append({"bai_toan": bai, "do_do": do_do, "mo_hinh_a": a, "mo_hinh_b": b,
                         "chenh_lech_tb(a-b)": round(float((xa - xb).mean()), 4),
                         "p_wilcoxon": p})
    return pd.DataFrame(hang)


def luu_mo_hinh_cho_app():
    """Huan luyen tung baseline tren 80% du lieu (co tinh chinh) va luu cho man hinh 2.

    Diem tren 20% con lai chi de THAM KHAO, khong dung de chon tham so.
    """
    THU_MUC_APP.mkdir(parents=True, exist_ok=True)
    for bai, nhi_phan in BAI_TOAN.items():
        X, y = nap_X_y(nhi_phan)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=HAT_GIONG)
        for ten in TEN_MO_HINH:
            est = tao_bo_tinh_chinh(ten, nhi_phan).fit(X_tr, y_tr)
            mo_hinh = getattr(est, "best_estimator_", est)
            duong_dan = THU_MUC_APP / f"baseline_{bai}_{ten}.joblib"
            joblib.dump(mo_hinh, duong_dan)
            print(f"Da luu {duong_dan}  (diem tren tap kiem tra: "
                  f"{accuracy_score(y_te, mo_hinh.predict(X_te)):.3f} accuracy)")


if __name__ == "__main__":
    _, tom_tat = chay_baseline()
    print("\n", tom_tat.to_string(index=False))
    if "--luu" in sys.argv:
        luu_mo_hinh_cho_app()
