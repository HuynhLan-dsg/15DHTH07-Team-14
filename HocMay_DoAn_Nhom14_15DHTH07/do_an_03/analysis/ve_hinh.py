"""
analysis/ve_hinh.py
Nguoi phu trach: Doan Duong Gia

Sinh MOI hinh va bang cua bao cao TU results/ (khong tinh lai thi nghiem).

Chay (tu thu muc goc du an):
    python -m analysis.ve_hinh

Dau vao (results/):
    baseline_tom_tat.csv   do experiments/baseline_experiment.py ghi        -> co san
    quet_k.csv             do Tien ghi (quet so chieu k cua PCA + cay)     -> NEU CO thi ve them
        cot can co: k, accuracy_tb, accuracy_std   (tuy chon: bai_toan = "nhi_phan")

Dau ra:
    results/hinh/so_sanh_baseline.png   cot + thanh sai so, 2 bai toan
    results/hinh/duong_cong_k.png       do chinh xac theo k, kem day +- std (neu co quet_k.csv)
    results/bang_danh_doi.csv           bang danh doi do chinh xac - kha nang giai thich
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ve ra file, khong mo cua so
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.pyplot as plt
import pandas as pd

KET_QUA = Path("results")
HINH = KET_QUA / "hinh"

TEN_MO_HINH = {
    "doan_pho_bien": "Đoán lớp phổ biến",
    "cay_sklearn": "Cây quyết định\n(sklearn)",
    "logistic": "Hồi quy logistic",
}
# Khong dung rieng mau de phan biet: moi mo hinh co kieu van (hatch) rieng + nhan so tren cot
KIEU = {"doan_pho_bien": ("#9aa0a6", "//"), "cay_sklearn": ("#1f6fb2", ".."),
        "logistic": ("#c2570c", "xx")}
BAI_TOAN = {
    "nhi_phan": ("accuracy", "Độ chính xác (accuracy, %)", "Bài nhị phân (có bệnh / không bệnh)"),
    "5_muc": ("f1_macro", "F1 vĩ mô (macro-F1, %)", "Bài 5 mức bệnh (0 đến 4)"),
}

# THUOC DO KHA NANG GIAI THICH (nhom can chot va ghi vao bao cao):
# "so dac trung goc phai doc de hieu MOT buoc quyet dinh"
SO_DAC_TRUNG_GIAI_THICH = {
    "doan_pho_bien": 0,  # khong dung dac trung nao
    "cay_sklearn": 1,    # moi nut chi xet 1 dac trung goc
    "logistic": 13,      # moi du doan cong gop he so cua ca 13 dac trung goc
    "pca_cay": 13,       # moi nut xet 1 thanh phan chinh = to hop cua ca 13 dac trung goc
}


def _pc(x):
    return f"{x * 100:.1f}".replace(".", ",")


def ve_so_sanh_baseline(tt):
    fig, truc = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for ax, (bai, (do_do, nhan_y, tieu_de)) in zip(truc, BAI_TOAN.items()):
        d = tt[tt.bai_toan == bai].set_index("mo_hinh").loc[list(TEN_MO_HINH)]
        tb, sd = d[f"{do_do}_tb"] * 100, d[f"{do_do}_std"] * 100
        for i, ten in enumerate(TEN_MO_HINH):
            mau, hatch = KIEU[ten]
            ax.bar(i, tb[ten], yerr=sd[ten], capsize=6, color=mau, hatch=hatch,
                   edgecolor="black", linewidth=0.8)
            ax.text(i, tb[ten] + sd[ten] + 1.5, f"{_pc(tb[ten] / 100)} ± {_pc(sd[ten] / 100)}",
                    ha="center", fontsize=9)
        ax.set_xticks(range(len(TEN_MO_HINH)), list(TEN_MO_HINH.values()), fontsize=9)
        ax.set_ylabel(nhan_y)
        ax.set_xlabel("Mô hình đối chiếu")
        ax.set_ylim(0, 100)
        ax.set_title(tieu_de, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    n = int(tt["so_lan_do"].iloc[0])
    fig.suptitle(f"So sánh ba mô hình đối chiếu (trung bình ± độ lệch chuẩn, {n} lần đo)",
                 fontsize=12)
    duong_dan = HINH / "so_sanh_baseline.png"
    fig.savefig(duong_dan, dpi=160)
    plt.close(fig)
    return duong_dan


def doc_quet_k():
    f = KET_QUA / "quet_k.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    if "bai_toan" in d.columns:
        d = d[d.bai_toan == "nhi_phan"]
    thieu = {"k", "accuracy_tb", "accuracy_std"} - set(d.columns)
    if thieu:
        print(f"[bo qua] quet_k.csv thieu cot: {sorted(thieu)}")
        return None
    return d.sort_values("k")


def ve_duong_cong_k(tt, qk):
    goc = tt[(tt.bai_toan == "nhi_phan") & (tt.mo_hinh == "cay_sklearn")].iloc[0]
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    tb, sd = qk.accuracy_tb * 100, qk.accuracy_std * 100
    ax.plot(qk.k, tb, marker="o", color="#1f6fb2", label="Cây trên PCA(k) (trung bình)")
    ax.fill_between(qk.k, tb - sd, tb + sd, color="#1f6fb2", alpha=0.2, label="± 1 độ lệch chuẩn")
    ax.axhline(goc.accuracy_tb * 100, color="#c2570c", linestyle="--",
               label="Cây trên 13 đặc trưng gốc (sklearn)")
    ax.set_xlabel("Số chiều giữ lại k (số thành phần chính)")
    ax.set_ylabel("Độ chính xác (accuracy, %)")
    ax.set_title("Độ chính xác của cây quyết định theo số chiều k (bài nhị phân)")
    ax.set_xticks(list(qk.k))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    duong_dan = HINH / "duong_cong_k.png"
    fig.savefig(duong_dan, dpi=160)
    plt.close(fig)
    return duong_dan


def bang_danh_doi(tt, qk):
    """Bang danh doi: do chinh xac (bai nhi phan) va kha nang giai thich."""
    d = tt[tt.bai_toan == "nhi_phan"].set_index("mo_hinh")
    hang = [{"mo_hinh": TEN_MO_HINH[m].replace("\n", " "),
             "accuracy_%": f"{_pc(d.loc[m, 'accuracy_tb'])} ± {_pc(d.loc[m, 'accuracy_std'])}",
             "so_dac_trung_goc_can_doc": SO_DAC_TRUNG_GIAI_THICH[m]}
            for m in TEN_MO_HINH]
    if qk is not None:
        t = qk.loc[qk.accuracy_tb.idxmax()]
        hang.append({"mo_hinh": f"PCA (k = {int(t.k)}) + cây quyết định",
                     "accuracy_%": f"{_pc(t.accuracy_tb)} ± {_pc(t.accuracy_std)}",
                     "so_dac_trung_goc_can_doc": SO_DAC_TRUNG_GIAI_THICH["pca_cay"]})
    bang = pd.DataFrame(hang)
    bang.to_csv(KET_QUA / "bang_danh_doi.csv", index=False, encoding="utf-8-sig")
    return bang

def ve_phan_bo_nhan():
    """
    Ve bieu do phan bo 5 nhan benh tim (0-4).
    Doc truc tiep du lieu goc Cleveland.
    Khong huan luyen mo hinh.
    """

    duong_dan = Path("data/raw/processed.cleveland.data")

    ten_cot = [
        "age", "sex", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal", "num"
    ]

    df = pd.read_csv(
        duong_dan,
        header=None,
        names=ten_cot,
        na_values="?"
    )

    # Dem so mau cua tung nhan 0-4
    phan_bo = (
        pd.to_numeric(df["num"], errors="coerce")
        .value_counts()
        .reindex(range(5), fill_value=0)
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    cot = ax.bar(
        phan_bo.index.astype(str),
        phan_bo.values,
        color=["#2e86c1", "#48c9b0", "#f5b041",
               "#af7ac5", "#ec7063"],
        edgecolor="black",
        linewidth=0.7
    )

    # Hien thi so mau tren moi cot
    for thanh in cot:
        chieu_cao = thanh.get_height()

        ax.annotate(
            f"{int(chieu_cao)}",
            xy=(
                thanh.get_x() + thanh.get_width() / 2,
                chieu_cao
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=11,
            fontweight="bold"
        )

    ax.set_title(
        "Phân bố nhãn bệnh tim trong bộ dữ liệu Cleveland",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_xlabel("Nhãn bệnh (num)")
    ax.set_ylabel("Số lượng mẫu")

    ax.set_ylim(0, max(phan_bo.values) * 1.15)
    ax.grid(axis="y", alpha=0.25)

    duong_dan_hinh = HINH / "phan_bo_nhan.png"

    fig.tight_layout()

    fig.savefig(
        duong_dan_hinh,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Đã vẽ:", duong_dan_hinh)
    print("Phân bố nhãn:")
    print(phan_bo.to_string())

    return duong_dan_hinh
def main():
    HINH.mkdir(parents=True, exist_ok=True)
    # Ve phan bo nhan phuc vu chuong 3
    ve_phan_bo_nhan()
    tt = pd.read_csv(KET_QUA / "baseline_tom_tat.csv")
    qk = doc_quet_k()
    print("Đã vẽ:", ve_so_sanh_baseline(tt))
    if qk is not None:
        print("Đã vẽ:", ve_duong_cong_k(tt, qk))
    else:
        print("[chưa có] results/quet_k.csv của Tiến, bỏ qua đường cong theo k")
    print("\n", bang_danh_doi(tt, qk).to_string(index=False))


if __name__ == "__main__":
    main()
