import os
from pathlib import Path

# ==============================================================================
# 1. CẤU HÌNH TÁI LẬP KẾT QUẢ & DỮ LIỆU (BẮT BUỘC THEO ĐỀ BÀI)
# ==============================================================================
RANDOM_STATE = 42
DATASET_NAME = "optdigits"
DATASET_VERSION = 1

# ==============================================================================
# 2. ĐƯỜNG DẪN TƯƠNG ĐỐI TỰ ĐỘNG NHẬN DIỆN THƯ MỤC GỐC DỰ ÁN
# ==============================================================================
# File config.py nằm trong thư mục `ma_nguon/`, nên thư mục gốc dự án là cấp cha (.parent.parent)
BASE_DIR = Path(__file__).resolve().parent.parent

KET_QUA_DIR = BASE_DIR / "Ket_qua_hinh_anh"
HINH_PHAN_A_DIR = KET_QUA_DIR / "hinh_phan_A"
HINH_PHAN_B_PHANLOP_DIR = KET_QUA_DIR / "hinh_phan_B_phanlop"
HINH_PHAN_B_GOMCUM_DIR = KET_QUA_DIR / "hinh_phan_B_gomcum"
BANG_SO_LIEU_DIR = KET_QUA_DIR / "ban_so_lieu"

# Tự động tạo thư mục nếu chưa tồn tại (đảm bảo chạy mượt trên máy khác)
for directory in [
    HINH_PHAN_A_DIR,
    HINH_PHAN_B_PHANLOP_DIR,
    HINH_PHAN_B_GOMCUM_DIR,
    BANG_SO_LIEU_DIR,
]:
    os.makedirs(directory, exist_ok=True)


# ==============================================================================
# 3. HÀM TIỆN ÍCH LƯU BIỂU ĐỒ & BẢNG SỐ LIỆU CHUẨN BÁO CÁO
# ==============================================================================
def save_figure(fig, filename: str, part: str = "A", dpi: int = 300):
    """
    Lưu biểu đồ chất lượng cao vào đúng thư mục của từng thành viên.
    - part='A'       -> Ket_qua_hinh_anh/hinh_phan_A/
    - part='phanlop' -> Ket_qua_hinh_anh/hinh_phan_B_phanlop/
    - part='gomcum'  -> Ket_qua_hinh_anh/hinh_phan_B_gomcum/
    """
    folder_map = {
        "A": HINH_PHAN_A_DIR,
        "phanlop": HINH_PHAN_B_PHANLOP_DIR,
        "gomcum": HINH_PHAN_B_GOMCUM_DIR,
    }
    target_dir = folder_map.get(part, KET_QUA_DIR)
    filepath = target_dir / filename
    fig.savefig(filepath, dpi=dpi, bbox_inches="tight")
    print(f"[Đã lưu hình] {filepath.relative_to(BASE_DIR)}")


def save_table(df, filename: str, index: bool = True):
    """Lưu bảng thống kê / kết quả thực nghiệm (.csv) vào Ket_qua_hinh_anh/ban_so_lieu/"""
    filepath = BANG_SO_LIEU_DIR / filename
    df.to_csv(filepath, index=index, encoding="utf-8-sig")
    print(f"[Đã lưu bảng] {filepath.relative_to(BASE_DIR)}")