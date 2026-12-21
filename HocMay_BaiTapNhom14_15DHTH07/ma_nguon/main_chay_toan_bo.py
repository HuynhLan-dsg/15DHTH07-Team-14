import subprocess
import sys
from pathlib import Path

MA_NGUON_DIR = Path(__file__).resolve().parent
notebooks = [
    "01_thu_thap_va_eda.ipynb",
    "02_phan_lop.ipynb",
    "03_gom_cum_va_nghien_cuu.ipynb",
]

for nb in notebooks:
    nb_path = MA_NGUON_DIR / nb
    print(f"=== Đang chạy: {nb} ===")
    subprocess.run(
        [
            sys.executable, "-m", "jupyter", "nbconvert",
            "--to", "notebook", "--execute", "--inplace",
            str(nb_path),
        ],
        check=True,
    )
print("=== HOÀN TẤT CHẠY TOÀN BỘ MÃ NGUỒN NHÓM 14 ===")