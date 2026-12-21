# BÀI TẬP NHÓM HỌC MÁY – NHÓM 14 (LỚP 15DHTH07)

* **Học kỳ:** Học kỳ 1, năm học 2026–2027 (Khoa CNTT – Trường Đại học Công Thương TP.HCM)
* **Đề tài:** **N08** – Nhận dạng chữ số viết tay từ ảnh $8 \times 8$ điểm ảnh (`optdigits`)
* **Thông số dữ liệu:** $5.620$ mẫu $\times$ $64$ đặc trưng (cường độ điểm ảnh $0\text{--}16$), phân thành $10$ lớp (chữ số $0\text{--}9$).
* **Câu hỏi nghiên cứu trọng tâm:** Đánh giá khả năng tự tách 10 chữ số của các thuật toán gom cụm và phân tích chuyên sâu hiện tượng **chữ số 4 và chữ số 9 có bị gộp làm một cụm không**, giải thích nguyên nhân dựa trên cấu trúc không gian của các điểm ảnh cạnh nhau.

---

## 1. Phân công tệp và thư mục làm việc

Mỗi thành viên chỉ thao tác trên các tệp mã nguồn, thư mục xuất kết quả và bản thảo được phân công dưới đây để tránh xung đột dữ liệu:

| Thành viên | Vai trò | Tệp mã nguồn (`ma_nguon/`) | Thư mục lưu kết quả (`Ket_qua_hinh_anh/`) | Bản thảo & Hồ sơ |
| :--- | :--- | :--- | :--- | :--- |
| **Huỳnh Văn Lân** | Nhóm trưởng<br>*(Gom cụm, Nghiên cứu riêng & Tổ chức)* | • `config.py`<br>• `03_gom_cum_va_nghien_cuu.ipynb`<br>• `main_chay_toan_bo.py` | • `hinh_phan_B_gomcum/`<br>• `ban_so_lieu/` | • `baocao_nhap/Phan_B_GomCum_Va_E.docx`<br>• `phan_cong.xlsx`, `bien_ban_hop.pdf`<br>• `README.md`, `requirements.txt` |
| **Thành viên 2** | Thành viên<br>*(Phần A: Thu thập & Trực quan hóa)* | • `01_thu_thap_va_eda.ipynb` | • `hinh_phan_A/`<br>• `ban_so_lieu/` | • `baocao_nhap/Phan_A.docx` |
| **Thành viên 3** | Thành viên<br>*(Phần B: Phân lớp, Phần C & Biên tập)* | • `02_phan_lop.ipynb` | • `hinh_phan_B_phanlop/`<br>• `ban_so_lieu/` | • `baocao_nhap/Phan_B_PhanLop_Va_C.docx`<br>• Biên tập `baocao.pdf` (15–20 trang) |

---

## 2. Quy ước viết code bắt buộc

1. **Sử dụng cấu hình chung (`config.py`):** Tại cell đầu tiên của mỗi file `.ipynb` trong `ma_nguon/`, luôn khai báo:
   ```python
   import config
   from sklearn.datasets import fetch_openml

   d = fetch_openml(config.DATASET_NAME, version=config.DATASET_VERSION, as_frame=True, parser="auto")
   X, y = d.data, d.target
   ```
2. **Hạt giống ngẫu nhiên:** Mọi thuật toán có yếu tố ngẫu nhiên (`train_test_split`, `StratifiedKFold`, `KMeans`, `RandomForestClassifier`, v.v.) bắt buộc truyền `random_state=config.RANDOM_STATE` ($= 42$).
3. **Không dùng đường dẫn cứng:** Không gõ đường dẫn tuyệt đối (như `F:\HocMay\...`). Sử dụng hàm `config.save_figure(fig, "ten_hinh.png", part=...)` và `config.save_table(df, "ten_bang.csv")` để lưu kết quả tự động.

---

## 3. Hướng dẫn cài đặt môi trường & chạy thử

```bash
# 1. Cài đặt các thư viện cần thiết
pip install -r requirements.txt

# 2. Chạy toàn bộ pipeline kiểm thử (trước khi đóng gói nộp bài)
python ma_nguon/main_chay_toan_bo.py
```

---

## 4. Checklist đóng gói nộp bài (`HocMay_BTN_Nhom14_15DHTH07.zip`)

Trước khi nén nộp bài trên hệ thống, kiểm tra đủ 4 thành phần bắt buộc (xóa thư mục nháp `baocao_nhap/`):
- [ ] `baocao.pdf` (đầy đủ 5 phần A–E, dài 15–20 trang, đánh số bảng/hình đầy đủ)
- [ ] `ma_nguon/` (chứa các file code sạch chạy lại được từ đầu kèm `requirements.txt`)
- [ ] `bien_ban_hop.pdf` (biên bản các buổi họp nhóm)
- [ ] `phan_cong.xlsx` (bảng phân công công việc và tiến độ hoàn thành)
- [ ] *Lưu ý cá nhân:* Mỗi thành viên tự nộp riêng **Phiếu đánh giá chéo** theo quy định.