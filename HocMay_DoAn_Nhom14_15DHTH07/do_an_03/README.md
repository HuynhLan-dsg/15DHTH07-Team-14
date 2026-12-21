# DA03 - Trái Tim Kể Chuyện

## Học máy hỗ trợ phân loại bệnh tim bằng PCA và Decision Tree

> Đồ án học máy sử dụng bộ dữ liệu UCI Heart Disease (Cleveland), PCA tự hiện thực bằng NumPy/SVD và Decision Tree tự viết. **Chỉ phục vụ học tập, không phải công cụ chẩn đoán y khoa.**

## 1. Thành viên nhóm

| STT | Thành viên | Phân công |
|---|---|---|
| 1 | Huỳnh Văn Lân | Data Audit, EDA, tiền xử lý, PCA, API dữ liệu/PCA, README |
| 2 | Phạm Lương Minh Tiến | Decision Tree, thực nghiệm, API huấn luyện/dự đoán |
| 3 | Đoàn Dương Gia | Baseline, trực quan hóa, frontend, kiểm thử |

## 2. Mục tiêu

- Tự hiện thực PCA bằng NumPy/SVD và Decision Tree theo Gini Index.
- Khảo sát tác động của PCA đến hiệu quả phân loại của Decision Tree.
- Đối chiếu với các baseline scikit-learn.
- Xây dựng ứng dụng FastAPI với 6 màn hình tương tác.

## 3. Dữ liệu

- Nguồn: [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease).
- File: `data/raw/processed.cleveland.data`.
- 303 bản ghi, 13 thuộc tính đầu vào và nhãn `num`; dữ liệu gốc có 6 ô khuyết theo kiểm kê của nhóm.
- Nhãn `0`: không có bệnh theo dữ liệu; nhãn `1`–`4`: có bệnh theo nhãn dữ liệu. **Không diễn giải 1–4 thành các giai đoạn lâm sàng được công nhận.**
- Bài toán chính: phân loại 5 nhãn; baseline còn đánh giá bài toán nhị phân (`num > 0`).

### Các thuộc tính đầu vào

`age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`.

Các biến hạng mục `cp`, `restecg`, `slope`, `thal` được One-Hot Encoding để không coi mã hạng mục là số liên tục. Dữ liệu của nhóm sau mã hóa có 22 đặc trưng đầu vào (23 cột nếu tính cả `num`).

## 4. Cấu trúc dự án (các tệp chính)

```text
do_an_03/
├── analysis/
│   ├── 01_eda.ipynb
│   └── ve_hinh.py
├── app/
│   ├── main.py
│   ├── api/
│   │   ├── du_lieu.py
│   │   ├── giam_chieu.py
│   │   ├── du_doan.py
│   │   ├── huan_luyen.py
│   │   └── cay_quyet_dinh.py
│   ├── templates/index.html
│   └── statics/
│       ├── css/style.css
│       └── js/app.js
├── data/
│   ├── raw/processed.cleveland.data
│   ├── nap.py
│   └── tien_xu_ly.py
├── models/
│   ├── giam_chieu.py
│   ├── decision_tree.py
│   └── baseline.py
├── experiments/
│   ├── pca_experiment.py
│   ├── decision_tree_experiment.py
│   ├── compare_model.py
│   ├── cross_validation.py
│   └── baseline_experiment.py
├── tests/
│   ├── test_pca.py
│   ├── test_pca_khop_sklearn.py
│   └── test_decision_tree.py
├── results/
├── requirements.txt
└── README.md
```

> Một số nhánh có thêm `tune_decision_tree.py`, `tune_pca_decision_tree.py`, `extract_rules.py` và CSV kết quả. Kiểm tra `git status` để biết các tệp nào còn trong phiên bản hiện tại sau rollback.

## 5. Cài đặt và chạy

```powershell
git clone https://github.com/HuynhLan-dsg/do_an_03
cd do_an_03
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

- Giao diện: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- Swagger: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Dừng server: `Ctrl + C`.

## 6. Tiền xử lý

Trong `data/tien_xu_ly.py`:

1. Đọc dữ liệu Cleveland, chuyển `?` thành `NaN`, chuyển các cột sang số.
2. Xử lý ô khuyết.
3. One-Hot Encoding `cp`, `restecg`, `slope`, `thal`.
4. Tách `X`, `y`; chia Train/Test 80/20 có phân tầng.
5. Chuẩn hóa bằng `StandardScaler`.

Kích thước đã ghi nhận: `X_train=(242,22)`, `X_test=(61,22)`, `y_train=(242,)`, `y_test=(61,)`.

**Giới hạn phương pháp:** Nếu phiên bản hiện tại điền Median trên toàn bộ dữ liệu trước khi chia Train/Test, vẫn có nguy cơ data leakage. Không khẳng định đã loại bỏ rò rỉ nếu nhóm đã rollback phần sửa này. Với báo cáo đánh giá nghiêm ngặt, các bước học thống kê (imputer, encoder, scaler, PCA) phải được fit trên Train hoặc Train của từng fold.

## 7. PCA tự hiện thực

- File: `models/giam_chieu.py`.
- Dùng `numpy.linalg.svd()` để tìm các thành phần chính, tính explained variance ratio và cumulative variance.
- Kiểm thử đối chiếu scikit-learn: `python -m tests.test_pca_khop_sklearn`.

### Thí nghiệm sau One-Hot Encoding

```powershell
python -m experiments.pca_experiment
```

| k | Phương sai tích lũy |
|---:|---:|
| 2 | 29,88% |
| 5 | 52,03% |
| 10 | 77,78% |
| 12 | 85,25% |
| 15 | 94,35% |
| **16** | **96,61%** |
| 18 | 100,00% |
| 22 | 100,00% |

**k = 16** là số thành phần đầu tiên đạt ít nhất 95% phương sai trong lần thí nghiệm được ghi nhận; đây **không mặc nhiên là k tối ưu về F1/Accuracy**.

![Biểu đồ phương sai tích lũy](results/pca_cumulative_variance.png)

## 8. Decision Tree tự viết

- File: `models/decision_tree.py`.
- Các thành phần: Gini Index, weighted Gini, best split, xây cây đệ quy, dự đoán nhãn.
- Giới hạn độ sâu (`max_depth`) và số mẫu tối thiểu để chia (`min_samples_split`) nhằm kiểm soát độ phức tạp.
- Có thể giải thích đường đi dự đoán và xuất luật `NẾU ... THÌ ...` từ các nút lá nếu các hàm này có trong phiên bản đang dùng.
- Các ngưỡng của cây trên dữ liệu đã chuẩn hóa không phải ngưỡng lâm sàng gốc.

```powershell
python -m tests.test_decision_tree
python -m experiments.decision_tree_experiment
```

## 9. Baseline và thực nghiệm

Baseline trong `models/baseline.py` gồm:

- DummyClassifier (đoán lớp phổ biến).
- DecisionTreeClassifier của scikit-learn.
- LogisticRegression của scikit-learn.

`experiments/baseline_experiment.py` sử dụng RepeatedStratifiedKFold (5 fold × 10 lần lặp), GridSearchCV bên trong để chọn tham số, đánh giá Accuracy và Macro-F1 cho cả bài toán nhị phân và 5 nhãn. Pipeline baseline chứa bước điền khuyết, mã hóa và chuẩn hóa theo từng fold.

```powershell
python -m experiments.baseline_experiment
python -m experiments.compare_model
python -m experiments.cross_validation
```

Các tệp kết quả baseline (nếu đã chạy):

- `results/baseline_diem.csv`
- `results/baseline_tom_tat.csv`
- `results/baseline_wilcoxon.csv`

### Kết quả so sánh đã ghi nhận ở phiên bản One-Hot ban đầu

| Mô hình | Accuracy | F1 Weighted |
|---|---:|---:|
| PCA + Decision Tree | 59,02% | 59,51% |
| Logistic Regression | 57,38% | 55,27% |
| Decision Tree tự viết | 50,82% | 48,56% |
| Decision Tree scikit-learn | 49,18% | 47,23% |

> Đây là **kết quả lịch sử** trước lần chỉnh pipeline để hạn chế Data Leakage, không phải khẳng định kết quả của commit hiện tại. Không trộn bảng này với kết quả tuning/hold-out mới hoặc kết quả 50 lượt CV baseline. Hãy chạy lại các script trên đúng commit chuẩn bị nộp để chốt bảng chính thức.

### Kết quả tuning sau khi hạn chế Data Leakage (tham khảo nếu giữ nhánh này)

| Mô hình | Cấu hình được chọn bằng CV trên Train | Accuracy Test | F1 Weighted Test |
|---|---|---:|---:|
| Decision Tree | `max_depth=6` | 47,54% | 47,38% |
| PCA + Decision Tree | `k=10`, `max_depth=6` | 57,38% | 56,94% |

Đây là kết quả trên **một tập Test cố định**, không phải trung bình 50 lần CV. Chỉ sử dụng làm kết quả chính thức nếu code và quy trình đánh giá tương ứng vẫn được giữ trong bản nộp.

## 10. FastAPI

| Phương thức | Endpoint | Chức năng |
|---|---|---|
| GET | `/du-lieu/thong-ke` | Thống kê dữ liệu gốc |
| GET | `/du-lieu/thong-ke-sau-xu-ly` | Thống kê sau xử lý |
| GET | `/du-lieu/phan-bo-benh` | Phân bố nhãn |
| GET | `/du-lieu/mau` | Mẫu dữ liệu |
| GET | `/pca/best-k` | k đầu tiên đạt ngưỡng phương sai |
| GET | `/pca/k/{k}` | Phương sai giữ lại với k |
| GET | `/train/train` | Huấn luyện cấu hình mặc định |
| POST | `/train/train-config` | Huấn luyện với siêu tham số |
| POST | `/predict/predict` | Dự đoán và giải thích đường đi cây |
| GET | `/tree/hai-cay` | JSON cấu trúc hai cây |
| GET | `/ket-qua` | Kết quả thực nghiệm cho Web |

### Ví dụ dự đoán

```json
{
  "age": 60,
  "sex": 1,
  "cp": 4,
  "trestbps": 130,
  "chol": 206,
  "fbs": 0,
  "restecg": 2,
  "thalach": 132,
  "exang": 1,
  "oldpeak": 2.4,
  "slope": 2,
  "ca": 2,
  "thal": 7
}
```

Phản hồi có `prediction`, `message` và (ở phiên bản API giải thích) `rules`. Nhãn trả về phụ thuộc mô hình đang chạy; không cố định theo ví dụ.

## 11. Giao diện Web: 6 màn hình

1. **Tổng quan:** thống kê, phân bố nhãn, dữ liệu mẫu và quy trình.
2. **Thử mô hình:** form 13 chỉ số, dự đoán và giải thích luật.
3. **Huấn luyện:** chọn độ sâu, số mẫu tối thiểu, bật/tắt PCA; hiển thị Accuracy, F1 và ma trận nhầm lẫn.
4. **Giảm chiều:** thanh trượt k, phương sai tích lũy, k đạt ngưỡng 95% và biểu đồ.
5. **So sánh:** baseline nhị phân/5 mức, biểu đồ, bảng kết quả và xuất CSV.
6. **Hai cây:** trực quan hóa cây trên đặc trưng đã mã hóa và cây sau PCA.

Các kết quả phân loại chỉ có ý nghĩa nghiên cứu. Các nhãn 1–4 không phải giai đoạn bệnh tim theo tiêu chuẩn y khoa.

## 12. Kiểm thử trước khi nộp

- [x] Cài thư viện và chạy `uvicorn` không lỗi.
- [x] Chạy các bài kiểm thử PCA, Decision Tree.
- [x] Xác nhận API dự đoán trả HTTP 200 và các trường JSON cần thiết.
- [x] Xác nhận API huấn luyện với PCA bật/tắt trả ma trận nhầm lẫn.
- [x] Kéo thanh trượt PCA và kiểm tra biểu đồ.
- [x] Kiểm tra bảng so sánh, xuất CSV và hai cây.
- [x] Chạy lại thí nghiệm trên đúng commit cuối và cập nhật các số liệu.
- [x] Không commit `.venv`, bí mật cấu hình hay tệp tạm.

## 13. Quy tắc làm việc nhóm và Git

Trao đổi trước khi thay đổi `data/tien_xu_ly.py` hoặc `models/giam_chieu.py` vì nhiều module phụ thuộc vào chúng.

```powershell
git status
git pull
git add .
git commit -m "docs: update DA03 README"
git push
```

## 14. Tiến độ và hạn chế

- [x] Data Audit, EDA và tiền xử lý One-Hot.
- [x] PCA và Decision Tree tự viết.
- [x] Baseline và các thí nghiệm so sánh.
- [x] FastAPI và 6 màn hình Web.
- [x] Kiểm thử lại toàn bộ trên commit cuối cùng.
- [x] Chốt số liệu báo cáo theo đúng phiên bản code.
- [x] Hoàn thiện báo cáo và slide bảo vệ.

**Hạn chế:** Dataset nhỏ, mất cân bằng lớp; mô hình 5 nhãn còn yếu ở các lớp ít mẫu. Nếu dùng pipeline điền khuyết trước khi chia dữ liệu, cần ghi rõ nguy cơ Data Leakage. Kết quả trên một lần chia Train/Test không đủ để khẳng định PCA luôn cải thiện hiệu năng.

---

**Nhóm DA03 | Trái Tim Kể Chuyện**
