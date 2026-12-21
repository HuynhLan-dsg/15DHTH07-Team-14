# Nhật ký cài đặt kỹ thuật (V2) – HR-02: MuJoCo Playground

- **Đề tài:** HR-02, MuJoCo Playground: bộ môi trường tăng tốc GPU của DeepMind
- **Repo:** https://github.com/google-deepmind/mujoco_playground
- **Bài báo đối chiếu:** MuJoCo Playground, Zakka và cộng sự, 2025, arXiv:2502.08844
- **Môi trường chạy chính:** Google Colab (Linux, GPU NVIDIA T4)


## 1. Thông số máy

### 1.1 Máy chạy chính: Google Colab 

| Hạng mục | Giá trị |
|---|---|
| Hệ điều hành / kernel | Linux 6.6.122+ x86_64 |
| CPU | Intel Xeon @ 2.00GHz, 2 CPU logic|
| RAM | 	12 GiB, không có swap |
| GPU |Tesla T4, VRAM 15360 MiB|
| Driver / CUDA | 580.82.07 / CUDA 13.0 |
| Python hệ thống của Colab | 3.13.15 |

## 2. Phiên bản phần mềm 
### 2.1 Môi trường của repo (venv do uv tạo, dùng để chạy playground)
| Gói | Phiên bản |
|---|---|
| Python (venv) | 3.12 |
| jax | 0.6.2 |
| jaxlib | 0.6.2 |
| jax backend | gpu |
| flax | 0.11.2 |
| brax | 0.14.2 |
| mujoco | 3.6.0 |
| mujoco-mjx | 3.6.0 |
| numpy | 2.4.0 |
| playground | 0.2.0 |

### 2.2 Python hệ thống của Colab (không dùng để chạy playground)

Gói	Phiên bản
Python	3.13.15
jax	0.11.2
jaxlib	0.11.2
flax	0.11.2
numpy	2.5.3
brax, mujoco, mujoco-mjx, playground	không có (Package(s) not found)
---

## 3. Các lệnh đã chạy trên Colab (theo thứ tự)

Nguồn lệnh: README của repo, mục Installation → From Source.

| Ô | Lệnh |
|---|---|---|---|
| 1 | !date; uname -a; lscpu ...; free -h; nvidia-smi; python3 --version |
| 2 | !git clone https://github.com/google-deepmind/mujoco_playground.git |
| 3 | %cd mujoco_playground | 
| 4 | !pip -q install uv | 
| 5 | !uv venv --python 3.12 | 
| 6 | !uv pip install -U "jax[cuda12]" --index-url https://pypi.org/simple | 
| 7 | !uv --no-config sync --all-extras |
| 8a | !uv --no-config run python -c "import jax; print(jax.__version__, jax.default_backend(), jax.devices())" | 
| 8b | !uv --no-config run python -c "import mujoco_playground; print('Success')" | 
| 8c | !uv --no!uv --no-config run python -c "from mujoco_playground import locomotion; locomotion.load('G1JoystickFlatTerrain', config_overrides={'impl':'jax'}); print('load OK')" | 
| 9 | !uv pip list \| grep -Ei "^(jax\|jaxlib\|flax\|brax\|mujoco\|mujoco-mjx\|numpy\|playground) "|

Ghi chú: lệnh `git clone` dùng link HTTPS thay cho `git@github.com:...` của README, vì link SSH cần khóa SSH gắn với tài khoản GitHub, còn HTTPS tải cùng một kho mã mà không cần khóa.

---

## 4. Lỗi phát sinh và cách xử lý

### 4.1 `locomotion.load('G1JoystickFlatTerrain')`: `'int' has no attribute 'WARP'`

- **Lệnh gây lỗi:** `uv --no-config run python -c "from mujoco_playground import locomotion; locomotion.load('G1JoystickFlatTerrain')"` (bước 7 của README, phần Note).
- **Thông báo lỗi:**
  `AttributeError: type object 'int' has no attribute 'WARP'`, trong `mujoco/mjx/_src/io.py`, dòng `graph_mode = graph_mode or getattr(mjxw.types.GraphMode, 'WARP')`.
- **Nguyên nhân (giả định, chưa xác nhận bằng cách đọc mã):** lệnh không chỉ định `impl`, nên `mjx.put_model` đi vào nhánh MuJoCo Warp, mà gói Warp trong môi trường vừa cài không dùng được. Log huấn luyện có dòng `Environment Config Overrides: {'impl': 'jax'}`, tức là script huấn luyện tự ép `impl` về `jax`.
- **Cách xử lý:** thêm `config_overrides={'impl':'jax'}` vào lệnh `load`.
- **Kết quả:** ⟨`load OK`⟩
- **Ghi chú:** tài nguyên Menagerie đã tải thành công (dòng `Successfully downloaded mujoco_menagerie`) trước khi lỗi này xuất hiện.
