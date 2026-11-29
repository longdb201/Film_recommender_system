# MÔ TẢ HỆ THỐNG GỢI Ý PHIM

### Two-Pool Session-aware Hybrid Recommendation trên MovieLens 1M

> Tài liệu mô tả cấu trúc hệ thống, các thành phần và chức năng; riêng **dữ liệu** (mục 3), **thuật toán gợi ý** (mục 5–6) và **phương pháp đánh giá** (mục 7) được trình bày chi tiết đến mức công thức, thuật toán và quy trình.
>
> Nội dung được đối chiếu trực tiếp với mã nguồn (nhánh `feature/db`, 28/11/2026). Mọi tham số là giá trị mặc định trong [src/recommendation/config.py](src/recommendation/config.py); mỗi lần chạy pipeline lưu toàn bộ cấu hình vào `ml.pipeline_runs.parameters`.
>
> Tài liệu liên quan: [README.md](README.md) (cài đặt nhanh), [details.md](details.md) (lịch sử quyết định thiết kế, chức năng sản phẩm phiên bản 2.1).

---

## Mục lục

1. [Tổng quan](#1-tổng-quan)
2. [Kiến trúc tổng thể](#2-kiến-trúc-tổng-thể)
3. [Dữ liệu](#3-dữ-liệu)
4. [Các thành phần và chức năng](#4-các-thành-phần-và-chức-năng)
5. [Thuật toán gợi ý](#5-thuật-toán-gợi-ý)
6. [Luồng xử lý Offline – Online – Background](#6-luồng-xử-lý-offline--online--background)
7. [Phương pháp đánh giá](#7-phương-pháp-đánh-giá)
8. [Bảng tham số](#8-bảng-tham-số)
9. [Vận hành](#9-vận-hành)
10. [Tài liệu tham khảo](#10-tài-liệu-tham-khảo)

---

## 1. Tổng quan

### 1.1. Bài toán

Với mỗi người dùng, hệ thống trả về danh sách Top-N phim (mặc định N = 10) sao cho:

- **Cá nhân hóa** theo sở thích dài hạn rút ra từ lịch sử đánh giá.
- **Thích nghi trong phiên**: danh sách thay đổi ngay theo những gì người dùng vừa làm.
- **Chủ động khám phá**: luôn có phim thuộc thể loại người dùng chưa (hoặc ít) tiếp xúc, nhưng đã qua kiểm soát chất lượng.
- **Không huấn luyện lại sau mỗi tương tác**: cập nhật tăng dần, chi phí nặng được đẩy sang xử lý nền hoặc Offline.
- **Xử lý tình huống vận hành**: người dùng mới, phim mới, lượng lớn tương tác mới.
- **Có phiên bản và đo lường được**: mọi kết quả tính toán gắn với phiên bản dữ liệu/mô hình; các biến thể thuật toán so sánh được trên cùng một giao thức.

### 1.2. Dữ liệu

Dữ liệu nền là **MovieLens 1M**: 6.040 người dùng, 3.883 phim, 18 thể loại, 1.000.209 rating (thang 1–5, số nguyên) kèm thời điểm. Phim có tên (dạng `Matrix, The (1999)`), năm phát hành và danh sách thể loại; người dùng có giới tính, nhóm tuổi, nghề nghiệp, mã bưu chính.

Ngoài rating, ứng dụng ghi nhận thêm các tương tác ngầm định `VIEW`, `CLICK`, `LIKE`, `DISLIKE` và rating nửa sao (0,5–5,0). Một **Simulation System** riêng phát lại dữ liệu MovieLens được giữ lại để kiểm thử hệ thống như khi vận hành thật.

Mô tả chi tiết tập dữ liệu gốc, schema lưu trữ và công dụng của từng loại dữ liệu ở mục 3.

### 1.3. Ý tưởng của phương pháp

```text
     Sở thích dài hạn                              Khám phá
 (Collaborative Filtering: SVD/MF)        (thể loại + chất lượng + độ mới lạ)
              │                                         │
   Preference Pool (≤ 800 phim)              Exploration Pool (≤ 400 phim)
   ổn định, sinh Offline/nền                 sao chép vào từng phiên và
              │                              cập nhật tăng dần trong phiên
              └──────────────────┬──────────────────────┘
                                 │  + tối đa 5 phim mới (chưa có latent factor)
                                 ▼
      Score = α_t·S_P (sở thích) + β_t·S_S (phiên) + γ·S_E (khám phá)
      α_t giảm dần khi phiên dài ra; ≥ 2 suất khám phá bảo đảm trong Top-10
                                 ▼
                    Top-10 kèm thành phần điểm và lý do
```

### 1.4. Ba chế độ xử lý

| Khi nào | Cập nhật gì | Ở đâu | Chi phí đo được |
|---|---|---|---|
| Mỗi tương tác | Trạng thái phiên (EMA theo thể loại); nếu đủ điều kiện, thay ≤ 30 phim trong Exploration Pool của phiên | Online, trong transaction ghi tương tác | vài ms |
| Mỗi yêu cầu gợi ý | Tính điểm và xếp hạng ~1.200 ứng viên | Online | ~20 ms phía máy chủ khi bộ đệm đã nạp |
| Người dùng tích lũy đủ tương tác mới | Hồ sơ dài hạn, fold-in vector người dùng, sinh lại hai pool của **một** người dùng | Background (job `REFRESH_USER`) | ~110–150 ms/người dùng |
| Theo lịch / khi quản trị yêu cầu | Huấn luyện lại SVD, tính lại toàn bộ đặc trưng và pool → snapshot mới | Offline (`run_offline_pipeline` / job `RUN_PIPELINE`) | ~4–5 phút toàn bộ dữ liệu |

---

## 2. Kiến trúc tổng thể

### 2.1. Sơ đồ thành phần

```text
                               NGƯỜI DÙNG / QUẢN TRỊ VIÊN
                                          │
                                          ▼
                     ┌──────────────────────────────────────┐
                     │ Frontend: React 18 + Vite            │
                     │ (dev server proxy /api → :8000)      │
                     └──────────────────────────────────────┘
                                          │ HTTP/REST + JWT (Bearer)
                                          ▼
 ┌──────────────────────────────────────────────────────────────────────────┐
 │ Backend: FastAPI (src/main.py)                                           │
 │   api/routers ──► services ──► repositories ──► models (SQLAlchemy ORM)  │
 │                      │                                                   │
 │                      ▼                                                   │
 │   EngineCache: snapshot active (Catalog + mô hình MF) trong bộ nhớ       │
 │                      │                                                   │
 │                      ▼                                                   │
 │   Recommendation Engine (src/recommendation, NumPy)                      │
 │   tín hiệu · hồ sơ · MF/ALS · pool · phiên · xếp hạng · đánh giá         │
 └──────────────────────────────────────────────────────────────────────────┘
        │  đọc/ghi             │ xếp job                  ▲ gọi cùng services
        ▼                      ▼                          │
 ┌────────────────────┐  ┌────────────────────────┐  ┌──────────────────────┐
 │ PostgreSQL 16      │◄─┤ Background Worker      │  │ Simulation System    │
 │ core/auth/ml/sim/  │  │ (nhúng trong API hoặc  │  │ (src/simulation)     │
 │ app                │  │  tiến trình riêng)     │  │ phát lại MovieLens   │
 └────────────────────┘  └────────────────────────┘  └──────────────────────┘
        ▲                      │
        │                      ▼
        │             ┌────────────────────────┐
        └─────────────┤ artifacts/             │  svd_model.npz, config.json,
          đường dẫn   │ (ARTIFACT_DIR)         │  báo cáo đánh giá JSON
                      └────────────────────────┘
```

### 2.2. Kiến trúc phân tầng của backend

| Tầng | Thư mục | Trách nhiệm |
|---|---|---|
| API | [src/api/](src/api/) | Định nghĩa endpoint, xác thực JWT (`get_current_user`), phân quyền (`require_admin`), kiểm tra dữ liệu vào bằng Pydantic ([src/schemas/](src/schemas/)) |
| Service | [src/services/](src/services/) | Nghiệp vụ, ranh giới transaction, điều phối Recommendation Engine, xếp job nền |
| Repository | [src/repositories/](src/repositories/) | Truy vấn SQL/ORM, áp dụng **quy tắc hiển thị** dữ liệu cho hệ gợi ý |
| Model | [src/models/](src/models/) | Ánh xạ ORM SQLAlchemy 2 tới các bảng (optimistic locking cho phiên) |
| Engine | [src/recommendation/](src/recommendation/) | Thuật toán thuần NumPy, không phụ thuộc HTTP. Các module lõi (tín hiệu, hồ sơ, MF, pool, phiên, xếp hạng) không chạm DB; chỉ `data/`, `pipeline/`, `evaluation/` đọc/ghi DB |

Nguyên tắc quan trọng: **Offline Pipeline, Online Service, Background Job và bộ Đánh giá gọi cùng một hàm thuật toán** (ví dụ `build_generation`, `refresh_exploration`, `rank`), nên công thức ở mọi nơi là một.

### 2.3. Công nghệ

| Thành phần | Công nghệ |
|---|---|
| Frontend | React 18, React Router 6, Vite 5 |
| Backend | Python 3.13, FastAPI, Uvicorn |
| ORM / Driver | SQLAlchemy 2, psycopg2 (`COPY` cho ghi hàng loạt) |
| Cơ sở dữ liệu | PostgreSQL 16 (Docker Compose) |
| Xác thực | JWT (PyJWT, HS256), mật khẩu Argon2 (pwdlib), vai trò USER/ADMIN |
| Tính toán | NumPy (ALS, ma trận tương đồng, xếp hạng vector hóa) |
| Hàng đợi nền | Bảng PostgreSQL + `SELECT … FOR UPDATE SKIP LOCKED` |
| Kiểm thử | Pytest (unit thuật toán, giao thức đánh giá và nghiên cứu tham số + integration API/DB) |

### 2.4. Cấu trúc thư mục

```text
Film_recommender_system/
├── src/
│   ├── main.py                    # Khởi tạo FastAPI, đăng ký router, worker nhúng, xử lý lỗi 503/409
│   ├── api/
│   │   ├── dependencies/          # auth.py (JWT → người dùng, require_admin), viewer.py (người xem tùy chọn)
│   │   └── routers/               # auth, users, movies, interactions, recommendations,
│   │                              # discovery, community, admin
│   ├── core/                      # config.py (.env), database.py, security.py (JWT, Argon2), bulk.py (COPY)
│   ├── models/                    # ORM cho 5 schema
│   ├── repositories/              # truy vấn; recommendation_repository.py: quy tắc hiển thị, láng giềng
│   ├── schemas/                   # Pydantic (api.py, auth.py)
│   ├── services/                  # nghiệp vụ (mục 4.3)
│   ├── recommendation/            # Recommendation Engine (mục 4.5, mục 5)
│   ├── simulation/                # scenarios.py (4 kịch bản), runner.py
│   └── workers/background.py      # handler job + vòng lặp worker
├── frontend/                      # React + Vite (mục 4.1)
├── scripts/                       # lệnh vận hành (mục 4.8)
├── sql/                           # 001_init.sql, 002_recommendation_engine.sql, 003_product_features.sql (mục 3.3)
├── tests/                         # pytest
├── data/ml-1m/                    # users.dat, movies.dat, ratings.dat (không commit; mục 3.1)
├── artifacts/                     # mô hình, báo cáo (không commit; mục 3.9)
└── docker-compose.yml, requirements.txt, .env.example
```

---

## 3. Dữ liệu

Mục này mô tả tập dữ liệu gốc (3.1), cách nạp vào cơ sở dữ liệu (3.2), tổ chức lưu trữ (3.3), từng schema và bảng (3.4–3.8), dữ liệu lưu ngoài cơ sở dữ liệu (3.9) và công dụng của từng loại dữ liệu trong hệ thống (3.10).

### 3.1. Tập dữ liệu gốc: MovieLens 1M

**MovieLens 1M** do nhóm GroupLens Research (Đại học Minnesota) thu thập từ website gợi ý phim MovieLens: 1.000.209 rating ẩn danh của 6.040 người dùng tham gia MovieLens trong năm 2000, cho khoảng 3.900 phim. Tập dữ liệu có đủ ba thành phần bài toán cần: **ai** (người dùng kèm nhân khẩu học), **cái gì** (phim kèm năm và thể loại), **đánh giá ra sao và khi nào** (rating kèm thời điểm).

- Vị trí: `data/ml-1m/` (không commit vào repository, xem giấy phép ở 3.1.4).
- Trích dẫn khi công bố kết quả: F. Maxwell Harper, Joseph A. Konstan. *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems 5(4), Article 19, 2015. DOI 10.1145/2827872 [1].
- Mọi số liệu trong mục 3.1 được tính trực tiếp trên ba file gốc.

#### 3.1.1. Các file và định dạng

| File | Kích thước | Số dòng | Định dạng một dòng | Ví dụ |
|---|---:|---:|---|---|
| `ratings.dat` | 24,6 MB | 1.000.209 | `UserID::MovieID::Rating::Timestamp` | `1::1193::5::978300760` |
| `users.dat` | 134 KB | 6.040 | `UserID::Gender::Age::Occupation::Zip-code` | `1::F::1::10::48067` |
| `movies.dat` | 171 KB | 3.883 | `MovieID::Title::Genres` | `1::Toy Story (1995)::Animation\|Children's\|Comedy` |
| `README` | 5,6 KB | — | Mô tả, giấy phép, bảng mã nhóm tuổi và nghề nghiệp | |

Đặc điểm chung: trường phân tách bằng `::`, không có dòng tiêu đề, mã hóa **Latin-1** (50 tên phim có ký tự ngoài ASCII, ví dụ `Misérables, Les (1995)`), nên phải đọc đúng bảng mã.

#### 3.1.2. Các trường dữ liệu

| File | Trường | Miền giá trị | Ý nghĩa |
|---|---|---|---|
| `ratings.dat` | `UserID` | 1–6.040 | Người dùng đánh giá |
| | `MovieID` | 1–3.952 | Phim được đánh giá |
| | `Rating` | số nguyên 1–5 (chỉ nguyên sao) | Mức yêu thích tường minh |
| | `Timestamp` | số giây kể từ epoch Unix (UTC) | Thời điểm đánh giá |
| `users.dat` | `UserID` | 1–6.040, liên tục | Khóa người dùng |
| | `Gender` | `M` / `F` | Giới tính |
| | `Age` | mã nhóm tuổi 1, 18, 25, 35, 45, 50, 56 | Bảng bên dưới |
| | `Occupation` | mã 0–20 | Bảng bên dưới |
| | `Zip-code` | chuỗi | Mã bưu chính Mỹ; 81 giá trị không ở dạng 5 chữ số (ví dụ `98107-2117`) |
| `movies.dat` | `MovieID` | 1–3.952, **không liên tục** | Chỉ 3.883 mã có phim (một số mã bị bỏ do nhập trùng hoặc dữ liệu thử) |
| | `Title` | chuỗi theo IMDb, kèm năm trong ngoặc | Mạo từ chuyển về cuối: `Matrix, The (1999)`, `Misérables, Les (1995)` |
| | `Genres` | 1–6 thể loại, phân tách bằng `\|` | Chọn từ 18 thể loại cố định |

Theo README: thông tin nhân khẩu học do người dùng tự nguyện khai và không được kiểm chứng (chỉ người dùng có khai mới có trong tập); mỗi người dùng có ít nhất 20 rating; thông tin phim chủ yếu nhập tay nên có thể sai sót, không nhất quán.

**Mã nhóm tuổi**

| Mã | 1 | 18 | 25 | 35 | 45 | 50 | 56 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nhóm tuổi | < 18 | 18–24 | 25–34 | 35–44 | 45–49 | 50–55 | ≥ 56 |
| Số người dùng | 222 | 1.103 | 2.096 | 1.193 | 550 | 496 | 380 |
| Tỷ lệ | 3,7% | 18,3% | 34,7% | 19,8% | 9,1% | 8,2% | 6,3% |

**Mã nghề nghiệp** (số người dùng trong ngoặc)

| Mã | Nghề nghiệp | Mã | Nghề nghiệp | Mã | Nghề nghiệp |
|---:|---|---:|---|---:|---|
| 0 | Khác / không khai (711) | 7 | Quản lý, điều hành (679) | 14 | Bán hàng, marketing (302) |
| 1 | Giảng dạy, học thuật (528) | 8 | Nông nghiệp (17) | 15 | Nhà khoa học (144) |
| 2 | Nghệ sĩ (267) | 9 | Nội trợ (92) | 16 | Tự kinh doanh (241) |
| 3 | Văn thư, hành chính (173) | 10 | Học sinh phổ thông (195) | 17 | Kỹ thuật viên, kỹ sư (502) |
| 4 | Sinh viên đại học, sau đại học (759) | 11 | Luật sư (129) | 18 | Thợ thủ công (70) |
| 5 | Dịch vụ khách hàng (112) | 12 | Lập trình viên (388) | 19 | Thất nghiệp (72) |
| 6 | Bác sĩ, y tế (236) | 13 | Nghỉ hưu (142) | 20 | Nhà văn (281) |

**18 thể loại** (số phim và tỷ lệ trên 3.883 phim; một phim có thể thuộc nhiều thể loại)

| Thể loại | Số phim | Thể loại | Số phim | Thể loại | Số phim |
|---|---:|---|---:|---|---:|
| Drama | 1.603 (41,3%) | Adventure | 283 (7,3%) | Musical | 114 (2,9%) |
| Comedy | 1.200 (30,9%) | Sci-Fi | 276 (7,1%) | Mystery | 106 (2,7%) |
| Action | 503 (13,0%) | Children's | 251 (6,5%) | Animation | 105 (2,7%) |
| Thriller | 492 (12,7%) | Crime | 211 (5,4%) | Fantasy | 68 (1,8%) |
| Romance | 471 (12,1%) | War | 143 (3,7%) | Western | 68 (1,8%) |
| Horror | 343 (8,8%) | Documentary | 127 (3,3%) | Film-Noir | 44 (1,1%) |

#### 3.1.3. Thống kê mô tả

| Chỉ số | Giá trị |
|---|---|
| Người dùng | 6.040: nam 4.331 (71,7%), nữ 1.709 (28,3%) |
| Phim | 3.883 trong danh mục; 3.706 phim có ít nhất 1 rating, 177 phim không có rating nào |
| Rating | 1.000.209; trung bình 3,58 |
| Mật độ ma trận người dùng × phim | 4,47% trên 6.040 × 3.706 phim có rating (độ thưa 95,5%) |
| Số rating / người dùng | tối thiểu 20 · trung vị 96 · trung bình 165,6 · tối đa 2.314 |
| Số rating / phim (phim có rating) | tối thiểu 1 · trung vị 123,5 · trung bình 269,9 · tối đa 3.428 (*American Beauty*, 1999) |
| Phim có < 20 rating | 663 (17,9% số phim có rating) |
| Số thể loại / phim | 1 thể loại: 2.025 phim · 2: 1.322 · 3: 421 · 4: 100 · 5: 14 · 6: 1; trung bình 1,65; tổng 6.408 cặp phim–thể loại |
| Năm phát hành | 1919–2000, trung vị 1994; thập niên 1990 chiếm 2.283 phim (58,8%) |
| Thời gian rating | 25/04/2000 – 28/02/2003 |
| Rating theo năm | 2000: 904.757 (90,5%) · 2001: 68.058 · 2002: 24.046 · 2003: 3.348 |

**Phân bố rating**

| Rating | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Số lượng | 56.174 | 107.557 | 261.197 | 348.971 | 226.310 |
| Tỷ lệ | 5,6% | 10,8% | 26,1% | 34,9% | 22,6% |

Phân bố lệch về phía tích cực: 57,5% rating ≥ 4 (ngưỡng "phim liên quan" khi đánh giá, mục 7.4.3), chỉ 16,4% rating ≤ 2.

#### 3.1.4. Đặc điểm của dữ liệu và hệ quả thiết kế

| Đặc điểm | Hệ quả trong hệ thống |
|---|---|
| Chỉ có rating tường minh, nguyên sao; không có lượt hiển thị, click hay lượt xem | Collaborative Filtering chỉ học từ RATING. Ứng dụng bổ sung VIEW, CLICK, LIKE, DISLIKE và rating nửa sao cho dữ liệu Online (mục 5.1). Không đo trực tiếp được hiệu quả khám phá (mục 7.12) |
| Mỗi người dùng có ≥ 20 rating, nên không có người dùng mới thật | Giữ lại 100 người dùng làm "người dùng mới" (split SIMULATION) cho kịch bản mô phỏng và đánh giá cold-start (mục 7.2.2) |
| 90,5% rating thuộc năm 2000; mỗi người dùng thường đánh giá dồn trong vài ngày | Chia dữ liệu theo dòng thời gian của **từng người dùng**, không chia toàn cục (mục 7.2.1) |
| Đuôi dài: 17,9% phim có rating chỉ có < 20 rating; 177 phim không có rating | Chất lượng Bayesian, cổng chất lượng ≥ 20 rating, loại phim < 10 rating khỏi Preference Pool (mục 5.2, 5.6.3) |
| Siêu dữ liệu phim chỉ có tên, năm, thể loại | Tương đồng nội dung CONTENT dựa trên thể loại và năm (mục 5.5); mô tả, poster, đạo diễn, diễn viên… do CMS bổ sung (mục 3.4) |
| 18 thể loại cố định, trung bình 1,65 thể loại/phim | Hồ sơ, khám phá và trạng thái phiên đều tính theo thể loại. Jaccard giữa các thể loại nhỏ (trung vị 0,018) nên ngưỡng Adjacent/Distant được hiệu chỉnh theo phân phối thực tế (mục 5.6.4) |
| Nhân khẩu học tự khai, không kiểm chứng; mã bưu chính không đồng nhất | Được lưu nhưng không dùng trong thuật toán (mục 3.10) |
| Tên phim theo IMDb, mạo từ đặt cuối | Chỉ mục tìm kiếm chuẩn hóa để `Matrix, The` khớp với `The Matrix` (mục 4.3) |
| Giấy phép: chỉ dùng cho nghiên cứu, không phân phối lại, không dùng thương mại khi chưa được phép, phải trích dẫn | File gốc không commit; người dùng tự tải về `data/ml-1m/` |

### 3.2. Nạp dữ liệu gốc vào cơ sở dữ liệu

Hai bước tách biệt: `import_movielens` chép dữ liệu gốc vào schema `core`; `build_dataset` gán nhãn split vào schema `ml`. Khi chia, dữ liệu gốc không bị sửa, nên cùng một tập tương tác có thể có nhiều phiên bản chia khác nhau (ví dụ `ml1m-v1` chia toàn cục, `ml1m-v2` chia theo người dùng).

**Bước 1: `python -m scripts.import_movielens --data-dir data/ml-1m`** ([import_movielens.py](scripts/import_movielens.py))

| Nguồn | Đích | Biến đổi |
|---|---|---|
| `users.dat`: `UserID` | `core.users.source_user_id` | `user_id` nội bộ do identity sinh; `user_type = MOVIELENS` |
| `Gender`, `Age`, `Occupation`, `Zip-code` | `gender`, `age_group`, `occupation_code`, `zip_code` | Giữ nguyên mã gốc |
| `movies.dat`: `MovieID` | `core.movies.source_movie_id` | `movie_id` nội bộ do identity sinh |
| `Title` | `title`, `release_year` | Tách `(yyyy)` ở cuối thành `release_year`; `title` giữ phần còn lại (`Matrix, The`) |
| `Genres` | `core.genres`, `core.movie_genres` | Tạo sẵn 18 thể loại; tách theo `\|`, mỗi cặp phim–thể loại một dòng |
| `ratings.dat` | `core.interactions` | `event_type = RATING`; `rating` = số sao; `occurred_at` = `Timestamp` đổi sang TIMESTAMPTZ (UTC); `source = MOVIELENS`; `source_record_key = ml1m:<UserID>:<MovieID>` |

- Đọc theo lô 5.000 dòng, bảng mã Latin-1, toàn bộ trong một transaction.
- **Ánh xạ ID gốc → ID nội bộ**: ID MovieLens nằm ở `source_user_id` / `source_movie_id`, còn khóa chính do cơ sở dữ liệu sinh, nên người dùng và phim do ứng dụng tạo không bao giờ đụng ID của MovieLens. Với cơ sở dữ liệu đã nạp bằng phiên bản cũ (`movie_id` = `MovieID`), migration 002 giữ nguyên các ID đó và chỉ đẩy sequence lên.
- **Idempotent**: upsert theo `source_user_id`, `source_movie_id` và `source_record_key`, chạy lại không sinh bản ghi trùng.

**Bước 2: `python -m scripts.build_dataset --version ml1m-v2`**: gán mỗi tương tác MOVIELENS vào đúng một split TRAIN / VALIDATION / TEST / SIMULATION (thuật toán và kết quả ở mục 7.2.2), ghi `ml.dataset_versions` và 1.000.209 dòng `ml.dataset_interactions`. Tùy chọn `--replace` thay một phiên bản cùng tên khi chưa có snapshot nào dùng nó.

### 3.3. Tổ chức lưu trữ

#### 3.3.1. Nơi lưu trữ và nhóm dữ liệu

| Nơi lưu | Nội dung | Vai trò |
|---|---|---|
| PostgreSQL 16, 5 schema | Dữ liệu nghiệp vụ, siêu dữ liệu ML, dữ liệu dẫn xuất, phiên, nhật ký, hàng đợi | Nguồn sự thật duy nhất |
| Thư mục `artifacts/` (`ARTIFACT_DIR`) | Tham số mô hình MF, cấu hình snapshot, báo cáo đánh giá (mục 3.9) | Gắn với bản ghi `ml.*` qua đường dẫn |
| Bộ nhớ tiến trình API | `EngineCache` (Catalog + mô hình MF), chỉ mục tìm kiếm | Bộ đệm, dựng lại từ cơ sở dữ liệu và `artifacts/` khi cần |

Theo vòng đời, dữ liệu chia thành các nhóm:

| Nhóm | Bảng | Ghi bởi | Vòng đời | Mục |
|---|---|---|---|---|
| Dữ liệu gốc | `core.users`, `movies`, `genres`, `movie_genres`, `interactions` | Import MovieLens, API, CMS, mô phỏng | Nguồn của mọi dữ liệu dẫn xuất; tương tác chỉ được thêm mới | 3.4 |
| Tài khoản | `auth.accounts`, `account_profiles` | Đăng ký, quản trị viên | Theo thao tác người dùng | 3.5 |
| Siêu dữ liệu ML và mô phỏng | `ml.dataset_versions`, `dataset_interactions`, `model_runs`, `pipeline_runs`; `sim.simulation_runs` | `build_dataset`, pipeline, đánh giá, mô phỏng | Mỗi lần chạy thêm một bản ghi | 3.6, 3.7 |
| Dẫn xuất theo snapshot | `app.movie_quality_stats`, `genre_stats`, `genre_similarities`, `movie_similarities`, `user_genre_profiles`, `candidate_generations`, `user_candidates` | Pipeline Offline; job nền cập nhật từng người dùng hoặc phim | Khóa theo `pipeline_run_id`; tính lại được hoàn toàn từ dữ liệu gốc; xóa cascade khi dọn snapshot cũ | 3.8.1, 3.8.2 |
| Khai báo của người dùng | `app.user_genre_preferences`, `collections`, `collection_items`, `reviews`, `review_votes`, `review_reports` | Người dùng, quản trị viên | Không tính lại được, cần sao lưu như dữ liệu gốc | 3.8.2, 3.8.5 |
| Trạng thái phiên | `app.user_sessions`, `session_interactions`, `session_genre_states`, `session_candidates` | Ghi tương tác, yêu cầu gợi ý | Đổi theo từng tương tác; phiên đã kết thúc được giữ làm lịch sử | 3.8.3 |
| Nhật ký | `app.recommendation_logs`, `recommendation_log_items`, `search_logs` | Yêu cầu gợi ý, tìm kiếm | Chỉ thêm mới | 3.8.4, 3.8.5 |
| Thông báo, hàng đợi | `app.notifications`, `background_jobs` | API, worker | Theo trạng thái (đã đọc; PENDING → COMPLETED / FAILED) | 3.8.4, 3.8.5 |

**Migration**: các file `sql/NNN_*.sql` được `python -m scripts.migrate` áp dụng theo thứ tự và ghi vào `public.schema_migrations`. `001_init.sql` tạo các schema và bảng gốc; `002_recommendation_engine.sql` thêm toàn bộ bảng của Recommendation Engine; `003_product_features.sql` thêm siêu dữ liệu phim, nhiều hồ sơ và các chức năng sản phẩm (002 và 003 viết idempotent). Ba bảng thử nghiệm của 001 (`app.accounts`, `app.recommendation_sessions`, `app.recommendation_items`) không còn được dùng: 002 xóa nếu bảng rỗng, nếu có dữ liệu thì đổi tên thành `app.legacy_*`.

#### 3.3.2. Chuỗi phiên bản hóa

Mọi kết quả tính toán đều truy được nguồn gốc:

```text
ml.dataset_versions ──< ml.dataset_interactions (TRAIN / VALIDATION / TEST / SIMULATION)
        │
        ▼
ml.pipeline_runs  (snapshot; đúng 1 snapshot is_active) ──► ml.model_runs (svd_als, file .npz)
        │
        ├──< app.movie_quality_stats, genre_stats, genre_similarities, movie_similarities, user_genre_profiles
        └──< app.candidate_generations (giữ 2 generation gần nhất / người dùng) ──< app.user_candidates
                        │
                        ▼
              app.user_sessions ──< session_interactions, session_genre_states, session_candidates
                        │
                        ▼
              app.recommendation_logs ──< recommendation_log_items
```

- Một **snapshot** (`ml.pipeline_runs`) là một lần chạy pipeline Offline, cố định phiên bản dataset, mô hình MF, cấu hình và `interaction_watermark` (`interaction_id` lớn nhất được đưa vào). Mọi bảng dẫn xuất có `pipeline_run_id`, nên đặc trưng của hai snapshot không bao giờ lẫn nhau.
- Đúng một snapshot `is_active` tại mỗi thời điểm; kích hoạt snapshot khác (kể cả quay lại bản cũ) diễn ra trong một transaction.
- Generation, phiên và nhật ký gợi ý ghi lại snapshot và generation đã dùng, nên mọi danh sách đã phục vụ đều truy lại được nguồn.

#### 3.3.3. Quy tắc hiển thị (visibility rule)

Áp dụng ở mọi nơi dữ liệu đi vào hệ gợi ý ([loaders.py](src/recommendation/data/loaders.py), [recommendation_repository.py](src/repositories/recommendation_repository.py)): một tương tác là *hiển thị* khi nó là tương tác Online (APP/SIMULATOR) hoặc là tương tác MovieLens thuộc TRAIN/VALIDATION của dataset mà snapshot đang dùng. Tương tác MovieLens thuộc TEST và SIMULATION là "tương lai" bị ẩn: không dùng để loại phim đã xem, tính hồ sơ hay sinh ứng viên. Nhờ đó đánh giá trên TEST không rò rỉ, và việc phát lại SIMULATION có ý nghĩa "thời gian trôi tới".

### 3.4. Schema `core`: dữ liệu gốc

**`core.users`**: mỗi dòng là một chủ thể nhận gợi ý, có thể là người dùng MovieLens, một hồ sơ (profile) của tài khoản ứng dụng, hoặc người dùng do mô phỏng tạo.

| Cột | Kiểu, ràng buộc | Nội dung |
|---|---|---|
| `user_id` | BIGINT identity, PK | ID nội bộ, được mọi bảng khác tham chiếu |
| `source_user_id` | BIGINT, UNIQUE | `UserID` gốc của MovieLens; NULL với người dùng ứng dụng |
| `user_type` | `MOVIELENS` / `APP` / `SIMULATOR` | Nguồn gốc người dùng |
| `gender`, `age_group`, `occupation_code`, `zip_code` | CHAR(1), SMALLINT, SMALLINT, VARCHAR(20) | Nhân khẩu học theo mã MovieLens (3.1.2); người dùng ứng dụng có thể khai khi đăng ký |
| `display_name` | VARCHAR(120) | Tên hiển thị (tên hồ sơ, tên trên review) |
| `created_at` | TIMESTAMPTZ | Thời điểm tạo |

Công dụng: định danh chủ thể của mọi tương tác, hồ sơ sở thích, phiên và gợi ý. Mỗi hồ sơ của một tài khoản là một dòng riêng nên có gu, phiên và danh sách gợi ý riêng. Hàng này còn là **khóa tuần tự hóa**: ghi tương tác khóa hàng của người dùng (`SELECT … FOR UPDATE`) để các yêu cầu đồng thời của cùng một người dùng chạy lần lượt.

**`core.movies`**: danh mục phim.

| Cột | Kiểu, ràng buộc | Nội dung |
|---|---|---|
| `movie_id` | BIGINT identity, PK | ID nội bộ |
| `source_movie_id` | BIGINT, UNIQUE | `MovieID` gốc; NULL với phim do quản trị viên thêm |
| `title` | VARCHAR(255), chỉ mục `LOWER(title)` | Tên phim, không kèm năm |
| `release_year` | SMALLINT | Năm phát hành |
| `overview`, `poster_url`, `trailer_url` | TEXT, VARCHAR(500) | Mô tả, ảnh poster, đường dẫn trailer |
| `directors`, `cast_members` | TEXT[] | Đạo diễn, diễn viên |
| `runtime_minutes`, `country` | SMALLINT > 0, VARCHAR(80) | Thời lượng (phút), quốc gia |
| `age_rating` | VARCHAR(10) | Phân loại độ tuổi; `P`, `K`, `G`, `PG`, `TV-Y`, `TV-G` được coi là phù hợp trẻ em |
| `is_hidden` | BOOLEAN | Ẩn khỏi mọi danh sách, tìm kiếm và gợi ý |
| `created_at`, `updated_at` | TIMESTAMPTZ | Phim có `created_at` sau thời điểm bắt đầu snapshot được coi là **phim mới** (mục 5.11) |

Công dụng: `title`, `release_year` và thể loại là ba thuộc tính có từ MovieLens; trong đó năm và thể loại đi vào thuật toán. Các cột từ `overview` đến `is_hidden` (migration 003) do CMS quản lý, để trống với phim MovieLens, phục vụ hiển thị, tìm kiếm, bộ lọc và chế độ trẻ em.

**`core.genres`** (`genre_id` SMALLINT identity PK, `name` UNIQUE): 18 dòng, từ điển thể loại.

**`core.movie_genres`** (PK `movie_id`, `genre_id`; chỉ mục theo `genre_id`): 6.408 dòng với danh mục MovieLens, biểu diễn tập thể loại $G(i)$ của từng phim. Thể loại là đặc trưng nội dung duy nhất mà thuật toán dùng, và được dùng ở mọi tầng (mục 3.10).

**`core.interactions`**: mọi sự kiện người dùng × phim từ cả ba nguồn; bảng trung tâm của hệ thống.

| Cột | Kiểu, ràng buộc | Nội dung |
|---|---|---|
| `interaction_id` | BIGINT identity, PK | Tăng dần theo thứ tự ghi; `interaction_watermark` của snapshot so theo cột này |
| `user_id`, `movie_id` | FK → `core.users`, `core.movies` | Ai tương tác với phim nào |
| `event_type` | `RATING` / `VIEW` / `CLICK` / `LIKE` / `DISLIKE` | Loại sự kiện |
| `rating` | NUMERIC(2,1) | 0,5–5,0; bắt buộc với `RATING`, NULL với loại khác (CHECK) |
| `occurred_at` | TIMESTAMPTZ | **Thời gian sự kiện**, dùng để chia dữ liệu, xác định phiên, tính suy giảm điểm phiên |
| `source` | `MOVIELENS` / `APP` / `SIMULATOR` | Nguồn |
| `simulation_run_id` | FK → `sim.simulation_runs` | Có khi và chỉ khi `source = SIMULATOR` (CHECK) |
| `source_record_key` | VARCHAR(120), UNIQUE | Khóa chống ghi trùng (bảng dưới) |
| `created_at` | TIMESTAMPTZ | Thời điểm ghi vào hệ thống; khác `occurred_at` với dữ liệu nạp hoặc phát lại |

| Dạng `source_record_key` | Sinh bởi |
|---|---|
| `ml1m:<UserID>:<MovieID>` | Import MovieLens |
| `app:<user_id>:<idempotency_key>` | `POST /interactions` khi client gửi `idempotency_key` (không gửi thì NULL, không chống trùng) |
| `app:<user_id>:fav:<movie_id>` | Thêm phim vào Yêu thích, sinh sự kiện LIKE |
| `app:<user_id>:review:<review_id>:<updated_at>` | Viết hoặc sửa review có chấm sao, sinh sự kiện RATING |
| `sim:<interaction_id gốc>` | Mô phỏng phát lại một tương tác SIMULATION |

Chỉ mục: `(user_id, occurred_at DESC)` cho lịch sử người dùng; `movie_id`; `simulation_run_id`; chỉ mục một phần trên `user_id` và `created_at DESC` của tương tác không thuộc MOVIELENS (nạp nhanh tương tác Online, thống kê dashboard).

Công dụng: nguồn duy nhất của mọi tín hiệu sở thích; mọi đặc trưng, hồ sơ, mô hình và pool đều tính từ bảng này. Quy mô: 1.000.209 dòng MOVIELENS cộng tương tác Online.

### 3.5. Schema `auth`: tài khoản

| Bảng | Cột chính | Công dụng |
|---|---|---|
| `auth.accounts` | `account_id` PK; `user_id` UNIQUE → hồ sơ chính; `email` UNIQUE; `password_hash` (Argon2); `role` USER / ADMIN; `is_active`; `created_at`, `updated_at` | Đăng nhập, phân quyền quản trị, khóa tài khoản (khóa cả mọi hồ sơ) |
| `auth.account_profiles` | `profile_id` PK; `account_id` → tài khoản (cascade); `user_id` UNIQUE → `core.users`; `name`; `is_kids`; `is_primary` (unique một hồ sơ chính / tài khoản); `avatar_color`; `created_at` | "Ai đang xem?": tối đa 5 hồ sơ / tài khoản, mỗi hồ sơ là một `core.users`; `is_kids` bật lọc nội dung trẻ em |

Thông tin đăng nhập tách khỏi `core` nên dữ liệu nhạy cảm (email, hash mật khẩu) không đi vào luồng gợi ý. Người dùng MovieLens và người dùng mô phỏng không có tài khoản.

### 3.6. Schema `ml`: phiên bản dữ liệu, mô hình, snapshot

| Bảng | Cột chính | Công dụng |
|---|---|---|
| `ml.dataset_versions` | `dataset_id` PK; `version_name` UNIQUE (`ml1m-v2`); `source_name`; `split_strategy` (`PER_USER_CHRONOLOGICAL`); `split_config` JSONB (tỷ lệ, seed, số lượng thực tế, danh sách người dùng giữ lại); `created_at` | Định danh một cách chia dữ liệu, đủ thông tin để tái lập split |
| `ml.dataset_interactions` | PK (`dataset_id`, `interaction_id`); `split_type` TRAIN / VALIDATION / TEST / SIMULATION; chỉ mục (`dataset_id`, `split_type`) | Nhãn split của từng tương tác MovieLens (1.000.209 dòng / phiên bản), là cơ sở của quy tắc hiển thị, huấn luyện, đánh giá và mô phỏng. Khóa chính bảo đảm mỗi tương tác thuộc đúng một split |
| `ml.model_runs` | `model_run_id` PK; `model_name` (`svd_als` cho huấn luyện, `evaluation` cho đánh giá, `parameter_study` cho nghiên cứu tham số); `model_version`; `dataset_id`; `parameters`, `metrics` JSONB; `status`; `artifact_path`; `error_message`; các mốc thời gian | Lịch sử huấn luyện (RMSE train/validation, vòng tốt nhất, số người dùng và phim của mô hình), đánh giá (toàn bộ chỉ số M1–M4) và nghiên cứu tham số (giao thức, thay đổi đề xuất, kết quả xác nhận TEST); trỏ tới file mô hình hoặc báo cáo |
| `ml.pipeline_runs` | `pipeline_run_id` PK; `dataset_id`, `model_run_id`; `pipeline_version`; `status`; `is_active` (unique một phần: đúng 1 snapshot active; CHECK active ⇒ COMPLETED); `include_online_interactions`; `interaction_watermark`; `parameters` JSONB (toàn bộ cấu hình); `stats` JSONB; `artifact_dir`; `error_message`; `started_at`, `completed_at`, `activated_at` | **Snapshot**, đơn vị phiên bản của mọi dữ liệu dẫn xuất. `EngineCache` theo dõi snapshot active; quay lại snapshot cũ bằng cách kích hoạt lại |

`pipeline_runs.stats` gồm: `global_mean`, `n_users`, `n_movies`, `n_visible_interactions`, `n_ratings`, `n_online_interactions`, `max_rating_count`, `eligible_movies`, `movies_with_factors`, `best_iteration`, `mf_history` (RMSE từng vòng), `candidates` (số người dùng theo chiến lược, tổng số phim của hai pool), `duration_seconds`.

### 3.7. Schema `sim`: mô phỏng

`sim.simulation_runs`: `simulation_run_id` PK; `scenario_type` (4 kịch bản, mục 7.9); `status`; `requested_count`, `inserted_count`; `parameters`, `result` JSONB (chỉ số đo được); `error_message`; các mốc thời gian.

Công dụng: lịch sử và kết quả mô phỏng. Mọi tương tác `SIMULATOR` trỏ về một lần chạy nên thống kê và dọn được theo từng lần. `run_simulation --reset` xóa dữ liệu do mô phỏng tạo (tương tác, người dùng, phim, phiên, generation) nhưng giữ bảng này.

### 3.8. Schema `app`: dữ liệu dẫn xuất, trạng thái và sản phẩm

Ký hiệu trong các bảng dưới trùng với mục 5.

#### 3.8.1. Đặc trưng danh mục (theo snapshot)

| Bảng | Khóa chính | Cột | Số dòng / snapshot | Dùng cho |
|---|---|---|---|---|
| `movie_quality_stats` | `pipeline_run_id`, `movie_id` | `rating_count` $v_i$, `rating_mean` $\bar R_i$, `bayesian_score` $Q(i)$, `popularity` $Pop(i)$, `novelty` $Nov(i)$, `cf_baseline` $\mu+b_i$, `has_cf_factors`, `is_eligible` (cổng chất lượng), `updated_at` | 1 / phim | Lọc và chấm Exploration Pool, pool cold-start, $S_E$, phim mới, Surprise me, sắp xếp theo chất lượng. Job `REFRESH_MOVIE` và `REFRESH_MOVIE_STATS` cập nhật tại chỗ |
| `genre_stats` | `pipeline_run_id`, `genre_id` | `movie_count`, `rating_count`, `mean_rating`, `baseline_preference` $P_0(g)$ | 18 | Bayesian smoothing của hồ sơ; thứ tự ưu tiên thể loại khi khám phá |
| `genre_similarities` | `pipeline_run_id`, `genre_id`, `similar_genre_id` | `similarity` (Jaccard), `similarity_type` | 18 × 17 = 306 | $Adj(u,g)$, từ đó chia nhóm Adjacent / Distant |
| `movie_similarities` | `pipeline_run_id`, `movie_id`, `similarity_type`, `similar_movie_id` | `similarity`, `rank` (1–50); loại `ITEM_CF` / `CONTENT` | ≤ 50 / phim / loại (snapshot #1: 160.719 ITEM_CF + 194.080 CONTENT) | $S_S$ (M4), lý do `SIMILAR_TO_SESSION`, "Vì bạn đã thích", phim tương tự |

#### 3.8.2. Trạng thái dài hạn của người dùng

| Bảng | Khóa chính | Cột | Quy mô | Dùng cho |
|---|---|---|---|---|
| `user_genre_preferences` | `user_id`, `genre_id` | `created_at` | Theo người dùng, **không** theo snapshot | Thể loại tự chọn khi đăng ký: 3 quan sát giả trong hồ sơ, ưu tiên trong pool cold-start (mục 5.3, 5.6.5), chọn người nhận thông báo phim mới |
| `user_genre_profiles` | `pipeline_run_id`, `user_id`, `genre_id` | `raw_score` $P_u(g)$, `preference_score` $\widetilde P_u(g)$, `interaction_count` $N_u(g)$, `confidence`, `status` (INTERESTED / WEAK_INTEREST / DISINTERESTED / UNKNOWN), `updated_at` | 18 / người dùng có tương tác hiển thị | Phân nhóm khám phá, $TopicScore$, trang "Gu phim", chọn người nhận thông báo phim mới (thể loại INTERESTED). `REFRESH_USER` ghi đè các dòng của một người dùng |
| `candidate_generations` | `generation_id` | `pipeline_run_id`, `user_id`, `strategy` (CF / FOLD_IN / COLD_START), `trigger_type` (OFFLINE / BACKGROUND / ON_DEMAND), `visible_interaction_count`, `rating_count`, `preference_count`, `exploration_count`, `user_bias` $b_u$, `user_factors` $p_u$ (REAL[], 64 phần tử; NULL khi COLD_START) | Giữ 2 generation gần nhất / người dùng | Xác định pool hiện hành. Vector người dùng cho phép chấm `cf_score` cho phim ngoài pool (phim mới, cập nhật pool phiên, tâm trạng) mà không cần mô hình mới. Là mốc của điều kiện `REFRESH_USER` (≥ 20 tương tác mới so với `visible_interaction_count`) |
| `user_candidates` | `generation_id`, `movie_id` | `user_id`, `pool_type` (PREFERENCE / EXPLORATION), `exploration_group` (UNEXPLORED / ADJACENT / DISTANT; NULL với PREFERENCE, có CHECK), `base_score` ($\hat r_{ui}$ hoặc $Score_E$), `cf_score` $\hat r_{ui}$, `initial_rank` | ≤ 1.200 / generation (snapshot #4: ~6,4 triệu dòng) | Tập ứng viên của mọi yêu cầu gợi ý, Surprise me, gợi ý theo tâm trạng |

#### 3.8.3. Phiên

| Bảng | Khóa chính | Cột | Dùng cho |
|---|---|---|---|
| `user_sessions` | `session_id` | `user_id`, `pipeline_run_id`, `generation_id` (nguồn của pool đã sao chép), `status` (ACTIVE / EXPIRED / CLOSED; unique một ACTIVE / người dùng), `started_at`, `last_interaction_at` (theo thời gian sự kiện), `ended_at`, `session_version` (optimistic lock), `interaction_count` $n_t$, `positive_count`, `positives_since_refresh`, `refresh_count`, `last_refresh_at` | $\alpha_t$ / $\beta_t$, điều kiện cập nhật pool, hết hạn phiên, phát hiện xung đột ghi đồng thời (409) |
| `session_interactions` | `session_id`, `sequence_no` | `interaction_id` (UNIQUE: mỗi tương tác thuộc tối đa một phiên), `session_signal` $E$ | Chuỗi sự kiện $\mathcal S_t$ để tính $S_S$; thẻ "Phiên xem hiện tại" |
| `session_genre_states` | `session_id`, `genre_id` | `interest_score` $S_t(g)$, `baseline_score` $S_{ref}(g)$ (ảnh chụp ở lần cập nhật pool trước), `interaction_count`, `last_interaction_at` | EMA theo thể loại, $TopicScore$, thể loại "nóng", điều kiện thay đổi đủ lớn |
| `session_candidates` | `session_id`, `movie_id` | `exploration_group` (thêm nhóm SESSION), `origin` (INITIAL / REFRESH), `base_score`, `cf_score`, `current_score`, `rank`, `generation_id` | Exploration Pool riêng của phiên (≤ 400 phim) cho M3/M4; tách khỏi `user_candidates` để cập nhật trong phiên không làm đổi pool dài hạn |

#### 3.8.4. Nhật ký gợi ý và hàng đợi

| Bảng | Khóa chính | Cột | Dùng cho |
|---|---|---|---|
| `recommendation_logs` | `request_id` | `user_id`, `session_id`, `pipeline_run_id`, `generation_id`, `session_version`, `variant` (M1–M4, MOOD), `top_k`, `candidate_count`, `latency_ms`, `requested_at` | Ghi mỗi danh sách đã phục vụ: dashboard (số yêu cầu, độ trễ theo biến thể), cờ `is_new_since_last`, nền cho A/B test |
| `recommendation_log_items` | `request_id`, `rank` | `movie_id`, `final_score`, `pool_type`, `exploration_group`, `components` JSONB (các thành phần điểm) | Tỷ lệ tương tác với gợi ý theo nguồn (mục 7.10); giải thích và truy lại một danh sách |
| `background_jobs` | `job_id` | `job_type`, `payload` JSONB, `dedup_key` (unique một phần khi PENDING), `status`, `attempts` / `max_attempts`, `result` JSONB, `error_message`, `run_after`, `locked_by`, các mốc thời gian | Hàng đợi job bền vững (mục 4.6) |

#### 3.8.5. Chức năng sản phẩm (migration 003)

| Bảng | Khóa chính | Cột chính | Dùng cho |
|---|---|---|---|
| `collections` | `collection_id` | `owner_user_id`, `kind` (WATCHLIST / FAVORITES / CUSTOM; mỗi người dùng một WATCHLIST và một FAVORITES), `name`, `description`, `is_public`, `is_featured` (nổi bật ⇒ công khai) | Xem sau, Yêu thích, bộ sưu tập cá nhân, bộ sưu tập nổi bật do quản trị viên chọn |
| `collection_items` | `collection_id`, `movie_id` | `note`, `added_at` | Phim trong danh sách. Thêm vào Yêu thích sinh sự kiện LIKE; Xem sau không sinh tín hiệu |
| `reviews` | `review_id` (unique `user_id`, `movie_id`) | `rating` (tùy chọn, 0,5–5,0), `title`, `content` (1–5.000 ký tự), `has_spoiler`, `status` (VISIBLE / HIDDEN), `moderation_note`, `helpful_count`, `report_count` | Review cộng đồng và kiểm duyệt; số sao trong review sinh sự kiện RATING |
| `review_votes` | `review_id`, `user_id` | `created_at` | Bình chọn "hữu ích" |
| `review_reports` | `review_id`, `reporter_user_id` | `reason` | Báo cáo vi phạm, hàng chờ kiểm duyệt |
| `notifications` | `notification_id` | `user_id`, `kind` (WELCOME / NEW_MOVIE / PERSONALIZED / REVIEW_MODERATED / SYSTEM), `title`, `body`, `movie_id`, `link`, `is_read` | Thông báo trong ứng dụng |
| `search_logs` | `search_id` | `user_id` (NULL với khách), `query`, `normalized_query`, `filters` JSONB, `result_count`, `corrected_query` | Từ khóa phổ biến và từ khóa không có kết quả trên dashboard |

### 3.9. Dữ liệu lưu ngoài cơ sở dữ liệu

| Đường dẫn | Nội dung | Tham chiếu từ cơ sở dữ liệu | Dùng cho |
|---|---|---|---|
| `data/ml-1m/*.dat` | Ba file gốc (3.1) | — | Chỉ `import_movielens` đọc |
| `artifacts/pipeline_runs/<id>/svd_model.npz` | Mảng NumPy nén (~2,3 MB): `global_mean` $\mu$; `user_ids`, `item_ids` (ánh xạ vị trí ↔ ID); `user_bias` $b_u$, `item_bias` $b_i$; `user_factors` $P$ và `item_factors` $Q$ (float32, 64 cột); `meta` (λ, λ_bu, lịch sử RMSE từng vòng) | `ml.model_runs.artifact_path` | `EngineCache` nạp khi snapshot được kích hoạt: tính $\hat r_{ui}$, fold-in, chấm phim ngoài pool |
| `artifacts/pipeline_runs/<id>/config.json` | Toàn bộ `RecommenderConfig`, 9 nhóm: `signals`, `profile`, `quality`, `cf`, `similarity`, `pools`, `session`, `ranking`, `background` | `ml.pipeline_runs.artifact_dir` (cùng nội dung với cột `parameters`) | Tái lập snapshot |
| `artifacts/evaluations/evaluation_<model_run_id>.json` | `pipeline_run_id`, `dataset_id`, `protocol` (`context_size`, `relevance`, `k`, `users`, `new_users`, `seed`), `overrides`, `leakage_warning`, `online_interactions_in_snapshot`, `metrics` theo khóa `biến thể\|phân đoạn`, `duration_seconds` | `ml.model_runs.artifact_path` (`model_name = evaluation`) | Báo cáo và so sánh M1–M4 (mục 7.8) |
| `artifacts/experiments/parameter_study_<id>.json` | `protocol`, `baseline` (M1–M4 trên VALIDATION), `sweeps` (mọi điểm quét: chỉ số, chênh lệch ghép cặp kèm KTC 95%, ràng buộc, quyết định), `special` (fold-in, làm mới nền), `mf`, `analyses`, `current_config`, `recommended_overrides`, `confirmation` (TEST) | `ml.model_runs.artifact_path` (`model_name = parameter_study`) | Tab "Thực nghiệm tham số" của quản trị (mục 7.7) |
| `artifacts/experiments/cache/*.pkl` | Thế giới tinh chỉnh, tài nguyên, danh sách láng giềng của từng biến thể (đệm cho tiến trình con) | — | Chỉ dùng trong lúc chạy nghiên cứu, xóa được |

Dữ liệu trong bộ nhớ không phải nguồn sự thật. `EngineCache` giữ cấu hình, `Catalog` (mảng đặc trưng phim theo vị trí, nạp từ `core` và các bảng đặc trưng của snapshot) và mô hình MF; chỉ mục tìm kiếm giữ tên chuẩn hóa, trigram và siêu dữ liệu CMS. Cả hai được dựng lại khi tiến trình khởi động hoặc khi snapshot hay danh mục thay đổi.

### 3.10. Công dụng của từng loại dữ liệu

Bảng dưới đi theo từng loại dữ liệu *gốc* (nạp từ MovieLens hoặc do người dùng tạo ra) và chỉ ra nó được dùng ở đâu; công dụng của dữ liệu dẫn xuất đã nêu cùng bảng lưu trữ ở 3.8.

| Loại dữ liệu | Được dùng cho | Không dùng cho |
|---|---|---|
| **Rating** (MovieLens 1–5; Online 0,5–5,0) | Tín hiệu mạnh nhất, có mặt ở mọi tầng: huấn luyện MF/ALS và fold-in; $f=(r-3)/2$ cho hồ sơ dài hạn; $E$ cho phiên (với rating nguyên sao: 4–5 → +1, 2–3 → 0, 1 → −1); $v_i$, $\bar R_i$ để tính $Q(i)$, $Pop(i)$, $Nov(i)$ và cổng chất lượng; adjusted cosine ITEM_CF; $P_0(g)$; loại phim đã xem; rating ≥ 4 là nguồn của "Vì bạn đã thích" và là tập phim liên quan khi đánh giá | — |
| **LIKE / DISLIKE** | $f=E=\pm1$; loại khỏi gợi ý; LIKE cũng là nguồn của "Vì bạn đã thích" | Huấn luyện MF |
| **VIEW** | $f=+0{,}25$, $E=+1$; loại khỏi gợi ý | Huấn luyện MF |
| **CLICK** | $f=+0{,}10$, $E=+0{,}25$: tín hiệu duyệt yếu | Huấn luyện MF; không loại phim khỏi gợi ý |
| **Thời điểm sự kiện** (`occurred_at`) | Chia dữ liệu theo thời gian; tách và hết hạn phiên (khoảng nghỉ 60 phút); suy giảm $S_S$ (chu kỳ bán rã 30 phút); phát hiện tương tác trễ; sắp thứ tự xử lý lô; giao thức đánh giá (ngữ cảnh luôn đứng trước mục tiêu) | — |
| **Nguồn** (`source`) và **nhãn split** | Quy tắc hiển thị (chống rò rỉ); quyết định đưa tương tác Online vào snapshot; chọn chiến lược FOLD_IN; cờ `leakage_warning` | — |
| **Thể loại** $G(i)$ | Hồ sơ $P_u(g)$, $N_u(g)$; $P_0(g)$; Jaccard thể loại và nhóm Adjacent / Distant; tương đồng CONTENT; lọc Exploration Pool; EMA phiên, $TopicScore$, thể loại nóng; tâm trạng; luật nội dung trẻ em; bộ lọc tìm kiếm; tuyển tập chủ đề; chỉ số ILD | — |
| **Năm phát hành** | Hệ số $\exp(-\lvert y_i-y_j\rvert/2)$ của tương đồng CONTENT; bộ lọc khoảng năm; bảng "Phát hành gần đây" | Điểm sở thích |
| **Tên phim** | Hiển thị, tìm kiếm (chuẩn hóa, sửa chính tả, trigram), lời giải thích | Mọi điểm số |
| **Nhân khẩu học** (giới tính, nhóm tuổi, nghề nghiệp, mã bưu chính) | Lưu và trả về trong hồ sơ người dùng | **Chưa dùng trong thuật toán.** Hướng mở rộng: tiên nghiệm cho người dùng mới theo nhóm nhân khẩu học, phân đoạn kết quả khi đánh giá |
| **Thể loại tự chọn** (onboarding) | 3 quan sát giả $f=+1$ trong hồ sơ; ưu tiên khi chọn pool cold-start (+0,3) và cộng 0,5 vào `cf_score`; chọn người nhận thông báo phim mới | — |
| **Siêu dữ liệu CMS** | Hiển thị; tìm theo đạo diễn, diễn viên; lọc theo quốc gia, thời lượng; `age_rating` cho hồ sơ trẻ em; `is_hidden` loại phim khỏi mọi danh sách | Điểm gợi ý |
| **Review** | Hiển thị, bình chọn, kiểm duyệt; số sao kèm review trở thành sự kiện RATING | Nội dung văn bản (chưa được phân tích) |
| **Danh sách cá nhân** | Yêu thích sinh sự kiện LIKE; Xem sau và bộ sưu tập chỉ phục vụ thư viện cá nhân | — |
| **Tìm kiếm, thông báo** | Thống kê từ khóa trên dashboard; thông báo trong ứng dụng | Thuật toán gợi ý |

Tóm tắt luồng dữ liệu: dữ liệu gốc (`core`) và nhãn split (`ml`) đi vào pipeline Offline, sinh ra đặc trưng, hồ sơ, generation (`app`, theo snapshot) và tham số mô hình (`artifacts/`). Mỗi tương tác cập nhật trạng thái phiên; mỗi yêu cầu gợi ý đọc generation và phiên, xếp hạng rồi ghi nhật ký.

---

## 4. Các thành phần và chức năng

### 4.1. Frontend

Ứng dụng một trang (SPA) theo phong cách nền tảng xem phim, có giao diện sáng/tối và responsive. `api.js` bọc `fetch` kèm token; `auth.jsx` giữ trạng thái đăng nhập và hồ sơ đang dùng; Vite proxy `/api` sang cổng 8000.

| Trang | Đường dẫn | Chức năng |
|---|---|---|
| Trang chủ | `/` | Banner phim gợi ý số 1; hàng "Dành riêng cho bạn" (tự tải lại sau mỗi lần chấm điểm, gắn nhãn phim mới so với lần trước, mỗi phim kèm một câu giải thích); chọn tâm trạng; "Vì bạn đã thích…"; Thịnh hành; bộ sưu tập nổi bật; tuyển tập chủ đề. **Không hiển thị** số tương tác trong phiên, α/β/γ hay bất kỳ thông số nội bộ nào |
| Thống kê của tôi | `/stats/overview`, `/stats/session`, `/stats/taste` | Tab riêng, nơi duy nhất hiển thị thông số của người dùng. *Tổng quan*: số tương tác theo loại, phim đã chấm và điểm trung bình, hoạt động theo ngày, phân bố điểm đã chấm, thể loại xem nhiều, tỷ lệ tương tác với phim được gợi ý theo nguồn, các phiên gần đây. *Phiên xem*: $n_t$, số tín hiệu tích cực, số lần cập nhật Exploration Pool, α_t/β_t/γ hiện tại và đường α_t, β_t theo $n_t$, mức quan tâm EMA theo thể loại, tiến độ hai điều kiện cập nhật pool và điều kiện cập nhật dài hạn, thành phần Exploration Pool, bảng tham số đang áp dụng, chuỗi sự kiện, kết thúc phiên. *Gu phim*: hồ sơ $\widetilde P_u(g)$ kèm trạng thái và độ tin cậy, chọn thể loại yêu thích (`/taste` chuyển hướng về tab này) |
| Khám phá | `/explore` | Tìm kiếm + bộ lọc đa tiêu chí (thể loại bất kỳ/tất cả, khoảng năm, điểm, số lượt, quốc gia, thời lượng, ẩn phim đã xem), bộ lọc lưu trên URL |
| Bảng xếp hạng | `/charts/:key` | Thịnh hành, Đánh giá cao nhất, Phổ biến nhất, Phát hành gần đây, Mới cập nhật, Viên ngọc ẩn |
| Bộ sưu tập | `/collections…` | Bộ sưu tập nổi bật, tuyển tập chủ đề tự động, bộ sưu tập cá nhân |
| Chi tiết phim | `/movies/:id` | Thông tin, phân bố điểm, chấm sao / thích / không thích, xem sau, yêu thích, trailer, review (spoiler, bình chọn, báo cáo), hai hàng phim tương tự (cộng tác, nội dung) |
| Thư viện | `/library/:tab` | Xem sau, Yêu thích, Bộ sưu tập, Lịch sử, Review của tôi |
| Hồ sơ | `/profiles` | "Ai đang xem?", tối đa 5 hồ sơ/tài khoản, chế độ trẻ em |
| Thông báo | `/notifications` | Thông báo trong ứng dụng (hỏi số chưa đọc mỗi 60 giây) |
| Đăng nhập / Đăng ký | `/login`, `/register` | Đăng ký có bước chọn thể loại yêu thích |
| Quản trị | `/admin/*` | Dashboard, CMS kho phim, kiểm duyệt review & người dùng, Engine (pipeline, đánh giá, mô phỏng, job), **Thực nghiệm tham số** (`/admin/experiments`): bảng bằng chứng cho mọi tham số (lọc theo nhóm, liên kết trực tiếp bằng `?group=`, ví dụ `/admin/experiments?group=Xếp hạng`), biểu đồ độ nhạy của từng lượt quét, heatmap ρ × α_min, phân tích dữ liệu, MF, mô phỏng cold-start và kết quả xác nhận trên TEST (mục 7.7) |

Thành phần dùng chung: `Header` (điều hướng — thêm mục *Thống kê* khi đã đăng nhập —, ô tìm kiếm có gợi ý tự động, *Surprise me*, đổi giao diện, chuông thông báo), `MovieCard` (poster, nhãn nguồn gợi ý, lý do, thao tác nhanh), `Poster` (poster thật hoặc tự sinh theo màu thể loại), `Charts` (biểu đồ có chế độ xem dạng bảng: đường, cột, thanh ngang, thanh hai chiều, `PointChart` nhiều chuỗi có khoảng tin cậy và crosshair điều khiển được bằng bàn phím, `ColumnChart` có vạch ngưỡng). Bảng màu phân loại 3 slot (xanh/cam/xanh ngọc) được kiểm tra tự động độ phân biệt cho người mù màu ở cả hai giao diện sáng/tối; heatmap dùng thang một sắc độ.

### 4.2. Backend API

Tất cả đường dẫn có tiền tố `/api/v1`; tài liệu OpenAPI tại `http://localhost:8000/docs`. Quyền: — công khai, JWT người dùng đăng nhập, ADMIN quản trị viên.

| Nhóm | Endpoint chính | Quyền | Chức năng |
|---|---|---|---|
| Authentication | `POST /auth/register`, `POST /auth/login`, `GET /auth/me`; `/auth/profiles[...]`, `POST /auth/profiles/{id}/switch` | —/JWT | Đăng ký (tạo `core.users` + `auth.accounts` + hồ sơ chính), đăng nhập trả JWT, quản lý và chuyển hồ sơ |
| Users | `GET/PATCH /users/me`, `GET/PUT /users/me/genre-preferences`, `GET /users/me/profile`, `GET /users/me/stats?days=`, `GET /users/me/interactions`; `POST /users`, `GET /users/{id}` | JWT/ADMIN | Hồ sơ, onboarding thể loại, hồ sơ sở thích dài hạn, thống kê cá nhân (tab "Thống kê của tôi"), lịch sử |
| Movies | `GET /movies`, `GET /movies/suggest`, `GET /movies/{id}`, `POST/PATCH/DELETE /movies[/{id}]`, `GET /movies/{id}/interactions`, `GET /genres` | —/ADMIN | Tìm kiếm + lọc + sửa chính tả, gợi ý tự động, chi tiết, CMS |
| Interactions | `POST /interactions`, `POST /interactions/batch` (≤ 500) | JWT | Ghi tương tác (có `idempotency_key`), cập nhật phiên ngay trong transaction |
| Recommendations | `GET /recommendations?limit&variant`, `GET /recommendations/moods`, `/mood/{key}`, `/because`, `/surprise`; `GET /sessions/current`, `POST /sessions/current/close` | JWT (surprise: —) | Gợi ý theo phiên (M1–M4), theo tâm trạng, "Vì bạn đã thích", ngẫu nhiên có trọng số, xem/đóng phiên. `/sessions/current` trả thêm α_t/β_t/γ, tham số đang áp dụng, tiến độ điều kiện cập nhật pool (`refresh`), generation hiện hành và tiến độ cập nhật dài hạn (`long_term`) |
| Discovery | `/charts[/{key}]`, `/collections[...]`, `/me/lists`, `/me/{watchlist\|favorites}[/{movie_id}]` | —/JWT | Bảng xếp hạng, bộ sưu tập, thư viện cá nhân |
| Community | `/movies/{id}/reviews`, `/movies/{id}/review`, `/reviews/{id}/helpful`, `/reviews/{id}/report`, `/me/reviews`, `/notifications[...]` | —/JWT | Review, bình chọn, báo cáo, thông báo |
| Engine (quản trị) | `/pipelines[...]`, `/pipelines/active`, `/pipelines/{id}/activate`, `/models/runs[...]`, `/models/evaluations`, `/models/experiments`, `/models/experiments/{id\|latest}`, `/simulations[...]`, `/datasets`, `/jobs[...]` | ADMIN | Chạy/kích hoạt snapshot, chạy đánh giá, đọc báo cáo nghiên cứu tham số, mô phỏng, theo dõi job |
| Quản trị | `/admin/stats`, `/admin/accounts[...]`, `/admin/reviews[...]`, `/admin/collections[...]` | ADMIN | Dashboard, khóa/mở tài khoản, cấp quyền, kiểm duyệt, bộ sưu tập nổi bật |

Mã lỗi thống nhất: 401 (thiếu/sai JWT), 403 (không đủ quyền hoặc hồ sơ trẻ em mở phim không phù hợp), 404, 409 (xung đột cập nhật phiên đồng thời — `StaleDataError`), 422 (dữ liệu không hợp lệ), 503 (chưa có snapshot active — `EngineNotReadyError`).

### 4.3. Tầng dịch vụ

| Service | Chức năng |
|---|---|
| `engine_context.py` | `EngineCache`: giữ snapshot active (cấu hình, `Catalog`, mô hình MF) trong bộ nhớ tiến trình; kiểm tra thay đổi tối đa mỗi 3 giây theo `pipeline_run_id` và chuỗi phiên bản danh mục; mọi giá trị trong một yêu cầu lấy từ cùng một snapshot |
| `interaction_processing.py` | `InteractionProcessor.record`: kiểm tra → khóa người dùng → chống trùng → ghi → cập nhật phiên (EMA, cập nhật pool) → commit → xếp job nền |
| `session_service.py` | Vòng đời phiên (mở, hết hạn, tương tác trễ, đóng), nạp/lưu trạng thái phiên, đồng bộ generation |
| `user_state_service.py` | Hồ sơ dài hạn, chọn chiến lược (CF/FOLD_IN/COLD_START), sinh generation cho một người dùng, `CFScorer` |
| `recommendation_service.py` | Luồng gợi ý, gợi ý theo tâm trạng/Surprise/"Vì bạn đã thích", ghi log gợi ý, `refresh_user`; `MovieFeatureService` cập nhật đặc trưng phim mới |
| `job_service.py` | Hàng đợi job bền vững: enqueue (chống trùng), claim, complete, fail + retry |
| `catalog_index.py`, `discovery_service.py` | Chỉ mục tìm kiếm trong bộ nhớ (chuẩn hóa tên MovieLens, sửa lỗi chính tả, trigram), bộ lọc, bảng xếp hạng, tuyển tập, luật nội dung trẻ em, tâm trạng |
| `library_service.py`, `review_service.py`, `profile_service.py`, `notification_service.py`, `admin_service.py` | Thư viện cá nhân (Yêu thích ghi thêm sự kiện LIKE), review & kiểm duyệt, nhiều hồ sơ, thông báo, dashboard |
| `auth_service.py`, `user_service.py`, `movie_service.py`, `genre_service.py`, `dataset_service.py`, `model_run_service.py`, `simulation_service.py` | Nghiệp vụ nền tảng: tài khoản, người dùng, phim, thể loại, dataset, model run, simulation run |

### 4.4. Cơ sở dữ liệu

PostgreSQL 16 với 5 schema `core`, `auth`, `ml`, `sim`, `app`. Từng bảng, cột, chuỗi phiên bản hóa và quy tắc hiển thị được mô tả ở **mục 3.3–3.8**; về mặt thành phần:

| Khía cạnh | Cách thực hiện |
|---|---|
| Migration | Các file `sql/NNN_*.sql` áp dụng theo thứ tự bởi `python -m scripts.migrate` (bảng theo dõi `public.schema_migrations`; 002 và 003 viết idempotent) |
| Truy cập dữ liệu | ORM SQLAlchemy 2 ([src/models/](src/models/)) cho thao tác nghiệp vụ; SQL thuần và `COPY` ([bulk.py](src/core/bulk.py), [persistence.py](src/recommendation/pipeline/persistence.py)) cho ghi hàng loạt của pipeline (~6,4 triệu dòng mỗi snapshot) |
| Quy tắc hiển thị | Áp dụng tập trung ở [loaders.py](src/recommendation/data/loaders.py) và [recommendation_repository.py](src/repositories/recommendation_repository.py) (mục 3.3.3) |
| Phiên bản hóa | Mọi bảng dẫn xuất khóa theo `pipeline_run_id`; đúng một snapshot active (mục 3.3.2) |
| Hàng đợi | Ngay trong cơ sở dữ liệu (`app.background_jobs`), không cần message broker (mục 4.6) |

### 4.5. Recommendation Engine

| Module | Nội dung |
|---|---|
| [config.py](src/recommendation/config.py) | `RecommenderConfig` (9 nhóm tham số), ghi đè dạng `nhóm.tham_số=giá_trị`, `Variant` M1–M4 |
| [signals.py](src/recommendation/signals.py) | Ánh xạ tương tác → tín hiệu dài hạn f và tín hiệu phiên E |
| [catalog.py](src/recommendation/catalog.py) | `Catalog`: mọi mảng đặc trưng phim theo vị trí; `minmax` |
| [features.py](src/recommendation/features.py) | Chất lượng Bayesian, popularity, novelty, thống kê và Jaccard thể loại, tương đồng ITEM_CF và CONTENT |
| [profiles.py](src/recommendation/profiles.py) | Hồ sơ thể loại dài hạn (Bayesian smoothing, phân loại, onboarding) |
| [collaborative_filtering/mf.py](src/recommendation/collaborative_filtering/mf.py) | Matrix Factorization có bias huấn luyện bằng ALS, early stopping, fold-in, lưu/nạp `.npz` |
| [candidate_generation/](src/recommendation/candidate_generation/) | `scoring.py` (TopicScore, T, N, Score_E, S_E), `pools.py` (Preference/Exploration/Cold-start), `generator.py` (`build_generation`, `CFScorer`) |
| [session/](src/recommendation/session/) | `state.py` (EMA, α_t/β_t, S_S), `refresh.py` (cập nhật Exploration Pool trong phiên) |
| [ranking/ranker.py](src/recommendation/ranking/ranker.py) | Gộp ứng viên, điểm cuối, suất bảo đảm, lý do giải thích |
| [data/](src/recommendation/data/) | `dataset_builder.py` (chia dữ liệu), `loaders.py` (nạp dữ liệu theo quy tắc hiển thị) |
| [pipeline/](src/recommendation/pipeline/) | `offline.py` (pipeline Offline, kích hoạt snapshot), `persistence.py` (ghi bằng `COPY`) |
| [evaluation/](src/recommendation/evaluation/) | `metrics.py` (chỉ số); `protocol.py` (lõi phát lại dùng chung: ca đánh giá, `evaluate` trả chỉ số theo từng ca để so sánh ghép cặp, tách phiên theo timeout); `evaluator.py` (giao thức TEST cho M1–M4); `tuning.py` (thế giới tinh chỉnh chỉ học TRAIN, người dùng/phim mới mô phỏng); `experiments.py` (nghiên cứu tham số: danh mục quét, mô phỏng, phân tích dữ liệu, quy tắc chọn, chạy song song) |

### 4.6. Background Worker

Worker ([background.py](src/workers/background.py)) chạy nhúng trong tiến trình API (`RUN_EMBEDDED_WORKER=true`, phù hợp phát triển) hoặc tách riêng (`python -m scripts.run_worker`). Vòng lặp: mỗi lần nhận một job bằng `SELECT … FOR UPDATE SKIP LOCKED` (nhiều worker chạy song song an toàn), nghỉ `WORKER_POLL_SECONDS` (2 giây) khi hàng đợi rỗng, và tự xếp `EXPIRE_SESSIONS` mỗi 300 giây.

| Job | Kích hoạt | Công việc |
|---|---|---|
| `REFRESH_USER` | Người dùng COLD_START đạt ≥ 5 rating; hoặc ≥ 20 tương tác hiển thị mới so với generation hiện hành | Tính lại hồ sơ, fold-in vector, sinh lại hai pool (generation `BACKGROUND`); thông báo "đã cá nhân hóa" khi rời COLD_START |
| `REFRESH_MOVIE` | Quản trị viên thêm phim | Láng giềng CONTENT hai chiều, dòng thống kê chất lượng, thông báo phim mới cho hồ sơ quan tâm |
| `REFRESH_MOVIE_STATS` | Rating cho phim chưa có latent factor | Tính lại Q(i), popularity, novelty, cổng chất lượng |
| `EXPIRE_SESSIONS` | Worker tự xếp mỗi 5 phút | Đóng phiên thời gian thực quá hạn |
| `RUN_PIPELINE` | Quản trị viên / lịch | Chạy pipeline Offline, kích hoạt snapshot, dọn snapshot cũ (giữ 2) |
| `RUN_SIMULATION`, `RUN_EVALUATION` | Quản trị viên | Chạy một simulation run; đánh giá M1–M4 |

Đặc điểm hàng đợi: bền vững trong `app.background_jobs`; chống xếp trùng bằng `dedup_key` (unique index một phần trên job PENDING, ví dụ `user:<id>`, `movie:<id>`); tối đa 3 lần thử với backoff `5·2^attempts` giây; so `run_after` với `NOW()` của cơ sở dữ liệu (tránh lệch đồng hồ máy ứng dụng); lỗi lưu vào `error_message`.

### 4.7. Simulation System

Kiểm thử hệ thống bằng các kịch bản có kiểm soát, **đi qua đúng các nghiệp vụ Online** (`InteractionProcessor`, `RecommendationService`). Tương tác phát lại là bản ghi mới với `source = SIMULATOR` và `simulation_run_id`; khóa `sim:<interaction_id gốc>` bảo đảm mỗi tương tác gốc chỉ được phát lại một lần. Bốn kịch bản (`BULK_INTERACTIONS`, `NEW_USER`, `EXISTING_USER_ADD_INTERACTION`, `NEW_MOVIE`) được mô tả cùng chỉ số đo ở mục 7.9. `python -m scripts.run_simulation --reset` xóa toàn bộ dữ liệu do mô phỏng tạo nhưng giữ lịch sử các lần chạy.

### 4.8. Script vận hành

| Lệnh `python -m scripts.<…>` | Chức năng |
|---|---|
| `migrate` / `init_db` | Áp dụng các migration SQL theo thứ tự |
| `import_movielens --data-dir data/ml-1m` | Import người dùng, phim, thể loại, rating (khóa `ml1m:<user>:<movie>`, ánh xạ ID nguồn → ID nội bộ; mục 3.2) |
| `build_dataset --version ml1m-v2` | Tạo phiên bản dataset và split (mục 7.2) |
| `run_offline_pipeline [--no-online] [--no-activate] [--set k=v] [--cleanup N]` | Pipeline Offline (mục 6.1) |
| `run_worker` | Worker nền tách riêng |
| `run_evaluation [--max-users N] [--context-size 5] [--new-users 100] [--set k=v]` | Đánh giá M1–M4 (mục 7.4) |
| `run_experiments [--sample 2500] [--workers 2] [--only khóa] [--skip-mf]` | Nghiên cứu tham số trên VALIDATION, lưu `ml.model_runs` (`parameter_study`) + `artifacts/experiments/` (mục 7.7) |
| `confirm_parameters [--study id] [--pipeline-run-id id]` | Dựng snapshot sạch với cấu hình đề xuất và xác nhận ghép cặp trên TEST (mục 7.7.8) |
| `run_simulation <SCENARIO> [--count N] [--param k=v]` / `--reset` | Mô phỏng |
| `create_admin --email … --password …` | Tạo tài khoản quản trị |
| `check_model_metadata`, `check_relationships` | Kiểm tra metadata ORM và quan hệ |

### 4.9. Bảo mật và tính nhất quán

| Yêu cầu | Cách thực hiện |
|---|---|
| Xác định người dùng | Mọi endpoint cá nhân lấy người dùng từ JWT (`sub`), không nhận `user_id` từ client; tài khoản bị khóa bị từ chối ở mọi hồ sơ |
| Bảo vệ mật khẩu | Argon2 (pwdlib); thông báo lỗi đăng nhập không tiết lộ email có tồn tại |
| Phân quyền | Vai trò ADMIN cho pipeline, đánh giá, mô phỏng, CMS, kiểm duyệt; hồ sơ trẻ em không dùng được quyền quản trị |
| Ghi tương tác nguyên tử | Một transaction cho tương tác + phiên + pool; lỗi → rollback toàn bộ |
| Chống ghi trùng | `source_record_key` duy nhất; client gửi `idempotency_key` → khóa `app:<user>:<key>` |
| Cập nhật đồng thời | Khóa hàng `core.users` (`SELECT … FOR UPDATE`) khi ghi; `session_version` là optimistic lock (xung đột → 409); unique index một phiên ACTIVE/người dùng; `UNIQUE(interaction_id)` trong phiên |
| Không trộn phiên bản | Đúng một snapshot active (unique index), kích hoạt bằng một transaction; mọi đọc trong một yêu cầu dùng cùng `EngineContext`; phiên được nạp lại pool khi generation đổi |

---

## 5. Thuật toán gợi ý

### 5.0. Ký hiệu

| Ký hiệu | Ý nghĩa |
|---|---|
| $u$, $i$, $g$ | người dùng, phim, thể loại |
| $G(i)$ | tập thể loại của phim $i$ |
| $r_{ui}$ | rating của $u$ cho $i$ |
| $v_i$, $\bar R_i$ | số rating hiển thị và rating trung bình của phim $i$ |
| $\mu$ | rating trung bình của tập huấn luyện MF |
| $C$ | rating trung bình của toàn bộ rating hiển thị (≈ 3,659) |
| $\overline{x}$ | chuẩn hóa min-max về $[0,1]$ trên tập đang xét (giá trị hằng → 0,5) |
| $t$, $n_t$ | thời điểm hiện tại trong phiên, số sự kiện của phiên |
| $\mathcal S_t$ | tập sự kiện của phiên hiện tại |

### 5.1. Chuẩn hóa tín hiệu tương tác

Mỗi tương tác được ánh xạ thành **hai** tín hiệu dùng cho hai mục đích khác nhau ([signals.py](src/recommendation/signals.py)):

- **Tín hiệu dài hạn** $f$ giữ cường độ đánh giá, dùng cho hồ sơ thể loại:

$$
f(\text{RATING } r)=\mathrm{clip}\Big(\frac{r-3}{2},\,-1,\,1\Big)
$$

- **Tín hiệu phiên** $E$ rời rạc, bền với nhiễu, dùng cho trạng thái phiên:

$$
E(\text{RATING } r)=\begin{cases}+1 & r\ge 3{,}5\\ 0 & 1{,}5<r<3{,}5\\ -1 & r\le 1{,}5\end{cases}
$$

| Sự kiện | $f$ (dài hạn) | $E$ (phiên) | Loại phim khỏi gợi ý? |
|---|---:|---:|---|
| RATING $r$ | $(r-3)/2$ | theo ngưỡng trên | Có |
| LIKE | +1 | +1 | Có |
| DISLIKE | −1 | −1 | Có |
| VIEW | +0,25 | +1 | Có |
| CLICK | +0,10 | +0,25 | Không (chỉ là tín hiệu duyệt) |

Một sự kiện là **tích cực mạnh** khi $E\ge 1$ (rating ≥ 3,5, LIKE hoặc VIEW) — dùng để đếm điều kiện cập nhật pool. Collaborative Filtering **chỉ học từ RATING**.

> **Nguồn và lý do.** $f$ là phép chuẩn hóa tuyến tính thang 5 sao về $[-1,1]$ quanh điểm giữa thang (3★ = trung tính) — cùng họ với chuẩn hóa *mean-centering* của các phương pháp láng giềng [2][3]; dùng điểm giữa thang thay cho trung bình riêng của người dùng vì độ lệch chung của cộng đồng đã nằm trong mức nền $P_0(g)$ (5.3). $E$ là phép rời rạc hóa phản hồi tường minh thành tích cực / trung tính / tiêu cực, cách làm chuẩn khi đánh giá Top-N coi rating cao là "liên quan" [4]; rời rạc hóa làm trạng thái phiên bền với nhiễu thang điểm. Trọng số của tín hiệu ngầm (VIEW, CLICK, LIKE, DISLIKE) theo nguyên tắc: tín hiệu ngầm là bằng chứng yếu và có độ tin cậy khác nhau [5][6]. Giá trị cụ thể của mọi trọng số và ngưỡng ở bảng trên được kiểm chứng ở mục 7.7 (quét ngưỡng; mô phỏng ẩn rating thành VIEW/LIKE/DISLIKE; giá trị kỳ vọng tính từ phân bố rating).

### 5.2. Đặc trưng danh mục phim

Tính Offline cho mỗi snapshot ([features.py](src/recommendation/features.py)), lưu ở `app.movie_quality_stats`, `app.genre_stats`, `app.genre_similarities`.

**Chất lượng Bayesian** — co rating trung bình của phim ít lượt đánh giá về trung bình toàn hệ thống:

$$
Q(i)=\frac{v_i}{v_i+m}\,\bar R_i+\frac{m}{v_i+m}\,C,\qquad m=50
$$

Ví dụ: phim có 10 rating trung bình 5,0 → $Q = \tfrac{10}{60}\cdot5 + \tfrac{50}{60}\cdot3{,}659 \approx 3{,}88$, thấp hơn nhiều so với một phim 2.000 rating trung bình 4,5 ($Q\approx 4{,}48$).

> **Nguồn và lý do.** Đây là công thức *weighted rating* của bảng xếp hạng IMDb Top 250 [7], và là trung bình hậu nghiệm của một ước lượng co (shrinkage) kiểu empirical Bayes / James–Stein: trung bình mẫu của phim được kéo về trung bình chung $C$ với "độ mạnh tiên nghiệm" $m$ lượt đánh giá [8]. Lý do dùng: trung bình của phim ít lượt có phương sai rất lớn (mục 7.7.4 đo được sai số trung bình 0,35★ với 5 rating, 0,16★ với 20 rating), nên xếp theo trung bình thô sẽ đẩy phim 2 lượt 5★ lên đầu. $m$ được chọn lớn hơn giá trị tối ưu cho *dự đoán* rating (empirical Bayes ước lượng $m^*\approx 3$) vì $Q(i)$ còn đóng vai trò cổng an toàn của khám phá — ưu tiên phim *chắc chắn* tốt; lựa chọn cuối cùng dựa trên độ nhạy NDCG@10 (mục 7.7).

**Cổng chất lượng** (bắt buộc với mọi phim khám phá): `is_eligible` ⇔ $v_i\ge 20$ và $Q(i)\ge 3{,}5$.

**Độ phổ biến và độ mới lạ** ($|U|$ = số người dùng có tương tác hiển thị):

$$
Pop(i)=\frac{\ln(1+v_i)}{\ln(1+v_{\max})},\qquad
Nov(i)=\frac{-\log_2\frac{v_i+1}{|U|+1}}{\log_2(|U|+1)}\in[0,1]
$$

$Nov(i)$ là self-information chuẩn hóa: phim càng ít người xem càng "mới lạ".

> **Nguồn và lý do.** $Pop$ dùng thang log vì số lượt đánh giá phân bố đuôi dài: vài phim chiếm phần lớn lượt xem, thang tuyến tính sẽ dồn gần như mọi phim về 0 [9]. $Nov(i)=-\log_2 p(i)$ là độ mới lạ dạng *self-information* của Zhou và cộng sự [10], cũng là thước đo novelty dựa trên độ phổ biến trong khung của Vargas & Castells [11]; chia cho $\log_2(|U|+1)$ để đưa về $[0,1]$ (phim chưa ai xem có $Nov=1$).

**Baseline CF**: `cf_baseline` $=\mu+b_i$ cho phim có latent factor (`has_cf_factors`).

**Thống kê thể loại**:

- Mức sở thích nền $P_0(g)$ = trung bình $f(r)$ của **mọi** rating hiển thị thuộc thể loại $g$ (ví dụ snapshot hiện tại: Horror 0,142; Action 0,289; Drama 0,419; Film-Noir 0,561).
- Độ tương đồng thể loại (Jaccard trên danh mục phim), với $M_g$ là tập phim thuộc $g$:

$$
Sim(g_a,g_b)=\frac{|M_{g_a}\cap M_{g_b}|}{|M_{g_a}\cup M_{g_b}|}
$$

> **Nguồn và lý do.** Hệ số Jaccard [12] đo mức chồng lấn của hai tập; dùng cho thể loại vì thể loại là thuộc tính tập hợp (một phim có 1–6 thể loại), không có trọng số, và Jaccard không phụ thuộc kích thước tuyệt đối của thể loại (Drama 1.603 phim vẫn so được với Film-Noir 44 phim). $P_0(g)$ là trung bình tổng thể của tín hiệu trên thể loại — tiên nghiệm cộng đồng cho bước làm mượt ở 5.3.

### 5.3. Hồ sơ sở thích dài hạn

Với mỗi thể loại $g$ ([profiles.py](src/recommendation/profiles.py)):

- $N_u(g)$ = số tương tác hiển thị (mọi loại sự kiện) của $u$ với phim thuộc $g$;
- $P_u(g)=\frac{1}{N_u(g)}\sum f(\cdot)$ trên các tương tác đó.

**Onboarding**: mỗi thể loại người dùng tự chọn được cộng 3 *quan sát giả* có $f=+1$: $N'=N_u(g)+3$, tổng tín hiệu cộng thêm 3.

**Bayesian smoothing** ($k=5$) kéo thể loại ít dữ liệu về mức nền của cộng đồng:

$$
\widetilde P_u(g)=\frac{N'}{N'+k}\,P'_u(g)+\frac{k}{N'+k}\,P_0(g),\qquad \text{confidence}=\frac{N'}{N'+k}
$$

**Phân loại thể loại**:

| Trạng thái | Điều kiện (xét theo thứ tự ưu tiên) |
|---|---|
| UNKNOWN | $N' < 3$ — chưa đủ dữ liệu |
| INTERESTED | $\widetilde P \ge 0{,}35$ |
| DISINTERESTED | $\widetilde P < 0{,}10$ |
| WEAK_INTEREST | còn lại |

Ví dụ:
- Người dùng chấm 4 phim Horror 5, 5, 4, 4 → $f$ = 1; 1; 0,5; 0,5 → $P=0{,}75$; $\widetilde P=\tfrac49\cdot0{,}75+\tfrac59\cdot0{,}142=0{,}412$ → **INTERESTED**.
- Chấm 4 phim Horror 2, 3, 3, 2 → $P=-0{,}25$; $\widetilde P=\tfrac49\cdot(-0{,}25)+\tfrac59\cdot0{,}142=-0{,}032$ → **DISINTERESTED**.
- Chọn Comedy khi đăng ký, chưa có tương tác ($P_0\approx0{,}3$): $\widetilde P=\tfrac38\cdot1+\tfrac58\cdot0{,}3\approx0{,}56$ → **INTERESTED** ngay từ đầu.

> **Nguồn và lý do.** $\widetilde P_u(g)$ là trung bình co về tiên nghiệm với $k$ "quan sát giả": dạng $\frac{N}{N+k}x+\frac{k}{N+k}x_0$ chính là hệ số tin cậy (credibility) của Bühlmann [14] và là cùng dạng shrinkage mà Koren dùng cho các baseline $b_u, b_i$ [13]. Lý do: một thể loại mới có 1–2 tương tác cho $P_u(g)$ cực đoan (±1); co về mức nền cộng đồng tránh kết luận vội "rất thích/rất ghét". Cách coi thể loại onboarding là quan sát giả là cách khởi tạo hồ sơ người dùng mới bằng thông tin khai báo khi đăng ký [15]. Giá trị $k$, số tương tác tối thiểu, hai ngưỡng phân loại và số quan sát giả được kiểm chứng bằng quét độ nhạy và phân bố thực tế của $\widetilde P$ (mục 7.7).

Thiết kế có chủ đích: **UNKNOWN khác DISINTERESTED** — thể loại chưa tương tác giữ mức nền $P_0(g)$, không bị phạt, và chính là nguồn của nhóm khám phá *Unexplored*. Ngưỡng được hiệu chỉnh theo phân phối thực tế (trung bình mỗi người dùng 5,4 thể loại INTERESTED, 3,6 WEAK_INTEREST, 1,0 DISINTERESTED, 7,9 UNKNOWN).

### 5.4. Collaborative Filtering: Matrix Factorization có bias, huấn luyện bằng ALS

#### 5.4.1. Mô hình

$$
\hat r_{ui}=\mu+b_u+b_i+q_i^{\top}p_u,\qquad p_u,q_i\in\mathbb R^{k},\ k=64
$$

$\mu$ là trung bình rating huấn luyện (cố định), $b_u$, $b_i$ là độ lệch của người dùng và phim, $p_u$, $q_i$ là vector ẩn.

> **Nguồn và lý do.** Mô hình *biased matrix factorization* ("SVD" trong cuộc thi Netflix Prize) của Koren, Bell & Volinsky [16], mở rộng regularized SVD của Paterek [17] bằng hai số hạng bias. Lý do chọn: là baseline Collaborative Filtering mạnh và ổn định trên MovieLens/Netflix, sinh được dự đoán $\hat r_{ui}$ cho mọi cặp (cần cho Preference Pool và cho $S_P$ của phim ngoài pool), và vector người dùng tính lại được bằng fold-in (5.4.5).

#### 5.4.2. Hàm mục tiêu

$$
\min_{b,p,q}\ \sum_{(u,i)\in R}\big(r_{ui}-\mu-b_u-b_i-q_i^{\top}p_u\big)^2
+\lambda\Big(\sum_u n_u\|p_u\|^2+\sum_i n_i\|q_i\|^2\Big)
+\lambda_{bu}\sum_u b_u^2+\lambda_{bi}\sum_i b_i^2
$$

với $n_u$, $n_i$ là số rating của người dùng/phim. Chuẩn hóa **weighted-λ** ($\lambda n_u$) cho vector ẩn giúp người dùng/phim nhiều dữ liệu và ít dữ liệu được điều chuẩn tương xứng; bias dùng hệ số hằng. Tham số: $\lambda=0{,}10$, $\lambda_{bu}=10$, $\lambda_{bi}=15$.

> **Nguồn và lý do.** Điều chuẩn weighted-λ là đề xuất của thuật toán ALS-WR (Zhou và cộng sự) cho Netflix Prize [18]: phạt tỷ lệ với số rating giúp một giá trị λ dùng được cho cả người dùng 20 rating lẫn 2.000 rating mà không phải chỉnh theo nhóm. Điều chuẩn hằng cho bias theo cách ước lượng baseline có co của Koren [19]. Ba hệ số λ, λ_bu, λ_bi và số nhân tố k được chọn trên RMSE VALIDATION (mục 7.7.6).

#### 5.4.3. Lời giải đóng của mỗi nửa vòng lặp

Cố định toàn bộ tham số phim, bài toán của từng người dùng tách rời và là một **ridge regression** $k+1$ ẩn. Đặt $\theta_u=[b_u;\,p_u]$, mỗi phim $i$ mà $u$ đã đánh giá cho một dòng $x_i=[1;\,q_i]$ và mục tiêu $y_{ui}=r_{ui}-\mu-b_i$:

$$
\theta_u=\big(X_u^{\top}X_u+\Lambda_u\big)^{-1}X_u^{\top}y_u,\qquad
\Lambda_u=\mathrm{diag}\big(\lambda_{bu},\ \lambda n_u,\ \dots,\ \lambda n_u\big)
$$

Nửa vòng của phim đối xứng: $\theta_i=[b_i;\,q_i]$, $x_u=[1;\,p_u]$, $y=r_{ui}-\mu-b_u$, $\Lambda_i=\mathrm{diag}(\lambda_{bi},\lambda n_i,\dots)$. Mỗi bước giải chính xác bài toán con nên hàm mục tiêu giảm đơn điệu.

> **Nguồn và lý do.** Khi cố định một phía, hàm mục tiêu là tổng các bài toán bình phương tối thiểu có điều chuẩn L2 độc lập — nghiệm đóng của *ridge regression* [20]; luân phiên hai phía là Alternating Least Squares [18][6]. Chọn ALS thay cho SGD vì không có tốc độ học phải chỉnh, mỗi bước giảm hàm mục tiêu, và chính công thức của một nửa vòng là phép fold-in dùng Online.

#### 5.4.4. Thuật toán huấn luyện

```text
Đầu vào: rating TRAIN (+ rating Online nếu include_online), rating VALIDATION
μ ← trung bình rating huấn luyện
P, Q ~ N(0, 0,1²) (seed 42);  b_u, b_i ← 0
for it = 1..20:
    for mỗi người dùng u:  θ_u ← giải ridge (Q, b_i cố định)        # người dùng không có rating → 0
    for mỗi phim i:        θ_i ← giải ridge (P, b_u cố định)
    RMSE_train, RMSE_val  (dự đoán được cắt về [0,5; 5])
    if RMSE_val < RMSE_tốt_nhất − 1e-5:  lưu bản sao tham số, best_it ← it
    else: đếm số vòng không cải thiện; 2 vòng liên tiếp → dừng sớm
Trả về tham số tốt nhất và best_it

Refit: huấn luyện lại từ đầu trên TRAIN ∪ VALIDATION (toàn bộ rating hiển thị) đúng best_it vòng
Lưu artifacts/pipeline_runs/<id>/svd_model.npz (μ, ID, bias, factor float32, lịch sử) + config.json
```

Độ phức tạp mỗi vòng: $O(|R|\,k^2+(|U|+|I|)\,k^3)$. Với ~550 nghìn rating, $k=64$: khoảng vài giây mỗi vòng.

> **Nguồn và lý do.** Dừng sớm theo sai số trên tập kiểm định [21] chọn số vòng mà không cần nhìn TEST; huấn luyện lại trên TRAIN + VALIDATION với đúng số vòng đó là quy trình chuẩn train/validation/test [25] — VALIDATION là dữ liệu gần TEST nhất về thời gian nên bỏ đi sẽ phí thông tin. Cả hai được kiểm chứng ở mục 7.7.6 (đường học 40 vòng; RMSE TEST của mô hình chỉ học TRAIN so với mô hình refit).

#### 5.4.5. Fold-in — cập nhật người dùng không cần huấn luyện lại

Cùng công thức ridge ở 5.4.3, giữ nguyên **toàn bộ** tham số phim, giải $(b_u,p_u)$ từ mọi rating hiển thị của người dùng (bỏ qua phim không có trong mô hình). Đây chính xác là một nửa vòng ALS cho một người dùng: chi phí $O(n_u k^2+k^3)$, dưới 1 ms. Fold-in phục vụ người dùng mới (sau khi có ≥ 5 rating) và người dùng cũ có tương tác mới, trong khi mô hình phim chỉ được học lại ở lần chạy pipeline kế tiếp.

> **Nguồn và lý do.** "Folding-in" xuất phát từ Latent Semantic Indexing (chiếu tài liệu mới vào không gian ẩn có sẵn) [22], được Sarwar và cộng sự áp dụng cho SVD trong hệ gợi ý [23]; Rendle & Schmidt-Thieme chỉ ra cập nhật riêng vector của người dùng mới với các nhân tố phim cố định cho chất lượng gần với huấn luyện lại toàn bộ [24]. Đây là cơ chế giúp hệ thống "không huấn luyện lại sau mỗi tương tác". Ngưỡng 5 rating được kiểm chứng bằng mô phỏng người dùng mới (mục 7.7.5).

#### 5.4.6. Chọn siêu tham số

Chọn trên RMSE VALIDATION (chi tiết ở mục 7.3): $k=64$, $\lambda=0{,}10$, tốt nhất ở vòng 16 với RMSE 0,8853.

### 5.5. Độ tương đồng giữa các phim

Tính Offline, giữ **Top-50 láng giềng có độ tương đồng dương** cho mỗi phim (`app.movie_similarities`). Tính theo khối 512 phim để giới hạn bộ nhớ.

**ITEM_CF — adjusted cosine có hệ số ý nghĩa.** Trừ trung bình của từng người dùng để khử độ "dễ/khó tính": $\tilde r_{ui}=r_{ui}-\bar r_u$. Với $n_{ij}$ là số người dùng đã đánh giá cả hai phim:

$$
sim_{CF}(i,j)=\frac{\sum_{u}\tilde r_{ui}\,\tilde r_{uj}}{\|\tilde r_{\cdot i}\|\,\|\tilde r_{\cdot j}\|}\cdot\frac{n_{ij}}{n_{ij}+25},\qquad sim_{CF}=0\ \text{nếu}\ n_{ij}<3
$$

Hệ số $\frac{n_{ij}}{n_{ij}+25}$ (shrinkage) giảm độ tin cậy của cặp phim có ít người xem chung.

> **Nguồn và lý do.** *Adjusted cosine* là độ đo tương đồng item–item tốt nhất trong thực nghiệm gốc của Sarwar và cộng sự [26]: trừ trung bình của người dùng loại bỏ khác biệt "dễ/khó tính", điều mà cosine thường không làm. Hệ số co $n_{ij}/(n_{ij}+\beta)$ là *shrunk correlation* của Koren [19], hậu duệ của *significance weighting* (Herlocker và cộng sự) — tương đồng tính từ quá ít người chung là không đáng tin [27]; ngưỡng tối thiểu người chung cũng từ [27]. Giữ Top-K láng giềng là cách làm của các thuật toán item-based Top-N [26][28]. Giá trị $\beta$, số người chung tối thiểu và K được chọn bằng quét độ nhạy (mục 7.7).

**CONTENT — Jaccard thể loại × độ gần năm phát hành** (dùng cho phim chưa có dữ liệu cộng tác):

$$
sim_{CT}(i,j)=\frac{|G(i)\cap G(j)|}{|G(i)\cup G(j)|}\cdot\exp\Big(-\frac{|y_i-y_j|}{2}\Big)
$$

(hệ số năm = 0,5 khi thiếu năm phát hành; cộng $10^{-4}\cdot Pop(j)$ để phá hòa, cắt trên ở 1).

> **Nguồn và lý do.** Đây là tương đồng nội dung (content-based) trên thuộc tính có sẵn của MovieLens [29]: Jaccard thể loại [12] nhân một nhân exponential theo khoảng cách năm — cùng dạng hàm suy giảm mũ với tham số thang $\tau$ của trọng số thời gian trong Ding & Li [30]. Lý do: phim mới chưa có dữ liệu cộng tác nên chỉ có thể nối với phim cũ qua nội dung; hệ số năm phân biệt "phim hành động thập niên 1970" với "phim hành động thập niên 1990". Thang năm và trọng số của cạnh CONTENT được kiểm chứng trên thế giới có 200 phim mới mô phỏng (mục 7.7.5).

**Quy tắc dùng láng giềng khi gợi ý**: cạnh ITEM_CF luôn được dùng; cạnh CONTENT chỉ được dùng khi phim nguồn hoặc phim đích **không có latent factor** (phim mới); nếu cùng một cặp có cả hai loại thì ITEM_CF được ưu tiên; khi tính điểm phiên, cạnh CONTENT bị nhân 0,25.

### 5.6. Sinh ứng viên (generation)

Một **generation** là kết quả sinh hai pool cho một người dùng tại một thời điểm, được lưu kèm chiến lược, nguồn kích hoạt (`OFFLINE`, `BACKGROUND`, `ON_DEMAND`), số tương tác/rating hiển thị lúc sinh và vector người dùng đã dùng. Hàm dùng chung: `build_generation` ([generator.py](src/recommendation/candidate_generation/generator.py)).

> **Nguồn và lý do.** Kiến trúc hai tầng *sinh ứng viên → xếp hạng* theo Covington và cộng sự (YouTube) [31]: tầng sinh ứng viên rẻ, chạy Offline, thu hẹp hàng nghìn phim xuống ~1.000 phim; tầng xếp hạng đắt hơn nhưng chỉ chạy trên tập nhỏ đó ở mỗi yêu cầu. Tầng sinh ứng viên được đánh giá bằng Candidate Recall (7.5). Ba chiến lược tương ứng ba tình huống của bài toán cold-start người dùng [32].

#### 5.6.1. Chọn chiến lược

| Điều kiện | Chiến lược | Vector người dùng |
|---|---|---|
| ≥ 5 rating hiển thị **và** (có rating Online hoặc người dùng không có trong mô hình) | `FOLD_IN` | fold-in từ mọi rating hiển thị |
| Người dùng có trong mô hình đã huấn luyện | `CF` | $(b_u,p_u)$ đã huấn luyện |
| Còn lại (người dùng mới, < 5 rating) | `COLD_START` | không có |

Pipeline Offline chỉ dùng `CF`/`COLD_START`; `FOLD_IN` phát sinh từ job nền hoặc sinh theo yêu cầu.

#### 5.6.2. Điểm dự đoán dùng chung (`CFScorer`)

$$
\text{cf\_score}(u,i)=\begin{cases}
\mu+b_u+b_i+q_i^{\top}p_u & \text{phim có latent factor, có vector người dùng}\\
\mu+b_i & \text{phim có latent factor, COLD\_START}\\
Q(i)+b_u & \text{phim chưa có latent factor (phim mới)}
\end{cases}
$$

#### 5.6.3. Preference Pool

1. Tính $\hat r_{ui}$ cho mọi phim có latent factor.
2. Loại phim đã tương tác (RATING/VIEW/LIKE/DISLIKE) và phim có < 10 rating (`min_item_ratings`, latent factor kém tin cậy).
3. Lấy tối đa **800** phim có $\hat r_{ui}$ cao nhất (hòa: `movie_id` nhỏ hơn trước).
4. Lưu `base_score = cf_score = ` $\hat r_{ui}$, `pool_type = PREFERENCE`.

#### 5.6.4. Exploration Pool

Tối đa **400** phim chia ba nhóm theo quan hệ thể loại với hồ sơ người dùng, hạn ngạch 40% / 40% / 20% = **160 / 160 / 80**.

**Bước 1 — Phân nhóm thể loại.** Gọi $I$ = INTERESTED, $D$ = DISINTERESTED, $O$ = các thể loại còn lại (UNKNOWN và WEAK_INTEREST). Độ kề của thể loại $g$ với sở thích:

$$
Adj(u,g)=\max_{h\in I,\,h\neq g} Sim(g,h)\qquad(=0\ \text{khi}\ I=\varnothing)
$$

| Nhóm | Thể loại thuộc nhóm | Thứ tự ưu tiên thể loại |
|---|---|---|
| Unexplored | UNKNOWN và không thuộc $D$. Nếu không còn thể loại UNKNOWN: 3 thể loại trong $O$ có ít tương tác nhất | độ phổ biến thể loại (số rating) giảm dần |
| Adjacent | $g\in O$ và $Adj\ge 0{,}08$ | $Adj$ giảm dần |
| Distant | $g\in O$ và $Adj<0{,}04$ | độ phổ biến thể loại giảm dần |

Ngưỡng Jaccard dựa trên phân phối thực tế giữa 18 thể loại (mục 7.7.4) — mỗi người dùng có trung bình khoảng 3 thể loại kề và 6 thể loại xa. Khi $I=\varnothing$ (ví dụ người dùng mới không onboarding), Adjacent và Distant rỗng.

> **Nguồn và lý do.** Ba nhóm hiện thực hóa các khái niệm *novelty* (thể loại chưa biết), *serendipity/unexpectedness* (thể loại xa với sở thích nhưng vẫn chất lượng) [33][34], còn nhóm Adjacent mở rộng sở thích sang vùng lân cận — ít rủi ro nhất. Tỷ lệ 40/40/20 và hai ngưỡng Jaccard được chọn bằng quét độ nhạy (mục 7.7.3).

**Bước 2 — Lọc phim.** Tập cơ sở $B$: phim đạt cổng chất lượng, chưa tương tác, **không thuộc Preference Pool**, có ít nhất một thể loại và không phải phim chỉ gồm thể loại DISINTERESTED. Ứng viên của nhóm: phim trong $B$ có ít nhất một thể loại của nhóm; riêng Distant còn yêu cầu phim **không** chứa thể loại INTERESTED.

**Bước 3 — Chấm điểm** (min-max trên toàn tập $B$):

$$
Score_E(u,i)=0{,}5\,\overline{Q}(i)+0{,}3\,\overline{T}(u,i)+0{,}2\,\overline{N}(u,i)
$$

trong đó:

- **Mức liên quan chủ đề** dựa trên $TopicScore$ (mục 5.8; Offline $S_t=0$ nên $TopicScore=0{,}3\,\widetilde P_u(g)$):

$$
T(u,i,t)=\frac{\max_{g\in G(i)}TopicScore(u,g,t)+1}{2}\in[0,1]
$$

- **Độ mới lạ với người dùng** — kết hợp "thể loại lạ với người này" và "phim ít người xem":

$$
N(u,i)=\tfrac12\Big(1-\max_{g\in G(i)}share_u(g)\Big)+\tfrac12\,Nov(i),\qquad share_u(g)=\frac{N_u(g)}{\sum_h N_u(h)}
$$

> **Nguồn và lý do.** $Score_E$ là tổng có trọng số của các tiêu chí đã chuẩn hóa — phương pháp *simple additive weighting* của ra quyết định đa tiêu chí [35]; dạng cộng (khác $S_E$ dạng tích ở 5.9) cho phép một phim rất chất lượng bù cho mức liên quan chủ đề thấp khi *xây pool*. $N(u,i)$ ghép hai khía cạnh novelty mà Vargas & Castells phân biệt: novelty theo khoảng cách tới những gì người dùng đã biết, và novelty theo độ phổ biến [11]. Bộ trọng số $(a,b,c)$ được chọn bằng quét độ nhạy (mục 7.7.3).

**Bước 4 — Chọn phim theo vòng (round-robin)** để mỗi nhóm trải trên nhiều thể loại:

```text
round_robin(ứng viên, danh sách thể loại theo thứ tự ưu tiên, Score_E, hạn ngạch q, taken):
    với mỗi thể loại g: L[g] ← phim ứng viên thuộc g, sắp Score_E giảm dần
    while số phim đã chọn < q:
        for g theo thứ tự ưu tiên:
            lấy phim tốt nhất trong L[g] chưa bị chọn (taken) → chọn, đánh dấu taken
        nếu cả vòng không chọn được phim nào → dừng

Exploration Pool:
    chọn lần lượt Unexplored (160), Adjacent (160), Distant (80)  — dùng chung mảng taken
    phần hạn ngạch còn thiếu được nhường theo thứ tự Unexplored → Adjacent → Distant
    sắp toàn pool theo Score_E giảm dần
```

Chọn theo vòng qua các thể loại là kỹ thuật đa dạng hóa danh sách theo chủ đề (*topic diversification*) [36]: nếu chỉ lấy theo điểm, một thể loại có nhiều phim điểm cao sẽ chiếm toàn bộ hạn ngạch. Mảng `taken` dùng chung bảo đảm mỗi phim chỉ thuộc một nhóm (một thể loại UNKNOWN có thể đồng thời thỏa điều kiện Adjacent/Distant; nhóm được duyệt trước giữ phim). Pool **không bắt buộc đủ 400**: trung bình 284,8 phim/người dùng trong snapshot hiện tại vì nhiều phim chất lượng cao đã nằm trong Preference Pool. Lưu `base_score = Score_E`, `cf_score = ` $\hat r_{ui}$, `exploration_group`.

#### 5.6.5. Pool cho người dùng mới (COLD_START)

Preference Pool thay bằng danh sách phim tốt và phổ biến, trải đều thể loại:

$$
score_{cs}(i)=0{,}2\,\overline{Q}(i)+0{,}8\,Pop(i)+0{,}3\cdot\mathbb 1\big[G(i)\cap O_u\neq\varnothing\big]
$$

($O_u$ = thể loại onboarding). Chỉ xét phim có ≥ 20 rating, chọn round-robin qua thể loại (thể loại onboarding trước, sau đó theo độ phổ biến) đến 800 phim, rồi sắp theo điểm.

> **Nguồn và lý do.** Với người dùng chưa có dữ liệu, phim phổ biến và được đánh giá cao là chiến lược mạnh và an toàn (Rashid và cộng sự [15]; Cremonesi và cộng sự cho thấy baseline phổ biến khó vượt trên Top-N [4]); trộn chất lượng tránh đề xuất phim phổ biến nhưng tệ. Trọng số chất lượng và hai điểm cộng onboarding được chọn trên 1.000 người dùng mới mô phỏng (mục 7.7.5). `cf_score` $=\mu+b_i$, cộng 0,5 nếu phim thuộc thể loại onboarding (đầu vào cho $S_P$). Exploration Pool vẫn xây như 5.6.4: chủ yếu nhóm Unexplored; có Adjacent/Distant khi onboarding tạo ra thể loại INTERESTED.

### 5.7. Phiên sử dụng và trạng thái phiên

#### 5.7.1. Vòng đời phiên

Phiên được xác định theo **thời gian sự kiện** (`occurred_at`) chứ không theo đồng hồ máy chủ, để dữ liệu phát lại và dữ liệu thời gian thực được xử lý như nhau ([session_service.py](src/services/session_service.py)).

> **Nguồn và lý do.** Tách phiên bằng khoảng nghỉ không hoạt động là phương pháp chuẩn của phân tích log web (Catledge & Pitkow đề xuất ngưỡng 25,5 phút [37]); Halfaker và cộng sự cho thấy khoảng thời gian giữa hai hoạt động có phân bố hai đỉnh trên thang log ở nhiều hệ thống, và ngưỡng khoảng 1 giờ tách tốt hai đỉnh đó [38]. Mục 7.7.4 đo lại trên chính MovieLens: số phiên gần như không đổi khi ngưỡng nằm trong khoảng 30 phút – vài giờ, nên ngưỡng 60 phút nằm trong vùng ổn định.

| Tình huống | Xử lý |
|---|---|
| Tạo phiên | Khi có tương tác hoặc yêu cầu gợi ý mà không có phiên ACTIVE hợp lệ. Exploration Pool của generation hiện hành được **sao chép** vào `app.session_candidates` (`origin = INITIAL`) |
| Hết hạn | Sự kiện/yêu cầu đến sau `last_interaction_at` + 60 phút → phiên cũ `EXPIRED`, mở phiên mới. Job `EXPIRE_SESSIONS` (mỗi 5 phút) đóng phiên thời gian thực quá hạn (chỉ phiên có hoạt động trong 7 ngày gần nhất; phiên phát lại dữ liệu lịch sử được xử lý lười ở lần truy cập sau) |
| Tương tác trễ | `occurred_at` < `started_at` − 60 phút: vẫn lưu và dùng cho cập nhật dài hạn, **không** đổi trạng thái phiên (`late = true`) |
| Lô tương tác | Sắp theo thời gian rồi áp dụng tuần tự; phiên tự tách khi khoảng nghỉ > 60 phút |
| Đổi snapshot/generation | Ở yêu cầu kế tiếp, pool của phiên được nạp lại từ generation mới; trạng thái thể loại và chuỗi sự kiện được giữ |
| Đóng chủ động | `POST /sessions/current/close` → `CLOSED` |

#### 5.7.2. Trạng thái quan tâm theo thể loại (EMA)

$S_0(g)=0$. Khi có sự kiện với phim $i_t$ và tín hiệu $E_t$:

$$
S_t(g)=\begin{cases}\beta\,S_{t-1}(g)+(1-\beta)\,E_t & g\in G(i_t)\\ S_{t-1}(g) & \text{ngược lại}\end{cases},\qquad \beta=0{,}7
$$

Chỉ thể loại của phim vừa tương tác thay đổi; yếu tố thời gian được đưa vào điểm phiên qua hệ số suy giảm (5.9). Ví dụ một chuỗi Comedy: LIKE → 0,30; 4★ → 0,51; 5★ → 0,657; 2★ → 0,16.

> **Nguồn và lý do.** Đây là làm mượt hàm mũ (exponential smoothing) đơn giản của Brown và Holt [39][40]: trọng số của tín hiệu cách đây $j$ bước là $(1-\beta)\beta^j$, nên tín hiệu mới chiếm ưu thế nhưng một tín hiệu nhiễu đơn lẻ không lật trạng thái; chỉ cần lưu một số cho mỗi thể loại. Giá trị β được chọn bằng quét độ nhạy (mục 7.7.3). Phiên còn đếm số sự kiện, số tích cực mạnh và `positives_since_refresh`; trạng thái lưu ở `app.session_genre_states`, mọi lần lưu tăng `session_version`.

### 5.8. Cập nhật Exploration Pool trong phiên

Điểm liên quan của thể loại, kết hợp dài hạn và phiên:

$$
TopicScore(u,g,t)=\eta\,\widetilde P_u(g)+(1-\eta)\,S_t(g),\qquad \eta=0{,}3
$$

> **Nguồn và lý do.** Kết hợp tuyến tính mô hình dài hạn và ngắn hạn theo Billsus & Pazzani (mô hình người dùng hai thành phần cho tin tức) [41] và Xiang và cộng sự (hợp nhất sở thích dài hạn – ngắn hạn) [42]. η nhỏ vì trong phiên, ý định hiện tại quan trọng hơn gu chung; η được chọn bằng quét độ nhạy (mục 7.7.3).

**Điều kiện kích hoạt** (kiểm tra sau mỗi tương tác được gắn vào phiên, cả hai phải đúng — [refresh.py](src/recommendation/session/refresh.py)):

1. Có ≥ 2 tương tác tích cực mạnh kể từ lần cập nhật trước (`positives_since_refresh`).
2. Trạng thái thay đổi đủ lớn: $\max_g |S_t(g)-S_{ref}(g)|\ge 0{,}25$, với $S_{ref}$ là ảnh chụp tại lần cập nhật trước.

Với β = 0,7, một sự kiện +1 dịch $S$ thêm $0{,}3\,(1-S)$, nên điều kiện 2 thường thỏa khi có 2 tín hiệu tích cực; nó chặn cập nhật khi thể loại đã bão hòa (ví dụ $S$ đã ≈ 0,7) hoặc khi tín hiệu tích cực bị tín hiệu tiêu cực bù trừ.

**Thuật toán cập nhật** (không huấn luyện lại SVD, không sinh lại Preference Pool, không tính lại hồ sơ dài hạn):

```text
Đầu vào: trạng thái phiên (S_t, S_ref, pool phiên), P̃_u, Catalog,
         Excl = phim đã tương tác ∪ Preference Pool ∪ phim trong lô hiện tại
1. TopicScore(g) = 0,3·P̃_u(g) + 0,7·S_t(g);  T(u,i,t) theo TopicScore
   N(u,i) với số đếm thể loại = N_u(g) + số sự kiện phiên thuộc g
2. Hot ← tối đa 3 thể loại có TopicScore cao nhất trong số thể loại có S_t(g) > 0
3. New ← {i : đạt cổng chất lượng, i ∉ Excl, i ∉ pool phiên, G(i) ∩ Hot ≠ ∅}
4. Tính Score_E (công thức 5.6.4, min-max trên New ∪ pool phiên);
   cập nhật current_score cho mọi phim trong pool phiên
5. Nếu Hot = ∅ hoặc New = ∅: chỉ sắp lại pool, sang bước 9
6. Removable ← pool phiên sắp current_score tăng dần
   Sàn đa dạng: số phim UNEXPLORED và DISTANT không giảm dưới ⌈50% số lượng ban đầu⌉
7. Cands ← 30 phim tốt nhất của New theo Score_E;
   cf_score của chúng tính trực tiếp từ vector người dùng của generation và tham số phim của snapshot
8. Duyệt c ∈ Cands (điểm giảm dần):
       w ← phim yếu nhất trong Removable mà loại đi không vi phạm sàn
       nếu Score_E(c) ≤ current_score(w): dừng
       thay w bằng c (nhóm SESSION, origin REFRESH)          # tối đa 30 phim
9. Sắp lại pool;  S_ref ← S_t;  positives_since_refresh ← 0;  refresh_count += 1
```

Nếu không có ứng viên đủ chất lượng thì số phim được thay ít hơn 30, có thể bằng 0 (bước 9 vẫn chạy để không kích hoạt lặp lại liên tục). `app.session_candidates` tách khỏi `app.user_candidates`, nên cập nhật trong phiên không làm thay đổi tập ứng viên dài hạn.

### 5.9. Xếp hạng cuối

Thực hiện ở mỗi yêu cầu gợi ý ([ranker.py](src/recommendation/ranking/ranker.py)).

#### 5.9.1. Tập ứng viên của một yêu cầu

1. Preference Pool của generation hiện hành (≤ 800).
2. Exploration Pool: bản ban đầu của generation (M2) hoặc bản của phiên đã cập nhật (M3, M4) (≤ 400).
3. Tối đa 5 **phim mới** (M2+): thêm sau thời điểm bắt đầu snapshot, chưa có latent factor, chưa tương tác, có thể loại; xếp theo $T(u,i,t)$ rồi $Q(i)$.
4. Gộp, loại trùng theo ưu tiên PREFERENCE > EXPLORATION > NEW.
5. Loại phim đã tương tác, phim bị ẩn bởi CMS, và (với hồ sơ trẻ em) phim không phù hợp trẻ em. M1 chỉ giữ PREFERENCE.

#### 5.9.2. Ba thành phần điểm

Mọi thành phần được chuẩn hóa min-max trên chính tập ứng viên của yêu cầu.

> **Nguồn và lý do.** Chuẩn hóa min-max trước khi cộng điểm từ nhiều nguồn là cách làm chuẩn của *score fusion* (CombSUM của Fox & Shaw [43]; phân tích chuẩn hóa của Montague & Aslam [44]): $\hat r_{ui}$ (thang sao), độ tương đồng (−1…1) và tích chất lượng × mới lạ × liên quan có thang khác nhau, cộng trực tiếp sẽ khiến thành phần có biên độ lớn nhất áp đảo bất kể trọng số.

**Preference score** — mức phù hợp theo sở thích dài hạn:

$$
S_P(u,i)=\overline{\text{cf\_score}(u,i)}
$$

**Exploration score** — chất lượng × độ mới lạ × mức liên quan chủ đề:

$$
S_E(u,i,t)=\overline{\,\overline{Q}(i)\cdot N(u,i)\cdot T(u,i,t)\,}
$$

($\overline{Q}$ chuẩn hóa trên toàn danh mục; từ M3, $T$ dùng $S_t$ và $N$ cộng thêm số đếm thể loại của phiên; với M2, $S_t=0$.) Dạng tích bảo đảm phim khám phá phải *đồng thời* tốt, lạ và liên quan.

> **Nguồn và lý do.** Nhân độ mới lạ với mức liên quan theo ý tưởng *relevance-aware novelty* của Vargas & Castells [11]: một phim lạ chỉ có giá trị khi nó cũng phù hợp; dạng tích loại phim lạ nhưng không liên quan (một thừa số gần 0 kéo cả tích về 0), điều dạng cộng không làm được.

**Session score** — độ giống với các phim trong phiên, có suy giảm theo thời gian:

$$
S_S^{raw}(u,i,t)=\frac{\sum_{j\in\mathcal S_t}w_j\,sim(i,j)}{\sum_{j\in\mathcal S_t}|w_j|+\epsilon},\qquad
w_j=E_j\,e^{-\lambda\Delta t_j},\qquad \lambda=\frac{\ln 2}{30}\ \text{phút}^{-1}
$$

- $sim(i,j)$: độ tương đồng láng giềng theo quy tắc 5.5 (bằng 0 nếu $i$ không nằm trong Top-50 láng giềng của $j$).
- $\Delta t_j$: khoảng thời gian (theo thời gian sự kiện) từ sự kiện $j$ đến thời điểm yêu cầu; chu kỳ bán rã 30 phút:

| $\Delta t$ | 0 | 15 phút | 30 phút | 60 phút | 120 phút |
|---|---:|---:|---:|---:|---:|
| $e^{-\lambda\Delta t}$ | 1,00 | 0,71 | 0,50 | 0,25 | 0,06 |

- $S_S^{raw}\in[-1,1]$: phim giống phim vừa bị chê bị **trừ điểm**; sau đó min-max về $[0,1]$. $\epsilon=10^{-6}$.

> **Nguồn và lý do.** Tử số / mẫu số chính là công thức dự đoán *weighted sum* của item-based CF [26], với "rating" của phim nguồn thay bằng tín hiệu phiên $E_j$ — tức session-based kNN, một baseline rất mạnh cho gợi ý theo phiên [45][46]. Trọng số suy giảm mũ theo thời gian với tham số chu kỳ bán rã theo Ding & Li [30]; STAN [47] cũng dùng suy giảm mũ để ưu tiên sự kiện gần nhất trong phiên. Mẫu số $\sum|w_j|$ giữ $S_S$ trong $[-1,1]$ bất kể độ dài phiên, nên phiên dài không tự động có điểm lớn hơn. Chu kỳ bán rã và ε được kiểm chứng ở mục 7.7.

#### 5.9.3. Điểm cuối với trọng số thích nghi

$$
Score(u,i,t)=\alpha_t\,S_P(u,i)+\beta_t\,S_S(u,i,t)+\gamma\,S_E(u,i,t)
$$

$$
\alpha_t=\max\Big(\frac{1}{1+\rho\,n_t},\ \alpha_{\min}\Big),\qquad \beta_t=1-\alpha_t,\qquad \rho=1,\ \alpha_{\min}=0{,}1,\ \gamma=0{,}1
$$

| $n_t$ (số sự kiện trong phiên) | 0 | 1 | 2 | 3 | 5 | ≥ 9 |
|---|---:|---:|---:|---:|---:|---:|
| $\alpha_t$ | 1,00 | 0,50 | 0,33 | 0,25 | 0,17 | 0,10 |
| $\beta_t$ | 0,00 | 0,50 | 0,67 | 0,75 | 0,83 | 0,90 |

Phiên càng dài, tín hiệu ngắn hạn càng đáng tin nên trọng số dịch nhanh từ sở thích dài hạn sang phiên (với ρ = 1, phiên có 2 sự kiện đã nặng gấp đôi mô hình dài hạn); sàn $\alpha_{\min}=0{,}1$ (đạt từ sự kiện thứ 9) giữ cho tín hiệu CF không bị triệt tiêu trong phiên dài. M1–M3 (và M4 khi phiên chưa có sự kiện) dùng $\alpha=1,\beta=0$.

> **Nguồn và lý do.** Tổ hợp tuyến tính có trọng số là *weighted hybrid* trong phân loại của Burke [48]. Lịch $\alpha_t$ có ý nghĩa thống kê rõ: $\beta_t=\frac{\rho n_t}{1+\rho n_t}=\frac{n_t}{n_t+1/\rho}$ chính là hệ số tin cậy Bühlmann [14] (cùng dạng với smoothing ở 5.3) — bằng chứng từ phiên được tin tỷ lệ với số sự kiện, còn mô hình dài hạn đóng vai trò tiên nghiệm có độ mạnh $1/\rho$ sự kiện (với $\rho=1$ đã chọn: một sự kiện của phiên nặng ngang mô hình dài hạn). Sàn $\alpha_{\min}$ giữ mô hình dài hạn như Billsus & Pazzani [41]. ρ, α_min và γ được chọn trên VALIDATION, kèm lưới 2 chiều ρ × α_min để kiểm tra tương tác giữa hai tham số (mục 7.7.3).

#### 5.9.4. Suất khám phá bảo đảm (M2 trở lên)

Với $\gamma=0{,}1$ và ứng viên khám phá thường có $\hat r_{ui}$ thấp hơn Preference Pool, nếu chỉ xếp theo điểm thì gần như không phim khám phá nào lọt Top-10, và phim mới không bao giờ có cơ hội nhận rating để thoát cold-start. Vì vậy:

```text
order ← ứng viên sắp Score giảm dần (hòa: movie_id tăng dần)
chosen ← []
nếu biến thể ≥ M2:
    chosen += 1 phim NEW có Score cao nhất (nếu có)                # new_movie_slots = 1
    chosen += (2 − |chosen|) phim EXPLORATION có Score cao nhất    # exploration_slots = 2
rest ← các phim còn lại theo order, lấy đủ N − |chosen|
Top-N ← chosen ∪ rest, sắp lại theo Score giảm dần
```

Suất bảo đảm chỉ là mức tối thiểu: phim khám phá tự đạt điểm cao vẫn chiếm thêm vị trí một cách tự nhiên.

> **Nguồn và lý do.** Dành cố định một phần danh sách cho khám phá tương đương một ngân sách khám phá kiểu ε-greedy (ε = 2/10) [49]; mục đích là phá vòng phản hồi "chỉ gợi ý cái đã biết → chỉ nhận phản hồi về cái đã biết", vốn làm danh sách đồng nhất dần [50], và cho phim mới cơ hội được hiển thị để có dữ liệu — vấn đề khám phá–khai thác của gợi ý nội dung mới [51]. Số suất là **yêu cầu thiết kế** (≥ 20% khám phá); thực nghiệm ở mục 7.7.3 đo chi phí độ chính xác và lợi ích độ phủ/mới lạ của từng suất.

#### 5.9.5. Lời giải thích

Mỗi phim trả về kèm thành phần điểm (`preference`, `session`, `exploration`, `cf_score`, `topic_relevance`), pool, nhóm và lý do:

| `reason.type` | Điều kiện |
|---|---|
| `SIMILAR_TO_SESSION` | $\beta_t>0$ và đóng góp dương mạnh nhất đến từ một phim trong phiên với $sim\ge 0{,}15$ (kèm tên phim đó) |
| `NEW_MOVIE` | Phim mới chưa có latent factor |
| `EXPLORE_UNEXPLORED` / `EXPLORE_ADJACENT` / `EXPLORE_DISTANT` | Phim của Exploration Pool theo nhóm |
| `SESSION_TREND` | Phim được thêm vào pool trong phiên (nhóm SESSION) |
| `POPULAR_QUALITY` | Phim Preference của người dùng COLD_START |
| `LONG_TERM_PREFERENCE` | Phim Preference còn lại |

Kèm tối đa 2 thể loại của phim có TopicScore cao nhất.

> **Nguồn và lý do.** Herlocker và cộng sự cho thấy kèm lời giải thích làm người dùng chấp nhận gợi ý tốt hơn [52]. "Vì bạn vừa xem X" là kiểu giải thích dựa trên item, phổ biến trong các hệ thống item-to-item [55] và được Tintarev & Masthoff phân tích như một phong cách giải thích [53]; các lý do theo nguồn ứng viên (khám phá, phim mới…) cho biết vì sao một phim ngoài gu quen thuộc xuất hiện. Giao diện chỉ hiển thị câu giải thích, không hiển thị điểm thành phần hay tham số (các thông số đó nằm ở trang "Thống kê của tôi", mục 4.1).

### 5.10. Các biến thể so sánh M1–M4

Bậc thang thực nghiệm loại bỏ dần (ablation), chọn qua tham số `variant` của API (mặc định M4):

| Biến thể | Tập ứng viên | Thành phần điểm | Thành phần được thêm |
|---|---|---|---|
| M1 | Preference Pool | $S_P$ | Collaborative Filtering thuần |
| M2 | + Exploration Pool ban đầu, phim mới, suất khám phá | $S_P+\gamma S_E$ ($S_t=0$) | Khám phá |
| M3 | + Exploration Pool của phiên (đã cập nhật) | $S_P+\gamma S_E$ ($S_E$ dùng $S_t$) | Cập nhật theo phiên |
| M4 | như M3 | $\alpha_t S_P+\beta_t S_S+\gamma S_E$ | Xếp hạng thích nghi theo phiên |

### 5.11. Phim mới (cold-start phía phim)

1. Quản trị viên thêm phim → `core.movies` nhận ID tự sinh; thể loại lưu ở `core.movie_genres`.
2. Job `REFRESH_MOVIE`: Top-50 láng giềng CONTENT hai chiều; dòng `movie_quality_stats` với `has_cf_factors = false`, $Q=C$ khi chưa có rating.
3. Mỗi yêu cầu gợi ý: phim trở thành ứng viên NEW nếu phù hợp chủ đề (Top-5 theo $T$), `cf_score` $=Q(i)+b_u$, có 1 suất bảo đảm trong Top-10; điểm phiên dùng cạnh CONTENT.
4. Mỗi rating cho phim → `REFRESH_MOVIE_STATS`: $Q(i)$ dịch dần từ $C$ về trung bình thật; khi đạt cổng chất lượng, phim có thể vào Exploration Pool.
5. Lần chạy pipeline kế tiếp (có tương tác Online) học latent factor → phim trở thành phim CF bình thường.

Nguồn: dùng thuộc tính nội dung cho phim chưa có dữ liệu cộng tác là cách xử lý cold-start phía item kinh điển [32]; số suất và số ứng viên phim mới được kiểm chứng trên thế giới có 200 phim mới mô phỏng (mục 7.7.5).

### 5.12. Gợi ý theo ngữ cảnh và các tiện ích dựa trên engine

| Chức năng | Thuật toán |
|---|---|
| Theo tâm trạng (`/recommendations/mood/{key}`) | 8 tâm trạng ánh xạ sang nhóm thể loại (ví dụ *Hồi hộp*: Thriller, Action, Crime, Horror). Tập ứng viên = hai pool lọc theo tâm trạng + 200 phim chất lượng cao nhất của nhóm thể loại (nhóm `CONTEXT`, `cf_score` từ cùng mô hình) → xếp hạng bằng **chính M4**: lọc theo ngữ cảnh, xếp theo gu cá nhân; log biến thể `MOOD`, Top-12 |
| Hồ sơ trẻ em | Phim phù hợp = có Children's hoặc Animation và không có Horror/Thriller/Crime/War/Film-Noir (phân loại tuổi do CMS đặt được ưu tiên). Loại phim không phù hợp khỏi mọi danh sách; bổ sung 150 phim trẻ em chất lượng cao (≥ 30 lượt) làm ứng viên vì Preference Pool thường có ít phim loại này |
| Surprise me | Tập phim ≥ 100 lượt, $Q\ge 3{,}9$, chưa xem. Người dùng đăng nhập: chọn ngẫu nhiên trong 300 phim Preference đầu + Exploration Pool với trọng số $e^{2(\hat r_{ui}-\max\hat r)}$; khách: ngẫu nhiên đều |
| "Vì bạn đã thích X" | Lấy tối đa 8 phim thích gần nhất (rating ≥ 4 hoặc LIKE); mỗi hàng là các láng giềng chưa xem của một phim (≥ 4 phim/hàng), tối đa 3 hàng, không trùng phim giữa các hàng |
| Phim tương tự (trang chi tiết) | Láng giềng ITEM_CF trước, CONTENT sau, theo thứ hạng |

Nguồn: gợi ý theo tâm trạng là *contextual pre-filtering* — lọc dữ liệu theo ngữ cảnh rồi dùng mô hình 2D thông thường [54]; Surprise me với trọng số $e^{2(\hat r-\max\hat r)}$ là lấy mẫu softmax (Boltzmann) với nhiệt độ 0,5 [49]; "Vì bạn đã thích" và phim tương tự là gợi ý item-to-item [55].

### 5.13. Hiệu năng

| Thao tác | Chi phí chủ yếu | Đo được |
|---|---|---|
| Xếp hạng (hàm `rank`) | ~1.200 ứng viên, vector hóa NumPy | 3–4 ms |
| Yêu cầu gợi ý trọn vẹn | Đọc generation, phiên, láng giềng; ghi log | ~20 ms (bộ đệm đã nạp); ~200 ms lần đầu sau khi snapshot/danh mục đổi |
| Ghi tương tác | Khóa người dùng, EMA, có thể cập nhật pool | vài ms; ~110 tương tác/giây khi ghi hàng loạt |
| `REFRESH_USER` | Hồ sơ + fold-in + hai pool + ghi ~1.000 dòng | ~110–150 ms |
| Pipeline Offline | ALS, ma trận tương đồng, 5.941 × ~1.085 ứng viên (~6,4 triệu dòng `COPY`) | ~290 s |

---

## 6. Luồng xử lý Offline – Online – Background

### 6.1. Offline Pipeline

Lệnh `python -m scripts.run_offline_pipeline` hoặc job `RUN_PIPELINE` ([offline.py](src/recommendation/pipeline/offline.py)):

1. Tạo `ml.model_runs` (`svd_als`, RUNNING) và `ml.pipeline_runs` (RUNNING, `interaction_watermark` = `interaction_id` lớn nhất, `parameters` = toàn bộ cấu hình).
2. Nạp tương tác hiển thị: TRAIN + VALIDATION của dataset (+ tương tác APP/SIMULATOR ≤ watermark nếu không có `--no-online`).
3. Huấn luyện MF (5.4): TRAIN (+ Online) với early stopping trên VALIDATION → refit trên mọi rating hiển thị; lưu `svd_model.npz`, `config.json`; model run COMPLETED kèm RMSE.
4. Đặc trưng phim (5.2): $Q(i)$, popularity, novelty, cổng chất lượng, `cf_baseline`.
5. Thống kê thể loại, $P_0(g)$, Jaccard thể loại.
6. Độ tương đồng ITEM_CF và CONTENT (5.5).
7. Hồ sơ thể loại của mọi người dùng có tương tác hiển thị (kèm onboarding).
8. Ghi đặc trưng, láng giềng, hồ sơ bằng `COPY`.
9. Sinh hai pool cho từng người dùng (generation `OFFLINE`, chiến lược CF hoặc COLD_START), ghi theo lô 500 người dùng.
10. Lưu thống kê, đánh dấu COMPLETED; **kích hoạt snapshot trong một transaction** (tắt snapshot cũ, bật snapshot mới). Lỗi ở bất kỳ bước nào → FAILED kèm `error_message`, snapshot cũ vẫn phục vụ. `--cleanup N` xóa (cascade) snapshot cũ, giữ N bản gần nhất.

Snapshot đang hoạt động (#4, cấu hình chọn ở mục 7.7): 549.479 tương tác hiển thị (gồm 10 tương tác Online); mô hình 5.941 người dùng × 3.613 phim; 160.719 cạnh ITEM_CF + 194.080 cạnh CONTENT; 1.373 phim đạt cổng chất lượng; mỗi người dùng 800 Preference + 284,8 Exploration (trung bình); 291 giây. Snapshot #2 (cấu hình ban đầu) được giữ để quay lui; #1 và #3 là hai snapshot sạch dùng cho đánh giá ở mục 7.8.

### 6.2. Online — yêu cầu gợi ý (`GET /recommendations`)

```text
1. Xác định người dùng qua JWT
2. EngineCache.get() → snapshot active (Catalog + MF); không có → HTTP 503
3. Generation hiện hành của người dùng; chưa có → sinh ngay (ON_DEMAND, COLD_START hoặc FOLD_IN)
4. Phiên ACTIVE hợp lệ tại thời điểm yêu cầu, hoặc mở phiên mới (khóa hàng người dùng khi tạo);
   đồng bộ pool phiên nếu generation/snapshot đã đổi
5. Nạp Preference Pool, pool phiên, trạng thái phiên; láng giềng của các phim trong phiên (M4)
6. Tạo tập ứng viên (5.9.1) → S_P, S_E, S_S → Score → Top-N với suất bảo đảm
7. Ghi app.recommendation_logs + items (biến thể, độ trễ, thành phần điểm); commit
8. Trả về danh sách kèm α/β/γ, tóm tắt phiên, lý do, cờ is_new_since_last (so với lần gợi ý trước)
```

### 6.3. Online — ghi tương tác (`POST /interactions`, `/interactions/batch`)

```text
1. Kiểm tra: loại sự kiện; rating 0,5–5,0 bước 0,5 (chỉ RATING mới có rating);
   occurred_at không ở tương lai quá 5 phút; phim tồn tại; lô ≤ 500 (API) / ≤ 1.000 (nội bộ)
2. Mở transaction, khóa hàng core.users của người dùng
   (tuần tự hóa cùng người dùng, người dùng khác chạy song song)
3. Sắp lô theo occurred_at; chống trùng theo source_record_key (trong DB và trong lô)
4. Ghi core.interactions
5. Với từng tương tác mới, theo thứ tự thời gian:
     hết hạn phiên? → lưu phiên cũ, EXPIRED;  chưa có phiên → mở phiên (sao pool từ generation)
     tương tác trễ? → đánh dấu late, bỏ qua cập nhật phiên
     E ← session_signal;  cập nhật EMA;  ghi app.session_interactions
     should_refresh? → refresh_exploration (5.8), mark_refreshed
6. Lưu trạng thái phiên (session_version + 1), commit
7. Sau commit, xếp job nền:
     REFRESH_USER   nếu (COLD_START và ≥ 5 rating) hoặc (≥ 20 tương tác hiển thị mới so với generation)
     REFRESH_MOVIE_STATS nếu RATING cho phim chưa có latent factor
8. Trả về từng tương tác: duplicate?, session_id, late?, tín hiệu E, kết quả cập nhật pool
```

### 6.4. Background

Job nền (bảng ở mục 4.6) cập nhật dài hạn cho từng người dùng bằng fold-in, xử lý phim mới và tái tạo snapshot. Generation mới được dùng ngay ở yêu cầu kế tiếp; phiên đang mở tự nạp lại pool từ generation mới. Người dùng không bao giờ nhận kết quả kết hợp từ hai snapshot.

### 6.5. Tổng hợp các tình huống vận hành

| Tình huống | Luồng xử lý |
|---|---|
| Người dùng mới | Đăng ký → (tùy chọn) chọn thể loại → yêu cầu đầu tiên sinh generation COLD_START → trong phiên đầu M4 đã thích nghi qua $S_S$ và cập nhật pool → đạt 5 rating: `REFRESH_USER` fold-in → generation FOLD_IN cá nhân hóa, gửi thông báo |
| Người dùng cũ thêm 1 tương tác | Ghi → cập nhật EMA → (nếu đủ điều kiện) cập nhật pool phiên → yêu cầu kế tiếp tính lại với $\alpha_t/\beta_t$ mới và $S_S$ theo phim vừa tương tác. Preference Pool không sinh lại ngay |
| Người dùng thêm nhiều tương tác | Ghi lô trong một transaction, sắp theo thời gian, tự tách phiên, chống trùng; cập nhật dài hạn ở nền khi tích lũy ≥ 20 tương tác mới |
| Thêm phim mới | Mục 5.11 |
| Huấn luyện lại | `RUN_PIPELINE` tạo snapshot mới, kích hoạt nguyên tử; có thể quay lại snapshot cũ bằng `POST /pipelines/{id}/activate` |

---

## 7. Phương pháp đánh giá

### 7.1. Tổng quan

Hệ thống được đánh giá ở sáu tầng bổ sung cho nhau:

| Tầng | Câu hỏi | Phương pháp | Mục |
|---|---|---|---|
| Mô hình CF | Mô hình dự đoán rating có chính xác không? | RMSE trên VALIDATION, chọn siêu tham số, early stopping | 7.3 |
| Gợi ý Top-N (Offline) | Từng thành phần (khám phá, cập nhật phiên, xếp hạng thích nghi) đóng góp gì? | Giao thức theo thời gian trên TEST, so sánh M1–M4 với cùng ứng viên và mục tiêu | 7.4–7.8 |
| Hành vi hệ thống | Hệ thống có vận hành đúng trong các tình huống thực tế? | 4 kịch bản mô phỏng phát lại dữ liệu chưa từng thấy | 7.9 |
| Vận hành Online | Gợi ý có được người dùng tương tác không, độ trễ bao nhiêu? | Nhật ký gợi ý + dashboard | 7.10 |
| Tham số | Mỗi tham số có bằng chứng không, giá trị nào tốt nhất? | Nghiên cứu tham số trên VALIDATION (quét, mô phỏng, phân tích dữ liệu), xác nhận một lần trên TEST | 7.7 |
| Phần mềm | Mã có đúng đặc tả không? | Test tự động (unit + integration) | 7.11 |

### 7.2. Chia dữ liệu theo thời gian của từng người dùng

#### 7.2.1. Vì sao không chia theo thời gian toàn cục

Phiên bản đầu `ml1m-v1` chia theo thời gian **toàn cục** 50/10/10/30. Vì khoảng 90% rating MovieLens 1M phát sinh trong năm 2000 và mỗi người dùng thường đánh giá dồn trong vài ngày, cách chia này khiến 864/894 người dùng TEST (96,6%) **không có dữ liệu TRAIN** — Collaborative Filtering gần như không thể đánh giá cá nhân hóa. Chia ngẫu nhiên cũng không phù hợp vì rò rỉ tương lai vào quá khứ và không mô phỏng được phiên.

Nguồn: các khảo sát về giao thức đánh giá theo thời gian [56][57] chỉ ra cách chia ảnh hưởng mạnh tới kết quả và chia ngẫu nhiên làm rò rỉ thông tin tương lai; Ji và cộng sự phân tích rò rỉ dữ liệu trong đánh giá Offline [58]. Chia theo dòng thời gian của từng người dùng là giao thức "leave-future-out" theo người dùng trong phân loại của [56].

#### 7.2.2. Chiến lược PER_USER_CHRONOLOGICAL (`ml1m-v2`)

Thuật toán ([dataset_builder.py](src/recommendation/data/dataset_builder.py)), chỉ áp dụng cho tương tác nguồn MOVIELENS:

```text
1. Chọn ngẫu nhiên 100 người dùng giữ lại (seed 42): toàn bộ tương tác → SIMULATION
   (dùng cho kịch bản người dùng mới và đánh giá cold-start; hệ thống chưa từng thấy họ)
2. Với mỗi người dùng còn lại có n tương tác, sắp theo (occurred_at, interaction_id):
       n_sim   = round_half_up(0,30 · n)
       n_rest  = n − n_sim
       n_train = max(round_half_up(0,70 · n_rest), min(n_rest, 1))
       n_val   = min(round_half_up(0,10 · n_rest), n_rest − n_train)
       n_test  = n_rest − n_train − n_val
   Gán theo vị trí trên dòng thời gian:  TRAIN < VALIDATION < TEST < SIMULATION
3. Ghi ml.dataset_versions (split_config: tỷ lệ, seed, số lượng thực tế, danh sách người dùng giữ lại)
   và ml.dataset_interactions (mỗi tương tác thuộc đúng một split — khóa chính bảo đảm)
```

Ví dụ người dùng có 20 rating (mức tối thiểu của MovieLens 1M): SIMULATION 6 rating gần nhất; 14 rating còn lại → TRAIN 10, VALIDATION 1, TEST 3.

Kết quả:

| Split | Số tương tác | Tỷ lệ | Vai trò |
|---|---:|---:|---|
| TRAIN | 480.522 | 48,0% | Học mô hình |
| VALIDATION | 68.947 | 6,9% | Chọn siêu tham số, số vòng ALS |
| TEST | 136.652 | 13,7% | Chỉ dùng để đánh giá |
| SIMULATION | 314.088 | 31,4% | Chỉ dùng để phát lại trong mô phỏng |

TRAIN + VALIDATION là dữ liệu *hiển thị* của snapshot (quy tắc hiển thị, mục 3.3.3). Cách chia bảo đảm: mọi người dùng TEST đều có lịch sử TRAIN; mô hình luôn dự đoán *tương lai* của chính người dùng; phần SIMULATION nằm sau TEST nên việc phát lại không làm rò rỉ dữ liệu đánh giá.

### 7.3. Đánh giá mô hình Collaborative Filtering

Chỉ số: sai số căn bậc hai trung bình trên VALIDATION (dự đoán cắt về $[0{,}5;5]$):

$$
RMSE=\sqrt{\frac{1}{|V|}\sum_{(u,i)\in V}\big(\mathrm{clip}(\hat r_{ui})-r_{ui}\big)^2}
$$

Quy trình: huấn luyện trên TRAIN, theo dõi RMSE VALIDATION sau mỗi vòng ALS; dừng sớm khi 2 vòng liên tiếp không cải thiện; giữ tham số tốt nhất; refit trên TRAIN + VALIDATION với đúng số vòng tốt nhất. Lịch sử RMSE từng vòng lưu trong `svd_model.npz` và `ml.pipeline_runs.stats.mf_history`. RMSE là thước đo độ chính xác dự đoán chuẩn của Collaborative Filtering [59]; nghiên cứu tham số đầy đủ cho MF ở mục 7.7.6.

| Mô hình (trong pipeline, học TRAIN để chọn số vòng) | k, λ, λ_bu, λ_bi | RMSE VALIDATION tốt nhất | Vòng |
|---|---|---:|---:|
| Snapshot #1 (cấu hình ban đầu) | 64; 0,10; 10; 15 | 0,8853 | 16 |
| Snapshot #3 / #4 (cấu hình đã chọn) | 64; 0,10; **2**; 15 | 0,8836 / 0,8834 | 20 |

Lưới k × λ, các chuỗi bias, khởi tạo, seed, đường học 40 vòng và kiểm tra refit được thực hiện trong nghiên cứu tham số (mục 7.7.6) trên mô hình chỉ học TRAIN của thế giới tinh chỉnh (ít hơn 1.000 người dùng nên RMSE ở đó cao hơn một chút, ~0,891). RMSE cao hơn mức ~0,86 thường thấy với split ngẫu nhiên vì split theo thời gian khó hơn: phải dự đoán tương lai. RMSE chỉ đo chất lượng dự đoán rating; chất lượng *danh sách gợi ý* được đánh giá riêng ở 7.4.

### 7.4. Giao thức đánh giá Top-N cho M1–M4

Lệnh `python -m scripts.run_evaluation` hoặc `POST /models/evaluations` ([evaluator.py](src/recommendation/evaluation/evaluator.py)).

#### 7.4.1. Ý tưởng

Mô phỏng đúng tình huống sử dụng: người dùng mở ứng dụng với lịch sử đến hiện tại, tương tác vài phim đầu phiên, rồi hệ thống phải gợi ý đúng những phim họ **sẽ đánh giá cao tiếp theo**. Mọi biến thể dùng **chung** generation, chung trạng thái phiên và chung tập mục tiêu, nên khác biệt giữa các biến thể chỉ đến từ thành phần được thêm vào (ablation).

#### 7.4.2. Chọn người dùng

- **Người dùng TEST**: có ≥ 2 rating TEST và có vector trong mô hình đã huấn luyện. Mặc định lấy mẫu 1.500 người dùng (seed 42); `--max-users 0` đánh giá toàn bộ (5.940).
- **Người dùng mới**: 100 người dùng giữ lại (chưa từng xuất hiện trong huấn luyện).
- Phân đoạn theo kích thước lịch sử (mục 7.6).

#### 7.4.3. Thủ tục cho mỗi người dùng

```text
H    ← tương tác hiển thị (TRAIN + VALIDATION; không có tương tác Online)
T    ← rating TEST của u, sắp theo thời gian
c    ← min(5, ⌊|T| / 2⌋)
Ctx  ← T[1..c]                                   # ngữ cảnh phiên
Rel  ← {i ∈ T[c+1..] : r_ui ≥ 4}                  # phim liên quan; bỏ qua u nếu Rel = ∅

profile ← hồ sơ thể loại từ H;  excluded ← phim trong H
gen     ← build_generation(CF, vector đã huấn luyện của u)

state ← phiên mới, pool phiên ← Exploration Pool của gen
for (i, r, t) ∈ Ctx:                              # chạy đúng mã cập nhật phiên Online
    apply_event(state, E(r))
    if should_refresh(state): refresh_exploration(...); mark_refreshed(state)
as_of ← thời điểm sự kiện ngữ cảnh cuối cùng

for V ∈ {M1, M2, M3, M4}:
    C_V   ← Preference ∪ (Exploration ban đầu nếu V = M2; Exploration của phiên nếu V ∈ {M3, M4})
    Top10 ← rank(C_V, loại H ∪ Ctx, phiên = state nếu V ≥ M3, thời điểm = as_of)
    ghi nhận chỉ số (Top10, Rel) vào V, V|phân đoạn lịch sử, V|phân đoạn phiên
```

**Người dùng mới**: $H=\varnothing$, chuỗi = 35 rating SIMULATION đầu tiên, $c=5$ sự kiện ngữ cảnh, $Rel$ = các phim rating ≥ 4 trong 30 rating kế tiếp; generation COLD_START.

#### 7.4.4. Các bảo đảm của giao thức

- **Không rò rỉ**: lịch sử chỉ gồm TRAIN + VALIDATION; TEST/SIMULATION bị ẩn khi sinh ứng viên. Snapshot đánh giá phải được xây với `--no-online`; nếu snapshot có tương tác Online, báo cáo đặt `leakage_warning = true`.
- **Theo thời gian**: ngữ cảnh luôn đứng trước mục tiêu; điểm phiên tính với thời điểm sự kiện thật.
- **Cùng mã với Online**: dùng đúng `build_generation`, `apply_event`, `refresh_exploration`, `rank`.
- **Khác biệt so với Online**: không thêm ứng viên phim mới (không có phim mới trong dữ liệu đánh giá).
- **Lưu trữ**: kết quả thành `ml.model_runs` (`model_name = evaluation`, kèm giao thức và tham số ranking) và file `artifacts/evaluations/evaluation_<id>.json`.

### 7.5. Các chỉ số

Gọi $L_u$ là danh sách Top-K ($K=10$) của người dùng $u$, $Rel_u$ là tập phim liên quan, $i_p$ là phim ở vị trí $p$.

**Độ chính xác**

$$
Recall@K=\frac{|L_u\cap Rel_u|}{|Rel_u|}\qquad
HitRate@K=\mathbb 1\big[L_u\cap Rel_u\neq\varnothing\big]
$$

$$
NDCG@K=\frac{DCG@K}{IDCG@K},\quad DCG@K=\sum_{p=1}^{K}\frac{\mathbb 1[i_p\in Rel_u]}{\log_2(p+1)},\quad IDCG@K=\sum_{p=1}^{\min(|Rel_u|,K)}\frac{1}{\log_2(p+1)}
$$

NDCG thưởng cho việc đặt phim liên quan ở vị trí cao. Nguồn: NDCG của Järvelin & Kekäläinen [60]; Recall@K và Hit rate trên giao thức Top-N theo Cremonesi và cộng sự [4].

**Chất lượng tập ứng viên**

$$
CandidateRecall=\frac{|C_V\cap Rel_u|}{|Rel_u|}
$$

Đo giới hạn trên của tầng sinh ứng viên: phim liên quan không có trong tập ứng viên thì không thể được gợi ý. Với M1, $C_V$ là Preference Pool; M2 thêm Exploration Pool ban đầu; M3/M4 thêm Exploration Pool của phiên. Đây là cách đánh giá tầng sinh ứng viên của kiến trúc hai tầng [31].

**Đa dạng và mới lạ**

$$
ILD=1-\frac{2}{K(K-1)}\sum_{p<q}\frac{|G(i_p)\cap G(i_q)|}{|G(i_p)\cup G(i_q)|}\qquad
Novelty=\frac1K\sum_{p=1}^{K}Nov(i_p)
$$

$$
Coverage=\frac{\big|\bigcup_u L_u\big|}{|\text{danh mục}|}\qquad
Personalization=1-\frac{1}{|\mathcal P|}\sum_{(u,v)\in\mathcal P}\frac{|L_u\cap L_v|}{|L_u\cup L_v|}
$$

$\mathcal P$ là 3.000 cặp người dùng ngẫu nhiên (seed 42). Coverage cho biết hệ thống có tập trung vào một nhóm nhỏ phim phổ biến không; Personalization cho biết danh sách giữa các người dùng khác nhau đến đâu.

Nguồn: ILD (độ đa dạng nội danh sách) theo Ziegler và cộng sự [36] và Smyth & McClave [61], ở đây khoảng cách giữa hai phim là $1-$Jaccard thể loại; Novelty trung bình self-information và Personalization (1 − độ chồng lấn trung bình giữa danh sách của hai người dùng) theo Zhou và cộng sự [10] — bản gốc dùng tỷ lệ phần tử chung $|L_u\cap L_v|/K$, ở đây dùng Jaccard; Coverage theo Herlocker và cộng sự [59] và Ge và cộng sự [34].

**Khám phá và hiệu năng**

| Chỉ số | Định nghĩa |
|---|---|
| Exploration share | Tỷ lệ phim không thuộc Preference Pool trong Top-K |
| Exploration hits | Số phim khám phá trong Top-K thuộc $Rel_u$ |
| Rank latency | Thời gian gọi hàm xếp hạng (ms): trung bình và p95 |

**Tổng hợp**: các chỉ số theo người dùng lấy trung bình (macro) trong mỗi khóa `biến thể`, `biến thể|phân đoạn lịch sử`, `biến thể|phân đoạn phiên`; Coverage và Personalization tính trên toàn bộ danh sách thuộc khóa đó.

### 7.6. Phân đoạn

| Phân đoạn | Định nghĩa | Mục đích |
|---|---|---|
| `new_users(no_history)` | 100 người dùng giữ lại, không lịch sử | Cold-start người dùng |
| `few_interactions(<50)` | Lịch sử < 50 tương tác | Người dùng ít dữ liệu |
| `medium_interactions(50-200)` | 50–200 | |
| `many_interactions(>200)` | > 200 | Người dùng nhiều dữ liệu |
| `context_no_refresh` | Phiên có tương tác nhưng chưa kích hoạt cập nhật pool | Tác động của $S_S$ khi pool chưa đổi |
| `context_refreshed` | Phiên đã cập nhật Exploration Pool | Tác động của cập nhật pool |

Trường hợp phiên chưa có tương tác mới tương ứng với M3/M4 trùng M2 theo định nghĩa ($S_t=0$, $n_t=0$).

### 7.7. Thực nghiệm tham số: bằng chứng cho từng tham số

Mỗi tham số của `RecommenderConfig` (66 tham số trong 9 nhóm) đều gắn với một bằng chứng: quét độ nhạy, mô phỏng, phân tích dữ liệu, hoặc — với số ít tham số vận hành/sản phẩm không ảnh hưởng điểm gợi ý — lý do thiết kế. Kết quả được trực quan hóa ở tab quản trị **Thực nghiệm tham số** (`/admin/experiments`) và lưu trong `ml.model_runs` (`model_name = parameter_study`) cùng file `artifacts/experiments/parameter_study_<id>.json` ([experiments.py](src/recommendation/evaluation/experiments.py)).

```text
python -m scripts.run_experiments        # ~1,5 giờ trên 2 tiến trình: quét, mô phỏng, phân tích, MF
python -m scripts.validate_combination   # kiểm tra mọi thay đổi đề xuất cùng lúc trên VALIDATION
python -m scripts.confirm_parameters     # snapshot sạch với cấu hình mới + xác nhận ghép cặp trên TEST (một lần)
```

#### 7.7.1. Giao thức tinh chỉnh trên VALIDATION

Chọn tham số bằng TEST rồi báo cáo trên chính TEST làm kết quả bị lạc quan (phiên bản trước của mục này quét trên TEST nên chỉ dùng để xem xu hướng). Nghiên cứu tham số vì vậy dựng lại đúng trạng thái của hệ thống **lùi một bước thời gian** ([tuning.py](src/recommendation/evaluation/tuning.py)) — quy trình train/validation/test chuẩn [25]:

| Thành phần | Snapshot dùng để báo cáo (mục 7.4) | Thế giới tinh chỉnh |
|---|---|---|
| Mô hình MF | TRAIN + VALIDATION (refit) | chỉ TRAIN, dừng sớm trên VALIDATION, không refit |
| Chất lượng phim, thống kê thể loại, láng giềng ITEM_CF/CONTENT, hồ sơ | TRAIN + VALIDATION | chỉ TRAIN |
| Lịch sử $H$ của người dùng | TRAIN + VALIDATION | TRAIN |
| Chuỗi phát lại (ngữ cảnh rồi mục tiêu) | TEST | VALIDATION |
| Người dùng mới | 100 người dùng giữ lại (SIMULATION) | 1.000 người dùng ngẫu nhiên bị tách khỏi TRAIN ("người dùng mới mô phỏng"): 35 rating đầu tiên của TRAIN + VALIDATION |
| Phim mới | — | thế giới phụ: 200 phim có 20–300 rating bị xóa toàn bộ rating TRAIN, vào hệ thống như phim thêm sau snapshot |

Thế giới chính có 398.726 rating TRAIN, 57.204 rating VALIDATION và 4.875 ca người dùng có ≥ 2 rating VALIDATION; mọi điểm quét dùng **cùng một mẫu 2.500 ca** (seed 42), nên hai cấu hình được so sánh **ghép cặp** trên cùng người dùng. TEST và 100 người dùng giữ lại thật chỉ được dùng một lần ở bước xác nhận (7.7.8). Thủ tục cho mỗi ca giống hệt 7.4.3 và chạy đúng mã Online (`build_generation`, `apply_event`, `should_refresh`/`refresh_exploration`, `rank`), qua lõi dùng chung [protocol.py](src/recommendation/evaluation/protocol.py).

Năm loại bằng chứng:

1. **Quét một tham số mỗi lần** (one-at-a-time [63]) quanh cấu hình hiện tại, thêm lưới 2 chiều ρ × α_min để thấy tương tác giữa hai tham số của lịch trọng số.
2. **Mô phỏng** cho tham số mà MovieLens không có dữ liệu trực tiếp: ẩn điểm của sự kiện thành VIEW / LIKE / DISLIKE (vector người dùng fold-in lại từ phần rating còn lại); onboarding giả lập; ngưỡng chuyển cold start → fold-in; làm mới hồ sơ dài hạn; phim mới.
3. **Phân tích dữ liệu** cho ngưỡng dựa trên phân bố (khoảng nghỉ giữa hai tương tác, $\widetilde P$, Jaccard thể loại, độ ổn định trung bình rating, giá trị kỳ vọng của tín hiệu).
4. **MF** trên RMSE VALIDATION (lưới k × λ, bias, khởi tạo, seed, đường học 40 vòng, refit).
5. **Tham số vận hành / sản phẩm** (không tham gia tính điểm): nêu lý do thiết kế.

#### 7.7.2. Quy tắc chọn giá trị

- **Chỉ số chính**: NDCG@10 của M4 — biến thể chạy thật.
- **Ràng buộc thiết kế** (một giá trị vi phạm thì bị loại): tỷ lệ phim khám phá trong Top-10 ≥ 20%; Novelty và Catalog coverage không thấp hơn cấu hình hiện tại quá 5% — biên *không suy giảm* (non-inferiority) [64]; ≥ 2 suất khám phá và ≥ 1 suất phim mới (yêu cầu sản phẩm).
- **Quyết định**: chọn giá trị có NDCG@10 cao nhất trong các giá trị hợp lệ; chỉ **đổi** khi khoảng tin cậy của chênh lệch NDCG@10 ghép cặp (so với giá trị hiện tại, cùng người dùng) [62] **sau hiệu chỉnh Bonferroni** cho $m$ giá trị được thử trong lượt quét không chứa 0 — mức tin cậy $1-0{,}05/m$, tức $z=\Phi^{-1}(1-0{,}025/m)$; ngược lại **giữ** giá trị hiện tại. Hiệu chỉnh là dạng bảo thủ của kiểm định Dunnett (so nhiều nghiệm thức với một đối chứng) [66] và giữ xác suất đổi nhầm một tham số ≤ 5%: nghiên cứu thử ~200 cặp giá trị, nên không hiệu chỉnh sẽ có khoảng 10 kết quả "có ý nghĩa" chỉ do ngẫu nhiên.
- **Hai vòng (tìm kiếm theo tọa độ)**: vòng 1 quét quanh cấu hình ban đầu; vòng 2 quét lại *mọi* tham số quanh cấu hình đã chấp nhận ở vòng 1, vì một thay đổi lớn (ρ) làm đổi vai trò của các tham số khác. Bằng chứng hiển thị cho mỗi giá trị cuối cùng là lượt quét của vòng 2 — giá trị đó được so với các giá trị lân cận khi mọi tham số khác đã ở giá trị cuối. Lưới ρ × α_min chỉ minh họa tương tác, không tự quyết định giá trị.
- **MF**: RMSE VALIDATION; chênh lệch < 0,001 coi là hòa và được phân xử bằng NDCG@10 (mục tiêu của hệ thống là danh sách, không phải điểm dự đoán); bias và khởi tạo chỉ đổi khi RMSE giảm ≥ 0,001 **và** NDCG@10 không giảm có ý nghĩa thống kê.
- **Ngưỡng fold-in**: chỉ đổi khi ở ngưỡng hiện tại fold-in kém cold start có ý nghĩa thống kê, hoặc ở ngưỡng nhỏ hơn fold-in tốt hơn có ý nghĩa thống kê.
- Vì quét từng tham số bỏ qua tương tác giữa các tham số, **mọi thay đổi được kiểm tra cùng lúc** trên toàn bộ ca VALIDATION trước khi xác nhận trên TEST (7.7.8).

#### 7.7.3. Kết quả quét độ nhạy

Hai vòng chạy 312 + 320 tác vụ (70 + 80 phút trên 2 tiến trình, không tác vụ nào lỗi; `ml.model_runs` #56 và #57). Ở cấu hình ban đầu, M4 đạt NDCG@10 = 0,0421 trên mẫu VALIDATION (M1: 0,0250). **11 tham số được đổi**; 55 tham số còn lại giữ nguyên vì không giá trị thay thế nào tốt hơn có ý nghĩa thống kê sau hiệu chỉnh, hoặc giá trị tốt hơn vi phạm ràng buộc thiết kế:

| Tham số | Ban đầu → cuối | Vòng | Tập đánh giá | Δ NDCG@10 [KTC đã hiệu chỉnh] | Ghi chú |
|---|---|---:|---|---|---|
| ρ | 0,1 → **1** | 1 | người dùng có lịch sử | **+0,0287 (+68%)** [+0,0217; +0,0356] | Coverage 0,307 → 0,358; vòng 2: ρ = 2 hay 5 không hơn ρ = 1 (+0,0004 / +0,0003, KTC chứa 0) |
| α_min | 0,3 → **0,1** | 2 | người dùng có lịch sử | +0,0014 (+1,8%) [+0,0001; +0,0026] | α_min = 0 cho kết quả trùng 0,1 (sàn không chạm tới trong phiên ≤ 5 sự kiện) → chọn giá trị gần giá trị cũ |
| γ | 0,15 → **0,1** | 2 | người dùng có lịch sử | +0,0014 (+1,8%) [+0,0001; +0,0027] | γ = 0 và 0,05 cho NDCG cao hơn nhưng làm Novelty giảm 8,4% / 5,8% so với ban đầu → bị loại |
| Ngưỡng E = −1 | r ≤ 2,5 → **r ≤ 1,5** | 1 | người dùng có lịch sử | +0,0008 (+2%) [+0,0001; +0,0016] | 2★ thành tín hiệu trung tính trong phiên |
| E(VIEW) | 0,5 → **1** | 1 | mô phỏng VIEW | +0,0031 (+7,6%) [+0,0014; +0,0047] | mục 7.7.5 |
| Kích thước Exploration Pool | 200 → **400** | 1 | người dùng có lịch sử | +0,0013 (+3%) [+0,0004; +0,0021] | vòng 2: 600 không hơn 400 (+0,0003, KTC chứa 0); thời gian xếp hạng +0,3 ms |
| Trọng số chất lượng cold start | 0,6 → **0,2** | 1 | 1.000 người dùng mới mô phỏng | +0,0034 (+3,2%) [+0,0007; +0,0061] | 0 bị loại (Novelty −5,5%) |
| Số phim mới làm ứng viên | 20 → **5** | 1 | thế giới phim mới | +0,0019 (+5,3%) [+0,0006; +0,0031] | mục 7.7.5 |
| Trọng số cạnh CONTENT | 0,5 → **0,25** | 1 | thế giới phim mới | +0,0023 (+6,5%) [+0,0010; +0,0037] | 0 bị loại (Coverage −7%) |
| Thang năm CONTENT | 10 → **2** | 1 | thế giới phim mới | +0,0017 (+4,7%) [+0,0004; +0,0030] | |
| λ_bu | 10 → **2** | 2 | MF (RMSE VALIDATION) | RMSE 0,89098 → 0,88937; NDCG@10 +0,0001 [−0,0015; +0,0017] | mục 7.7.6 |

Ở vòng 2 (cấu hình đã gồm 8 thay đổi của vòng 1, M4 đạt NDCG@10 = 0,0742), **mọi** giá trị cuối đều tốt nhất hoặc không thua có ý nghĩa thống kê so với các giá trị lân cận. Bảng tóm tắt vòng 2 theo nhóm (✗ = vi phạm ràng buộc; đầy đủ số liệu và biểu đồ ở tab quản trị):

| Nhóm | Tham số (giá trị thử) | Giá trị cuối | Tốt nhất hợp lệ, Δ NDCG@10 [KTC đã hiệu chỉnh] |
|---|---|---|---|
| Xếp hạng | ρ (0✗, 0,05, 0,1, 0,2, 0,3, 0,5, 1, 2, 5) | 1 | 2: +0,0004 [−0,0010; +0,0019] → giữ |
| | Số suất khám phá (0✗, 1✗, 2, 3, 4) | 2 | 2; 3 suất: −0,0020, 4 suất: −0,0043 (đổi lấy Novelty +5% / +10%) |
| | ε (10⁻⁹, 10⁻⁶, 10⁻³) | 10⁻⁶ | không đổi kết quả |
| | Lưới ρ × α_min (4 × 4) | ρ = 1, α_min = 0,1 | ô tốt nhất; α_min = 0,5 bị loại; chỉ minh họa |
| Phiên | Thời gian chờ hết phiên, có tách phiên (15, 30, 60, 120, 240, ∞ phút) | 60 | ∞: +0,0003 [−0,0001; +0,0007] → giữ |
| | Chu kỳ bán rã (5, 15, 30, 60, 120, ∞ phút) | 30 | không khác biệt |
| | β EMA (0,3 … 0,9) | 0,7 | 0,5: +0,0004 [−0,0006; +0,0014] |
| | Tích cực tối thiểu (1, 2, 3, 4, 6) | 2 | 1: +0,0011 [−0,0006; +0,0029] |
| | Thay đổi tối thiểu (0,05 … 0,5) | 0,25 | 0,05: +0,0001 [−0,0001; +0,0002] |
| | Số phim thay tối đa (5 … 80) | 30 | 80: +0,0008 [−0,0006; +0,0022] |
| | Số thể loại nóng (1 … 6) | 3 | 1: +0,0004 [−0,0005; +0,0013] |
| | Sàn nhóm (0 … 1) | 0,5 | 0,25: +0,0001 [−0,0001; +0,0002] |
| | η (0 … 1) | 0,3 | 0: +0,0013 [−0,0001; +0,0027] |
| Tín hiệu | Ngưỡng E = +1 (r ≥ 3✗, 3,5, 4,5) | 3,5 | r ≥ 3 cho NDCG cao hơn nhưng Novelty −7%; r ≥ 4,5: −0,0214 |
| | Ngưỡng E = −1 (1,5, 2,5, 3) | 1,5 | tốt nhất |
| Pool | Preference Pool (200✗, 400✗, 600✗, 800, 1.000, 1.500✗) | 800 | 1.000: +0,0015 [−0,0008; +0,0037]; pool nhỏ làm giảm Novelty, 1.500 đẩy tỷ lệ khám phá < 20% |
| | Exploration Pool (50 … 800) | 400 | 600: +0,0003 [−0,0005; +0,0012] |
| | Tỷ lệ nhóm (7 phương án) | 40/40/20 | 34/33/33: +0,0004 [−0,0004; +0,0012] |
| | Trọng số $(a,b,c)$ của $Score_E$ (9 phương án) | 0,5/0,3/0,2 | 0/1/0: +0,0010 [−0,0004; +0,0023]; chỉ dùng mới lạ (0/0/1): −0,0031 có ý nghĩa |
| | Ngưỡng Adjacent (0,04 … 0,15) / Distant (0,01 … 0,06) | 0,08 / 0,04 | 0,04: +0,0006 / 0,02: +0,0002, KTC chứa 0 |
| | Thể loại Unexplored dự phòng (1 … 8) | 3 | không khác biệt |
| Hồ sơ | $k$ smoothing (0 … 50) | 5 | 50: +0,0017 [−0,0002; +0,0036] |
| | Tương tác tối thiểu (1 … 10) | 3 | 10: +0,0011 [−0,0007; +0,0029] |
| | Ngưỡng INTERESTED (0,2 … 0,5) | 0,35 | 0,5: +0,0018 [−0,0002; +0,0037] |
| | Ngưỡng DISINTERESTED (−0,2 … 0,2) | 0,10 | không khác biệt |
| Chất lượng | $m$ (0, 10, 25, 50, 100✗, 200✗) | 50 | 0: +0,0009 [−0,0009; +0,0026]; $m$ ≥ 100 làm Novelty giảm > 5% |
| | Số rating tối thiểu (5, 10, 20, 50✗, 100✗) | 20 | tốt nhất |
| | $Q$ tối thiểu (3 … 3,75, 4✗) | 3,5 | 3: +0,0006 [−0,0016; +0,0028]; $Q\ge4$ đẩy tỷ lệ khám phá < 20% |
| Tương đồng | Shrinkage (0, 10, 25, 50✗, 100✗, 200✗) | 25 | tốt nhất; ≥ 50 làm Novelty giảm > 5% |
| | Người dùng chung tối thiểu (1, 3, 5, 10, 20✗) | 3 | 5: +0,0002 [−0,0002; +0,0005] |
| | Top-K láng giềng (10, 20, 50, 100✗) | 50 | tốt nhất |
| CF | Rating tối thiểu trong Preference Pool (0 … 50) | 10 | 50: +0,0019 [−0,0008; +0,0046] |

**Diễn giải.** (1) ρ là tham số quan trọng nhất: tín hiệu phiên của MovieLens dự đoán rất tốt các rating kế tiếp (người dùng chấm theo đợt, các phim liên tiếp giống nhau), nên tin vào phiên sớm hơn tăng NDCG@10 tới 68%; hiệu quả bão hòa từ ρ ≈ 1. (2) γ và số suất khám phá điều khiển đánh đổi chính xác ↔ khám phá: giảm chúng tăng NDCG nhưng giảm Novelty; γ = 0,1 là giá trị nhỏ nhất còn giữ Novelty trong biên 5%, và 2 suất là yêu cầu thiết kế (3–4 suất làm NDCG giảm có ý nghĩa). (3) Hồ sơ, chất lượng, tương đồng và các tham số cập nhật trong phiên đều nằm trên vùng phẳng: không giá trị thay thế nào tốt hơn có ý nghĩa — bằng chứng rằng các giá trị thiết kế ban đầu đã hợp lý và kết quả không nhạy với chúng. (4) Nhiều giá trị "tốt hơn" về NDCG bị loại vì làm danh sách phổ biến hơn (Novelty giảm > 5%): $m$ lớn, shrinkage lớn, Preference Pool nhỏ, ngưỡng E dương thấp — đúng vai trò của ràng buộc không suy giảm.

#### 7.7.4. Phân tích dữ liệu (ngưỡng dựa trên phân bố)

Tính trên rating TRAIN của thế giới tinh chỉnh; tab quản trị vẽ đầy đủ các phân bố.

**Khoảng nghỉ giữa hai rating liên tiếp → thời gian chờ hết phiên.** 393.786 khoảng: 90,8% dưới 1 phút, 7,8% từ 1–5 phút, phân vị 99 là 8,7 phút; chỉ 0,65% dài hơn 60 phút. Người dùng MovieLens chấm điểm theo từng đợt dồn dập, và số phiên gần như không đổi khi ngưỡng nằm trong vùng phẳng 45 phút – 8 giờ:

| Ngưỡng | 5 ph | 10 ph | 15 ph | 30 ph | 45 ph | **60 ph** | 90 ph | 2 giờ | 4 giờ | 8 giờ | 24 giờ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Số phiên | 10.431 | 8.649 | 8.134 | 7.727 | 7.577 | **7.497** | 7.386 | 7.305 | 7.115 | 6.971 | 6.488 |
| Đổi so với mức trước | | −17,1% | −6,0% | −5,0% | −1,9% | −1,1% | −1,5% | −1,1% | −2,6% | −2,0% | −6,9% |

Đáy của mật độ khoảng nghỉ trên thang log nằm quanh 6 giờ — đúng dạng hai đỉnh mà Halfaker và cộng sự mô tả [38]. Mọi ngưỡng trong vùng phẳng cho cùng một cách tách phiên (chênh ≤ 7%), nên dữ liệu không phân biệt được 60 phút với 4 giờ; ngưỡng 60 phút được giữ vì nằm trong vùng này, trùng khuyến nghị ~1 giờ của [38], và phiên ngắn hơn giúp hệ thống bỏ ý định cũ nhanh hơn khi người dùng quay lại. Lượt quét `timeout` (có tách phiên như Online) ở 7.7.3 kiểm tra trực tiếp ảnh hưởng tới NDCG.

**Tuổi của sự kiện ngữ cảnh → chu kỳ bán rã.** Tại thời điểm gợi ý, sự kiện ngữ cảnh có tuổi trung vị 0 phút (cùng đợt chấm), p90 1,6 phút; chỉ 1,7% cũ hơn 60 phút. Hệ số suy giảm trung bình là 0,92 / 0,96 / 0,97 / 0,98 / 0,98 với chu kỳ bán rã 5 / 15 / 30 / 60 / 120 phút, nên trên dữ liệu Offline tham số này hầu như không đổi kết quả (lượt quét xác nhận); 30 phút (một nửa thời gian chờ hết phiên) được giữ để sự kiện đầu của một phiên dài 60 phút vẫn còn ¼ trọng số.

**Phân bố $\widetilde P_u(g)$ → hai ngưỡng phân loại.** 24.061 cặp người dùng–thể loại đã đủ dữ liệu: phân vị 10 = 0,105, trung vị 0,373, phân vị 90 = 0,593. Ngưỡng DISINTERESTED 0,10 ≈ phân vị 10 (9,7% cặp), ngưỡng INTERESTED 0,35 ≈ trung vị (54,9% cặp đạt). Mỗi người dùng trung bình có 5,3 thể loại INTERESTED, 3,4 WEAK_INTEREST, 0,9 DISINTERESTED và 8,4 UNKNOWN — đủ thể loại UNKNOWN cho nhóm Unexplored và đủ thể loại "quan tâm" làm gốc cho nhóm Adjacent.

**Jaccard giữa 153 cặp thể loại → ngưỡng Adjacent/Distant.** Trung vị 0,010, phân vị 75 = 0,032, phân vị 90 = 0,089; cặp gần nhất là Animation–Children's (0,309), Action–Adventure (0,195), Adventure–Children's (0,179), Animation–Musical (0,171), Action–Sci-Fi (0,159). Ngưỡng Adjacent 0,08 chỉ giữ 11,8% cặp gần nhất; ngưỡng Distant 0,04 bao 81% cặp. Kết quả: mỗi người dùng có trung bình 3,6 thể loại kề và 6,1 thể loại xa.

**Độ tin cậy của điểm trung bình → cổng chất lượng và $m$.** Lấy mẫu con từ phim có ≥ 200 rating, sai số tuyệt đối của trung bình mẫu so với trung bình đầy đủ là 0,35★ với 5 rating, 0,23★ với 10, **0,155★ với 20** (p90 0,31★), 0,095★ với 50. Dùng $Q_m(i)$ để *dự đoán* rating VALIDATION thì $m$ tối ưu ≈ 2 (RMSE 0,988; $m=50$ cho 1,009), khớp ước lượng empirical Bayes $m^*=\sigma^2_{trong}/\sigma^2_{giữa}=0{,}935/0{,}332=2{,}8$ — tức $m=50$ thận trọng hơn mức tối ưu cho dự đoán, đúng vai trò "cổng an toàn" của $Q$. Với cổng hiện tại (≥ 20 rating, $Q\ge3{,}5$) có 1.348 phim đạt và thể loại ít nhất vẫn còn 23 phim (Fantasy); siết lên $Q\ge3{,}75$ hoặc ≥ 100 rating làm một thể loại chỉ còn 7 phim (Fantasy hoặc Documentary), không đủ để nhóm khám phá trải đều thể loại. Quyết định cuối cùng của ba tham số chất lượng dựa trên lượt quét NDCG (7.7.3).

**Giá trị kỳ vọng của tín hiệu → trọng số tín hiệu ngầm.** Trên phân bố rating TRAIN (trung bình 3,674; 60,9% rating ≥ 4; 14,5% ≤ 2): một phim "đã xem nhưng chưa biết thích hay không" có kỳ vọng $\mathbb E[f]=+0{,}337$ và $\mathbb E[E]=+0{,}464$; một LIKE hiểu là "sẽ chấm ≥ 4★" có $\mathbb E[f\mid r\ge4]=+0{,}713$, DISLIKE hiểu là "≤ 2★" có $\mathbb E[f\mid r\le2]=-0{,}669$. Các con số này là cận tham chiếu cho mô phỏng ẩn rating ở 7.7.5.

#### 7.7.5. Mô phỏng cho tham số không có dữ liệu trực tiếp

**Tín hiệu ngầm (ẩn rating).** MovieLens chỉ có RATING, nên trọng số của VIEW/LIKE/DISLIKE được đo bằng cách *ẩn* điểm của một phần sự kiện và xem hệ thống dùng chúng tốt đến đâu:

| Mô phỏng | Giá trị thử | Kết quả | Quyết định |
|---|---|---|---|
| Sự kiện ngữ cảnh thành VIEW (không biết điểm) → $E$(VIEW) | 0✗, 0,25, 0,5, 0,75, 1 | NDCG@10 tăng đều theo giá trị: −0,0017 (0,25), mốc (0,5), +0,0011 (0,75), **+0,0031 (1)**; vòng 2 xác nhận 1 | **1**: trong phiên, phim vừa xem là tín hiệu tích cực đầy đủ — cách session-kNN coi mọi lượt xem/nhấp trong phiên [45][46]; $E=1$ cũng khiến VIEW được tính vào điều kiện cập nhật pool |
| 30% rating lịch sử thành VIEW (vector fold-in lại từ phần còn lại) → $f$(VIEW) | 0 … 1 | vùng phẳng: mọi khác biệt so với 0,25 có KTC chứa 0 | **0,25** (gần kỳ vọng dữ liệu +0,34 ở 7.7.4) |
| 30% rating lịch sử thành LIKE (≥ 4★) / DISLIKE (≤ 2★) → $f$ | ±0,5; ±0,7; ±0,85; ±1 | vùng phẳng (±0,5: +0,0003 [−0,0007; +0,0012]) | **±1** |

**Onboarding giả lập** (1.000 người dùng mới mô phỏng; thể loại "khai báo khi đăng ký" = tối đa 3 thể loại phổ biến nhất trong các phim được chấm ≥ 4★ ở 5 sự kiện đầu): số quan sát giả 0–10 cho NDCG@10 gần như trùng nhau (0,1150–0,1160) và điểm cộng $S_P$ 0,25–1 cũng vậy (0,1159–0,1160), còn $S_P$ = 0 làm Coverage giảm 7% → bị loại; với điểm cộng chọn pool, 0,3 tốt nhất trong các giá trị hợp lệ (0: 0,1112; 0,1: 0,1107; **0,3: 0,1159**), còn 0,5 và 1 nâng NDCG lên 0,121 nhưng làm danh sách phổ biến hơn (Novelty 0,227 → 0,214, −5,7%) → bị loại. Giữ 3 / 0,3 / 0,5.

**Ngưỡng chuyển cold start → fold-in** (518 người dùng mới mô phỏng có ≥ 50 rating; với mỗi $n$, so ghép cặp hai chiến lược trên 30 rating kế tiếp, cùng ngữ cảnh phiên):

| $n$ rating | 1 | 2 | 3 | **5** | 8 | 10 | 15 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NDCG@10 COLD_START | 0,0851 | 0,0899 | 0,1033 | 0,1253 | 0,1567 | 0,1723 | 0,1634 | 0,1542 |
| NDCG@10 FOLD_IN | 0,0853 | 0,0925 | 0,1041 | 0,1283 | 0,1603 | 0,1748 | 0,1703 | 0,1597 |
| Chênh lệch [KTC 95%] | +0,0002 [−0,0055; +0,0059] | +0,0026 [−0,0016; +0,0068] | +0,0008 [−0,0028; +0,0045] | +0,0031 [−0,0004; +0,0065] | +0,0036 [−0,0003; +0,0075] | +0,0025 [−0,0022; +0,0071] | **+0,0070** [+0,0025; +0,0114] | **+0,0055** [+0,0003; +0,0106] |

Fold-in không bao giờ kém cold start, nhưng chỉ tốt hơn *có ý nghĩa* từ khoảng 15 rating; không có bằng chứng buộc phải đổi ngưỡng nên **giữ 5** (chuyển sớm không gây hại, và cá nhân hóa sớm giúp người dùng mới thấy hệ thống thích nghi).

**Làm mới hồ sơ dài hạn sau $k$ tương tác** (người dùng VALIDATION; nhánh "cũ" giữ hồ sơ + vector trước $k$ rating mới — các phim đó vẫn bị loại khỏi danh sách như Online; nhánh "mới" cập nhật hồ sơ và fold-in):

| $k$ | 5 | 10 | **20** | 40 |
|---|---:|---:|---:|---:|
| Người dùng | 1.464 | 1.211 | 588 | 153 |
| Lợi ích NDCG@10 khi làm mới | −0,4% | −0,4% | −2,1% | +4,6% |
| KTC 95% của chênh lệch | [−0,0012; +0,0006] | [−0,0015; +0,0008] | [−0,0039; +0,0006] | [−0,0013; +0,0065] |
| Job nền / 1.000 tương tác | 200 | 100 | 50 | 25 |

Đến 40 tương tác mới, làm mới hồ sơ dài hạn không cải thiện danh sách có ý nghĩa — các tương tác gần đây đã được thành phần phiên ($S_S$, EMA) khai thác. Ngưỡng 20 vì vậy là lựa chọn về **chi phí và độ tươi** (50 job ~110–150 ms cho mỗi 1.000 tương tác; hồ sơ hiển thị ở tab "Thống kê của tôi" không quá cũ), không phải về độ chính xác; được **giữ**.

**Thế giới có 200 phim mới mô phỏng.** Mỗi danh sách M4 luôn có ~1 phim mới (suất bảo đảm). Bớt số phim mới làm ứng viên (20 → 5), giảm trọng số cạnh CONTENT (0,5 → 0,25) và thu hẹp thang năm (10 → 2) đều tăng NDCG@10 toàn danh sách (+4,7% đến +6,5% ở vòng 1) mà tỷ lệ phim mới trong Top-10 giữ nguyên ~10%: phim mới được chọn sát chủ đề phiên hơn và ít chen vào các vị trí khác. 0 suất phim mới vi phạm yêu cầu thiết kế; 2–3 suất làm Coverage giảm > 5% ở vòng 1 → giữ 1 suất.

#### 7.7.6. Collaborative Filtering

RMSE VALIDATION của mô hình chỉ học TRAIN (57.204 rating VALIDATION; dừng sớm tối đa 20 vòng):

| k \ λ | 0,05 | 0,08 | **0,10** | 0,13 | 0,20 | Thời gian (λ = 0,10) |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 0,92305 | 0,89753 | 0,89135 | 0,89158 | 0,90928 | 15 s |
| 32 | 0,93581 | 0,90032 | 0,89210 | 0,89183 | 0,90925 | 18 s |
| **64** | 0,92820 | 0,89757 | **0,89098** | 0,89166 | 0,90924 | 21 s |
| 128 | 0,91491 | 0,89488 | 0,89050 | 0,89176 | 0,90924 | 41 s |

λ = 0,10 tốt nhất hoặc gần tốt nhất với mọi k (với k = 32, λ = 0,13 thấp hơn 0,0003); λ = 0,05 quá khớp, λ = 0,20 thiếu khớp. Ba cấu hình chênh nhau < 0,001 (k = 16, 64, 128 với λ = 0,10) được coi là hòa và phân xử bằng NDCG@10 của M4 (vòng 2): so với k = 64, k = 16 kém có ý nghĩa (−0,0026 [−0,0048; −0,0004]), k = 128 không khác (−0,0006 [−0,0024; +0,0012]) mà chậm gấp đôi → **giữ k = 64, λ = 0,10**.

| Tham số | Giá trị thử: RMSE | NDCG@10 so với cấu hình hiện tại | Quyết định |
|---|---|---|---|
| λ_bu | 0: 0,88943 · **2: 0,88937** · 5: 0,88995 · 10: 0,89098 · 20: 0,89305 · 50: 0,89746 | λ_bu = 2: +0,0001 [−0,0015; +0,0017] | **Đổi 10 → 2** (RMSE −0,0016, không mất NDCG) |
| λ_bi | 0: 0,88276 · 5: 0,88623 · 10: 0,88917 · **15: 0,89098** · 25: 0,89292 · 50: 0,89437 | λ_bi = 0: −0,0021 [−0,0039; −0,0003]; 5: −0,0016; 50: +0,0023 | **Giữ 15**: RMSE và xếp hạng mâu thuẫn — bỏ điều chuẩn bias phim làm phim ít lượt có bias cực đoan, RMSE tốt hơn nhưng danh sách kém đi |
| init_std | 0,01: 0,89072 · 0,05: 0,89097 · 0,1: 0,89098 · 0,3: 0,89089 | — | Giữ 0,1 (chênh < 0,001) |
| seed | 42, 7, 123, 2024: 0,89113 ± 0,00027 (biên độ 0,00056) | — | Kết quả không phụ thuộc seed |
| Số vòng tối đa / dừng sớm | đường học 40 vòng: RMSE VALIDATION thấp nhất 0,89047 ở vòng 9, 0,89078 ở vòng 20, 0,89155 ở vòng 40 | — | Giữ giới hạn 20 + dừng sớm (tránh quá khớp nhẹ sau vòng 9) |
| Refit trên TRAIN + VALIDATION | RMSE **TEST** (113.392 rating, kiểm tra một lần): chỉ TRAIN 0,89399 → refit 0,88071 (Δ MSE −0,0236 [−0,0252; −0,0219]) | — | Giữ refit |

#### 7.7.7. Tham số vận hành, sản phẩm và phương pháp luận

Những tham số dưới đây không tham gia tính điểm gợi ý hoặc không có dữ liệu để đo, nên bằng chứng là lý do thiết kế hoặc một cận trên từ mô phỏng:

| Tham số | Giá trị | Loại | Bằng chứng / lý do |
|---|---|---|---|
| `ranking.top_n` | 10 | Sản phẩm | Một hàng gợi ý hiển thị khoảng 10 phim; mọi chỉ số tính @10 theo quy ước Top-N [4]; suất khám phá được định nghĩa theo tỷ lệ của N (2/10) |
| `signals.click_long_term`, `signals.click_session` | 0,10 / 0,25 | Giới hạn dữ liệu | MovieLens không có sự kiện CLICK. CLICK (mở trang chi tiết, chưa xem) mang ít thông tin hơn VIEW, nên giá trị tối ưu của VIEW trong mô phỏng (7.7.5) là cận trên; giữ CLICK thấp hơn VIEW. Cần hiệu chỉnh bằng nhật ký Online (tỷ lệ tương tác theo nguồn, 7.10) hoặc A/B test [65] |
| `session.max_future_skew_minutes` | 5 | Vận hành | Kiểm tra dữ liệu vào: chấp nhận đồng hồ máy khách lệch tới 5 phút; không ảnh hưởng điểm |
| `background.keep_generations_per_user` | 2 | Vận hành | Giữ generation hiện hành + một bản trước để phiên đang mở chuyển đổi an toàn và quay lui được; ~1.200 dòng mỗi generation |
| Chia dữ liệu (30% SIMULATION; 70/10/20; 100 người dùng giữ lại; seed 42) | — | Phương pháp | Mục 7.2: bảo đảm mọi người dùng TEST có lịch sử TRAIN và không rò rỉ tương lai [56][58] |
| Giao thức đánh giá (5 sự kiện ngữ cảnh; liên quan = rating ≥ 4; K = 10; mẫu 2.500 ca) | — | Phương pháp | Mục 7.4; ngưỡng 4★ là ngưỡng "thích" thông dụng của MovieLens [4]. Với mẫu 2.500 ca, sai số chuẩn của chênh lệch NDCG@10 ghép cặp khoảng 0,0003–0,001 — đủ phát hiện thay đổi cỡ 2–3% |
| Hằng số chức năng phụ (Surprise me: ≥ 100 lượt, $Q\ge3{,}9$, 300 phim, nhiệt độ 0,5; tâm trạng: 200 phim bổ sung; trẻ em: 150 phim ≥ 30 lượt; "Vì bạn đã thích": 8 phim gốc, ≥ 4 phim/hàng, 3 hàng; ngưỡng lời giải thích 0,15) | — | Sản phẩm | Không thuộc danh sách gợi ý chính và không có dữ liệu sử dụng để đo; chọn theo hiển thị (đủ phim cho một hàng, tránh phim quá ít lượt) |

#### 7.7.8. Kiểm tra kết hợp và xác nhận trên TEST

**Kết hợp trên VALIDATION** (11 thay đổi cùng lúc, ghép cặp trên *toàn bộ* ca chứ không chỉ mẫu 2.500):

| Tập | Ca | M4 NDCG@10 ban đầu → cuối | Δ [KTC 95%] | Novelty | Coverage |
|---|---:|---|---|---|---|
| Người dùng có lịch sử | 4.337 | 0,0411 → 0,0744 | **+0,0333** [+0,0293; +0,0373] | 0,313 → 0,300 | 0,351 → 0,425 |
| — so với điểm bắt đầu vòng 2 | 4.337 | 0,0716 → 0,0744 | +0,0028 [+0,0015; +0,0042] | 0,301 → 0,300 | 0,429 → 0,425 |
| Người dùng mới mô phỏng | 999 | 0,1084 → 0,1097 | +0,0013 [−0,0047; +0,0074] | 0,253 → 0,251 | 0,049 → 0,192 |
| Thế giới có phim mới | 2.216 | 0,0350 → 0,0681 | +0,0331 [+0,0276; +0,0386] | 0,376 → 0,370 | 0,302 → 0,395 |

Ba thay đổi của vòng 2 vẫn có lợi khi áp dụng cùng tám thay đổi của vòng 1 (+0,0028, KTC không chứa 0), nên không cần vòng 3. Người dùng mới không bị ảnh hưởng xấu và độ phủ danh sách của họ tăng gấp 4. Thế giới có phim mới dùng lại mô hình MF của chính nó (không huấn luyện lại theo λ_bu), nên M1 của thế giới này không đổi; mọi thay đổi khác (tín hiệu, CONTENT, pool, phiên, xếp hạng) được áp dụng đầy đủ.

**Xác nhận trên TEST** (một lần, [confirm_parameters.py](scripts/confirm_parameters.py)): dựng snapshot sạch #3 với cấu hình cuối (không tương tác Online, không kích hoạt, 312 giây), rồi đánh giá ghép cặp với snapshot #1 trên toàn bộ người dùng TEST và 100 người dùng giữ lại: **M4 NDCG@10 0,0580 → 0,0870, chênh lệch +0,0289 [+0,0257; +0,0322]** (chi tiết ở 7.8). Cấu hình cuối được ghi vào giá trị mặc định của [config.py](src/recommendation/config.py) (giá trị cũ ghi trong chú thích) và đưa vào vận hành bằng một snapshot mới có tương tác Online; snapshot cũ được giữ để quay lui (`POST /api/v1/pipelines/{id}/activate`).

### 7.8. Kết quả đánh giá trên TEST

Hai snapshot sạch (dataset `ml1m-v2`, không có tương tác Online — `leakage_warning = false`), toàn bộ 5.940 người dùng TEST (5.754 có phim liên quan) + 100 người dùng mới thật: **snapshot #1** với cấu hình ban đầu (model run #9) và **snapshot #3** với cấu hình chọn ở mục 7.7 (model run #59). TEST chỉ được dùng ở bước này, sau khi mọi tham số đã cố định.

**Bảng 1 – Tổng thể (cấu hình ban đầu → cấu hình đã chọn)**

| Biến thể | Recall@10 | NDCG@10 | Candidate Recall | ILD | Novelty | Coverage | Personalization | Tỷ lệ khám phá | Xếp hạng (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M1 – CF | 0,0339 → 0,0365 | 0,0420 → 0,0436 | 0,6145 → 0,6283 | 0,806 → 0,803 | 0,272 → 0,262 | 0,241 → 0,222 | 0,861 → 0,856 | 0 | 1,9 → 1,6 |
| M2 – + Exploration | 0,0221 → 0,0256 | 0,0302 → 0,0338 | 0,6673 → 0,7066 | 0,871 → 0,866 | 0,336 → 0,324 | 0,253 → 0,262 | 0,879 → 0,882 | 0,20 | 2,2 → 2,0 |
| M3 – + Session update | 0,0240 → 0,0270 | 0,0326 → 0,0356 | 0,6773 → 0,7167 | 0,817 → 0,816 | 0,334 → 0,323 | 0,290 → 0,294 | 0,889 → 0,885 | 0,20 | 2,3 → 1,9 |
| **M4 – + Adaptive ranking** | 0,0475 → **0,0770** | 0,0580 → **0,0870** | 0,6773 → **0,7167** | 0,804 → 0,737 | 0,289 → 0,278 | 0,362 → **0,435** | 0,923 → **0,975** | 0,20 → 0,23 | 2,7 → 2,3 |

Chênh lệch ghép cặp trên cùng 5.754 người dùng (cấu hình đã chọn − ban đầu): M4 NDCG@10 **+0,0289** [+0,0257; +0,0322] (+50%), M1 +0,0017 [+0,0011; +0,0022], M2 +0,0036 [+0,0029; +0,0043], M3 +0,0030 [+0,0022; +0,0037] — mọi biến thể đều tốt hơn có ý nghĩa thống kê, nhất quán với VALIDATION (7.7.8).

**Bảng 2 – Theo phân đoạn, cấu hình đã chọn (Recall@10 / NDCG@10)**

| Phân đoạn | M1 | M2 | M3 | M4 | M4, cấu hình ban đầu |
|---|---|---|---|---|---|
| Người dùng mới (100) | 0,0564 / 0,1181 | 0,0375 / 0,0842 | 0,0381 / 0,0875 | 0,0509 / 0,1138 | 0,0549 / 0,1194 |
| Ít tương tác (< 50) | 0,0426 / 0,0260 | 0,0284 / 0,0188 | 0,0305 / 0,0205 | **0,1032 / 0,0752** | 0,0576 / 0,0404 |
| Trung bình (50–200) | 0,0321 / 0,0451 | 0,0239 / 0,0357 | 0,0250 / 0,0378 | **0,0624 / 0,0873** | 0,0417 / 0,0593 |
| Nhiều (> 200) | 0,0254 / 0,0928 | 0,0187 / 0,0754 | 0,0196 / 0,0764 | **0,0325 / 0,1254** | 0,0290 / 0,1100 |
| Phiên có tương tác, chưa cập nhật pool | 0,0420 / 0,0413 | 0,0295 / 0,0323 | 0,0298 / 0,0324 | **0,0563 / 0,0445** | 0,0330 / 0,0330 |
| Phiên vừa cập nhật pool | 0,0342 / 0,0445 | 0,0239 / 0,0344 | 0,0259 / 0,0369 | **0,0854 / 0,1043** | 0,0535 / 0,0683 |

Personalization của người dùng mới: M1 0,08; M4 0,62 (ban đầu) → 0,88 (đã chọn).

**Diễn giải**

1. **Khám phá có chi phí độ chính xác** (M2 so với M1: NDCG −22%) vì 2/10 vị trí dành cho phim người dùng chưa thể hiện quan tâm; đổi lại đa dạng (ILD 0,80 → 0,87), độ mới lạ (0,26 → 0,32) và Candidate Recall (0,63 → 0,71) tăng — Exploration Pool 400 phim chứa thêm 8% phim người dùng thật sự đánh giá cao về sau mà Preference Pool bỏ sót.
2. **Cập nhật pool theo phiên** (M3) lấy lại một phần độ chính xác và tăng độ phủ (0,26 → 0,29).
3. **Xếp hạng thích nghi** (M4) tốt nhất: NDCG@10 gấp 2 lần M1 (0,0870 so với 0,0436), Recall@10 gấp 2,1 lần, độ phủ gần gấp đôi (0,435 so với 0,222), personalization 0,975, vẫn giữ 23% phim khám phá. Lợi ích lớn nhất với người dùng ít tương tác (NDCG gấp 2,9 lần M1) và khi phiên vừa cập nhật pool.
4. **Việc chọn tham số** tăng NDCG@10 của M4 thêm 50% (chủ yếu nhờ ρ = 1); điểm yếu "phiên có tương tác nhưng chưa cập nhật pool thì M4 thua M1" của cấu hình ban đầu không còn (0,0445 so với 0,0413). Cái giá là danh sách **tập trung hơn vào chủ đề của phiên**: ILD 0,804 → 0,737 (−8%) và Novelty −4% — đúng biên đã chấp nhận ở ràng buộc không suy giảm (Novelty) nhưng ILD không thuộc ràng buộc nên giảm nhiều hơn; nếu sản phẩm cần danh sách đa dạng hơn, có thể thêm ràng buộc ILD vào quy tắc chọn (7.7.2) hoặc tăng γ.
5. **Người dùng mới**: với 100 người dùng thật, M4 của cấu hình đã chọn không khác biệt có ý nghĩa với cấu hình ban đầu (NDCG@10 −0,0056 [−0,0228; +0,0116]; trên 1.000 người dùng mới mô phỏng ở VALIDATION: +0,0013 [−0,0047; +0,0074]), trong khi M1 tốt hơn có ý nghĩa (+0,0039 [+0,0006; +0,0071]) nhờ trọng số chất lượng cold start 0,2 và personalization tăng từ 0,62 lên 0,88.
6. Giá trị tuyệt đối của Recall thấp là đặc trưng của giao thức nghiêm ngặt: dự đoán đúng các phim *kế tiếp theo thời gian* trên toàn bộ ~3.700 phim, chỉ tính rating ≥ 4.

### 7.9. Đánh giá bằng mô phỏng

Mỗi kịch bản phát lại dữ liệu SIMULATION (người dùng, phim, rating, thời điểm gốc) qua đúng nghiệp vụ Online và ghi kết quả đo vào `sim.simulation_runs.result`. Lệnh: `python -m scripts.run_simulation <SCENARIO> [--count N] [--param key=value]`.

| Kịch bản | Thủ tục | Chỉ số đo |
|---|---|---|
| `BULK_INTERACTIONS` (mặc định 5.000 tương tác; `max_users` 200, `batch_size` 200, `check_users` 20) | Chọn ngẫu nhiên người dùng không thuộc nhóm giữ lại, phát lại tương tác theo thời gian thành các lô | Số tương tác ghi, thời gian, thông lượng, số phiên mở, số lần cập nhật pool, tương tác trễ, số job nền; mức thay đổi Top-10 trước/sau ($1-$Jaccard); số phim trong Top-10 *trước* phát lại mà người dùng sau đó đánh giá ≥ 4; độ trễ gợi ý |
| `NEW_USER` (`count` = số bước, mặc định 20; `check_every` 5) | Tạo người dùng SIMULATOR mới, phát lại lần lượt tương tác của một người dùng giữ lại; job `REFRESH_USER` chạy ngay khi phát sinh | Sau mỗi 5 bước: chiến lược (COLD_START → FOLD_IN), α/β, số lần cập nhật pool, số phim trong Top-10 trùng phim người dùng *sẽ* đánh giá ≥ 4 |
| `EXISTING_USER_ADD_INTERACTION` (`count` 1; `user_id` tùy chọn) | Lấy gợi ý tại thời điểm tương tác kế tiếp → ghi tương tác → lấy lại gợi ý | Phiên trước/sau (`session_version`, số tương tác), mức quan tâm thể loại, α/β, độ trùng Top-10, phim thêm/bớt, thứ hạng và lý do |
| `NEW_MOVIE` (`count` = số rating mô phỏng, mặc định 5) | Thêm phim `[SIM] New Movie #<run>` (thể loại theo `genre_ids` hoặc phim tham chiếu), chạy `REFRESH_MOVIE`, kiểm tra với 20 người dùng quan tâm thể loại đó, sau đó tạo rating | Phim có trong tập ứng viên không, có lọt Top-50 không; thống kê chất lượng sau rating |

Kết quả đã ghi nhận (snapshot #1, Windows + PostgreSQL trong Docker, worker nhúng chạy song song):

- **Bulk** (3.000 tương tác, 52 người dùng, 54 lô): 27,3 s (~110 tương tác/giây kể cả cập nhật phiên); 72 phiên được mở (tách theo khoảng nghỉ > 60 phút); 522 lần cập nhật pool; 0 tương tác trễ; 33 job `REFRESH_USER` (~110 ms/job); Top-10 thay đổi 85%.
- **New user**: bước 0 COLD_START (α = 1,00) → bước 5 FOLD_IN sau 5 rating (α = 0,67) → bước 20 (α = 0,33, 6–7 lần cập nhật pool). Với một người dùng, số phim Top-10 trùng phim sẽ thích tăng 1 → 7; với người dùng khác dao động 0–1 — vì vậy đánh giá thống kê trên 100 người dùng mới ở 7.8 là cần thiết.
- **Existing user** (đánh giá *Flirting With Disaster* (Comedy) 4★): `session_version` 1 → 2; α 1,00 → 0,91; Top-10 trùng Jaccard 0,67 (thêm một phim Comedy và một phim khám phá thể loại xa); pool chưa cập nhật (mới 1 tín hiệu tích cực) — đúng điều kiện kích hoạt.
- **New movie** (Action/Sci-Fi/Thriller): ID tự sinh, 50 láng giềng CONTENT; có trong tập ứng viên của 20/20 người dùng quan tâm và xuất hiện trong danh sách nhờ suất phim mới (trước khi có suất này chỉ lọt Top-50 của 1–2/20 người dùng); sau 5 rating trung bình 4,8: Q(i) = 3,763 (đã co về C), chưa đạt cổng chất lượng (cần ≥ 20 rating).

### 7.10. Theo dõi Online

Mỗi danh sách gợi ý được ghi vào `app.recommendation_logs` (người dùng, phiên, snapshot, generation, `session_version`, biến thể, độ trễ) và `app.recommendation_log_items` (thứ hạng, điểm cuối, pool, nhóm, thành phần điểm). Dashboard quản trị (`/admin/stats?days=7|30|90`) tính:

- số yêu cầu, độ trễ trung bình và p95 **theo biến thể** (M1–M4, MOOD);
- **tỷ lệ tương tác với gợi ý** theo nguồn: một lượt hiển thị được tính là "có tương tác" nếu người dùng tương tác với đúng phim đó trong vòng 1 giờ sau yêu cầu gợi ý;
- giữ chân (tỷ lệ tài khoản quay lại sau ≥ 1 và ≥ 7 ngày), từ khóa tìm không có kết quả, phim được tương tác nhiều nhất, tình trạng job nền.

Dữ liệu này là nền tảng cho A/B test Online khi có người dùng thật (API cho phép chọn biến thể qua tham số `variant`).

### 7.11. Kiểm thử tự động

`python -m pytest` chạy toàn bộ test (unit không cần cơ sở dữ liệu; integration cần snapshot active):

| Nhóm | File | Nội dung |
|---|---|---|
| Unit thuật toán Offline | `test_rec_core.py` | Tín hiệu f/E (ngưỡng mặc định và tùy chỉnh), cấu hình, MF học tốt hơn trung bình toàn cục, fold-in trùng lời giải huấn luyện, chất lượng Bayesian, Jaccard, ITEM_CF/CONTENT, công thức hồ sơ và UNKNOWN ≠ DISINTERESTED, chia dữ liệu theo người dùng |
| Unit thuật toán Online | `test_rec_online.py` | Ba loại pool, EMA chỉ đổi thể loại của phim, điều kiện và giới hạn cập nhật pool (sàn nhóm), dấu và suy giảm của S_S, công thức α_t, xếp hạng các biến thể và suất bảo đảm, suất phim mới, chỉ số đánh giá |
| Unit giao thức & nghiên cứu tham số | `test_experiments.py` | Tín hiệu vector hóa = bản vô hướng, ITEM_CF dạng ma trận = bản theo khối, tra vị trí vector hóa, chênh lệch ghép cặp, hiệu chỉnh Bonferroni, quy tắc chọn (giữ khi không có ý nghĩa, hòa → giá trị hiện tại), ràng buộc thiết kế, đáy mật độ khoảng nghỉ, danh mục quét chứa giá trị hiện tại, `evaluate` trả chỉ số theo ca và tái dùng bộ đệm, tách phiên theo timeout, loại phim đã tiêu thụ |
| Integration API | `test_recommendation_api.py`, `test_product_features.py`, `test_stats_api.py` | Luồng gợi ý/tương tác thật trên DB, chức năng sản phẩm, thống kê cá nhân và thông số phiên của tab "Thống kê của tôi", API nghiên cứu tham số chỉ dành cho quản trị |
| Nền tảng | `test_auth_*`, `test_jwt_security.py`, `test_*_repository.py`, `test_models.py`… | Xác thực, phân quyền, repository, ORM |

### 7.12. Hạn chế của phương pháp đánh giá

- MovieLens không có dữ liệu impression/clickstream: đánh giá khám phá dựa trên rating tương lai được giữ lại. Một phim khám phá không được đánh giá trong TEST không có nghĩa là gợi ý sai — chỉ là không quan sát được; vì vậy Recall/NDCG có xu hướng **đánh giá thấp** giá trị của khám phá.
- Ngữ cảnh phiên được dựng từ các rating đầu tiên của chuỗi; phiên thật có thể chứa VIEW/CLICK và các mẫu hành vi khác. MovieLens được thu thập theo từng đợt chấm điểm liên tiếp, nên tín hiệu phiên ở đây mạnh hơn có thể có trong ứng dụng thật — giá trị ρ = 1 cần được kiểm chứng lại bằng A/B test [65] khi có người dùng thật.
- Nghiên cứu tham số là tìm kiếm theo tọa độ hai vòng (one-at-a-time quanh cấu hình hiện tại), không phải tối ưu toàn cục; tương tác giữa các tham số chỉ được kiểm tra qua lưới ρ × α_min và bước kiểm tra kết hợp (7.7.8). Hiệu chỉnh Bonferroni kiểm soát sai lầm trong từng lượt quét; trên ~45 lượt quét vẫn có thể có một vài kết luận "giữ" bỏ lỡ cải thiện nhỏ.
- Tín hiệu ngầm (VIEW/LIKE/DISLIKE), onboarding và phim mới được đánh giá bằng mô phỏng trên rating; trọng số CLICK không đo được. Cả hai cần hiệu chỉnh lại từ nhật ký Online (mục 7.10).
- ILD (đa dạng nội danh sách) không thuộc ràng buộc của quy tắc chọn; cấu hình đã chọn làm ILD giảm 8% (7.8).
- Đánh giá Offline không thay thế A/B test Online; nhật ký gợi ý đã sẵn sàng cho bước này.

---

## 8. Bảng tham số

Giá trị mặc định trong [config.py](src/recommendation/config.py) sau nghiên cứu tham số (mục 7.7). **In đậm** = đã đổi so với thiết kế ban đầu (giá trị cũ trong ngoặc). Cột cuối chỉ chỗ có bằng chứng; tab quản trị *Thực nghiệm tham số* vẽ biểu đồ cho từng dòng.

| Nhóm | Tham số | Giá trị | Bằng chứng |
|---|---|---|---|
| Tín hiệu | Ngưỡng E = +1 / E = −1 | ≥ 3,5 / **≤ 1,5** (≤ 2,5) | Quét 7.7.3 |
| | VIEW dài hạn / phiên | 0,25 / **1** (0,5) | Mô phỏng ẩn rating 7.7.5; kỳ vọng dữ liệu 7.7.4 |
| | LIKE / DISLIKE dài hạn | +1 / −1 | Mô phỏng 7.7.5 (vùng phẳng) |
| | CLICK dài hạn / phiên | 0,10 / 0,25 | Không có dữ liệu; cận trên từ VIEW (7.7.7) |
| Hồ sơ | k; N tối thiểu; ngưỡng INTERESTED / DISINTERESTED | 5; 3; 0,35 / 0,10 | Quét 7.7.3; phân bố $\widetilde P$ 7.7.4 |
| | Quan sát giả onboarding | 3 | Onboarding giả lập 7.7.5 |
| Chất lượng | m; số rating tối thiểu; Q tối thiểu | 50; 20; 3,5 | Quét 7.7.3; độ tin cậy trung bình, empirical Bayes, số phim đạt/thể loại 7.7.4 |
| SVD/ALS | k; λ | 64; 0,10 | Lưới k × λ + phân xử NDCG 7.7.6 |
| | λ_bu; λ_bi | **2** (10); 15 | Chuỗi bias + kiểm tra NDCG 7.7.6 |
| | Khởi tạo; seed | 0,1; 42 | 7.7.6 (không nhạy) |
| | Số vòng tối đa; early stopping; refit | 20; có; có | Đường học 40 vòng; kiểm tra refit trên TEST 7.7.6 |
| | Rating tối thiểu của phim trong Preference Pool | 10 | Quét 7.7.3 |
| Tương đồng | Top-K; shrinkage; người dùng chung tối thiểu | 50; 25; 3 | Quét 7.7.3 |
| | Thang năm; trọng số CONTENT trong S_S | **2 năm** (10); **0,25** (0,5) | Thế giới phim mới 7.7.5 |
| Pool | Preference; Exploration | 800; **400** (200) | Quét 7.7.3 |
| | Tỷ lệ Unexplored / Adjacent / Distant | 40/40/20 | Quét 7.7.3 |
| | a, b, c của Score_E | 0,5, 0,3, 0,2 | Quét 7.7.3 |
| | Ngưỡng Adjacent / Distant; thể loại Unexplored dự phòng | 0,08 / 0,04; 3 | Quét 7.7.3; phân bố Jaccard 7.7.4 |
| Cold start | Trọng số chất lượng | **0,2** (0,6) | 1.000 người dùng mới mô phỏng 7.7.3 |
| | Boost onboarding (chọn pool / điểm S_P) | 0,3 / 0,5 | Onboarding giả lập 7.7.5 |
| Phiên | Timeout; chu kỳ bán rã | 60 phút; 30 phút | Quét có tách phiên 7.7.3; phân bố khoảng nghỉ và tuổi sự kiện 7.7.4 |
| | β (EMA); η | 0,7; 0,3 | Quét 7.7.3 |
| | Tích cực tối thiểu; thay đổi tối thiểu; số phim thay tối đa; thể loại nóng; sàn nhóm | 2; 0,25; 30; 3; 50% | Quét 7.7.3 |
| | Lệch thời gian tối đa | 5 phút | Vận hành 7.7.7 |
| Xếp hạng | ρ; α_min; γ | **1** (0,1); **0,1** (0,3); **0,1** (0,15) | Quét hai vòng + lưới ρ × α_min 7.7.3 |
| | Suất khám phá; ε | 2; 10⁻⁶ | Quét 7.7.3 (2 suất là yêu cầu thiết kế) |
| | Suất phim mới; số ứng viên phim mới | 1; **5** (20) | Thế giới phim mới 7.7.5 |
| | Top-N | 10 | Quyết định sản phẩm 7.7.7 |
| Nền | Rating để rời cold start; tương tác mới để làm mới | 5; 20 | Mô phỏng fold-in và làm mới 7.7.5 |
| | Generation giữ lại | 2 | Vận hành 7.7.7 |
| Dataset | SIMULATION; TRAIN/VALIDATION/TEST; người dùng giữ lại; seed | 30%; 70/10/20; 100; 42 | Phương pháp 7.2, 7.7.7 |

Ghi đè khi chạy pipeline hoặc đánh giá: `--set nhóm.tham_số=giá_trị_JSON`, ví dụ `--set ranking.gamma=0.2 --set cf.factors=32`.

---

## 9. Vận hành

```powershell
Copy-Item .env.example .env              # đặt SECRET_KEY
docker compose up -d db
py -3.13 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m scripts.migrate                # áp dụng sql/001..003
python -m scripts.import_movielens --data-dir data/ml-1m
python -m scripts.build_dataset --version ml1m-v2
python -m scripts.run_offline_pipeline   # ~4-5 phút, kích hoạt snapshot
python -m scripts.create_admin --email admin@example.com --password "<mật-khẩu>"
uvicorn src.main:app --reload            # API + worker nhúng: http://localhost:8000/docs
cd frontend; npm install; npm run dev    # http://localhost:5173

python -m pytest                                       # kiểm thử
python -m scripts.run_offline_pipeline --no-online --no-activate   # snapshot sạch cho đánh giá
python -m scripts.run_evaluation --max-users 0         # đánh giá M1-M4 trên toàn bộ người dùng TEST
python -m scripts.run_simulation NEW_USER --count 20   # mô phỏng

python -m scripts.run_experiments                      # nghiên cứu tham số vòng 1 (~70 phút, 2 tiến trình)
python -m scripts.run_experiments --base-from <id>     # vòng tiếp theo quanh cấu hình đã chấp nhận
python -m scripts.validate_combination                 # kiểm tra mọi thay đổi cùng lúc trên VALIDATION
python -m scripts.confirm_parameters --baseline-pipeline-run-id 1   # snapshot sạch + xác nhận trên TEST
```

---

## 10. Tài liệu tham khảo

Đánh số theo thứ tự xuất hiện trong tài liệu; tên công trình giữ nguyên tiếng Anh.

**Dữ liệu và tín hiệu**

1. F. M. Harper, J. A. Konstan. *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems 5(4), 19, 2015. DOI 10.1145/2827872.
2. P. Resnick, N. Iacovou, M. Suchak, P. Bergstrom, J. Riedl. *GroupLens: An Open Architecture for Collaborative Filtering of Netnews*. CSCW 1994, 175–186. DOI 10.1145/192844.192905.
3. C. Desrosiers, G. Karypis. *A Comprehensive Survey of Neighborhood-based Recommendation Methods*. Trong: F. Ricci, L. Rokach, B. Shapira, P. Kantor (eds.), Recommender Systems Handbook, Springer, 2011, 107–144.
4. P. Cremonesi, Y. Koren, R. Turrin. *Performance of Recommender Algorithms on Top-N Recommendation Tasks*. RecSys 2010, 39–46. DOI 10.1145/1864708.1864721.
5. D. W. Oard, J. Kim. *Implicit Feedback for Recommender Systems*. AAAI Workshop on Recommender Systems, 1998.
6. Y. Hu, Y. Koren, C. Volinsky. *Collaborative Filtering for Implicit Feedback Datasets*. ICDM 2008, 263–272. DOI 10.1109/ICDM.2008.22.

**Đặc trưng phim, hồ sơ**

7. IMDb Help Center. *IMDb Top 250 — weighted rating formula* (WR = v/(v+m)·R + m/(v+m)·C).
8. B. Efron, C. Morris. *Data Analysis Using Stein's Estimator and Its Generalizations*. Journal of the American Statistical Association 70(350), 311–319, 1975. DOI 10.1080/01621459.1975.10479864.
9. Ò. Celma. *Music Recommendation and Discovery: The Long Tail, Long Fail, and Long Play in the Digital Music Space*. Springer, 2010.
10. T. Zhou, Z. Kuscsik, J.-G. Liu, M. Medo, J. R. Wakeling, Y.-C. Zhang. *Solving the Apparent Diversity–Accuracy Dilemma of Recommender Systems*. PNAS 107(10), 4511–4515, 2010. DOI 10.1073/pnas.1000488107.
11. S. Vargas, P. Castells. *Rank and Relevance in Novelty and Diversity Metrics for Recommender Systems*. RecSys 2011, 109–116.
12. P. Jaccard. *The Distribution of the Flora in the Alpine Zone*. New Phytologist 11(2), 37–50, 1912. DOI 10.1111/j.1469-8137.1912.tb05611.x.
13. Y. Koren. *Factor in the Neighbors: Scalable and Accurate Collaborative Filtering*. ACM Transactions on Knowledge Discovery from Data 4(1), 1, 2010.
14. H. Bühlmann. *Experience Rating and Credibility*. ASTIN Bulletin 4(3), 199–207, 1967.
15. A. M. Rashid, I. Albert, D. Cosley, S. K. Lam, S. M. McNee, J. A. Konstan, J. Riedl. *Getting to Know You: Learning New User Preferences in Recommender Systems*. IUI 2002, 127–134.

**Matrix Factorization**

16. Y. Koren, R. Bell, C. Volinsky. *Matrix Factorization Techniques for Recommender Systems*. IEEE Computer 42(8), 30–37, 2009. DOI 10.1109/MC.2009.263.
17. A. Paterek. *Improving Regularized Singular Value Decomposition for Collaborative Filtering*. KDD Cup and Workshop, 2007.
18. Y. Zhou, D. Wilkinson, R. Schreiber, R. Pan. *Large-Scale Parallel Collaborative Filtering for the Netflix Prize*. AAIM 2008, LNCS 5034, 337–348.
19. Y. Koren. *Factorization Meets the Neighborhood: a Multifaceted Collaborative Filtering Model*. KDD 2008, 426–434. DOI 10.1145/1401890.1401944.
20. A. E. Hoerl, R. W. Kennard. *Ridge Regression: Biased Estimation for Nonorthogonal Problems*. Technometrics 12(1), 55–67, 1970.
21. L. Prechelt. *Early Stopping — But When?* Trong: Neural Networks: Tricks of the Trade, LNCS 1524, Springer, 1998, 55–69.
22. M. W. Berry, S. T. Dumais, G. W. O'Brien. *Using Linear Algebra for Intelligent Information Retrieval*. SIAM Review 37(4), 573–595, 1995.
23. B. Sarwar, G. Karypis, J. Konstan, J. Riedl. *Incremental Singular Value Decomposition Algorithms for Highly Scalable Recommender Systems*. International Conference on Computer and Information Technology (ICCIT), 2002.
24. S. Rendle, L. Schmidt-Thieme. *Online-Updating Regularized Kernel Matrix Factorization Models for Large-Scale Recommender Systems*. RecSys 2008, 251–258.
25. T. Hastie, R. Tibshirani, J. Friedman. *The Elements of Statistical Learning*, 2nd ed. Springer, 2009 (§7.2, §7.10).

**Láng giềng, nội dung, sinh ứng viên**

26. B. Sarwar, G. Karypis, J. Konstan, J. Riedl. *Item-based Collaborative Filtering Recommendation Algorithms*. WWW 2001, 285–295. DOI 10.1145/371920.372071.
27. J. L. Herlocker, J. A. Konstan, A. Borchers, J. Riedl. *An Algorithmic Framework for Performing Collaborative Filtering*. SIGIR 1999, 230–237. DOI 10.1145/312624.312682.
28. M. Deshpande, G. Karypis. *Item-based Top-N Recommendation Algorithms*. ACM Transactions on Information Systems 22(1), 143–177, 2004.
29. P. Lops, M. de Gemmis, G. Semeraro. *Content-based Recommender Systems: State of the Art and Trends*. Trong: Recommender Systems Handbook, Springer, 2011, 73–105.
30. Y. Ding, X. Li. *Time Weight Collaborative Filtering*. CIKM 2005, 485–492.
31. P. Covington, J. Adams, E. Sargin. *Deep Neural Networks for YouTube Recommendations*. RecSys 2016, 191–198. DOI 10.1145/2959100.2959190.
32. A. I. Schein, A. Popescul, L. H. Ungar, D. M. Pennock. *Methods and Metrics for Cold-Start Recommendations*. SIGIR 2002, 253–260.
33. P. Adamopoulos, A. Tuzhilin. *On Unexpectedness in Recommender Systems: Or How to Better Expect the Unexpected*. ACM Transactions on Intelligent Systems and Technology 5(4), 54, 2014.
34. M. Ge, C. Delgado-Battenfeld, D. Jannach. *Beyond Accuracy: Evaluating Recommender Systems by Coverage and Serendipity*. RecSys 2010, 257–260. DOI 10.1145/1864708.1864761.
35. C.-L. Hwang, K. Yoon. *Multiple Attribute Decision Making: Methods and Applications*. Springer, 1981.
36. C.-N. Ziegler, S. M. McNee, J. A. Konstan, G. Lausen. *Improving Recommendation Lists Through Topic Diversification*. WWW 2005, 22–32. DOI 10.1145/1060745.1060754.

**Phiên, kết hợp, xếp hạng**

37. L. D. Catledge, J. E. Pitkow. *Characterizing Browsing Strategies in the World-Wide Web*. Computer Networks and ISDN Systems 27(6), 1065–1073, 1995.
38. A. Halfaker, O. Keyes, D. Kluver, J. Thebault-Spieker, T. Nguyen, K. Shores, A. Uduwage, M. Warncke-Wang. *User Session Identification Based on Strong Regularities in Inter-activity Time*. WWW 2015.
39. R. G. Brown. *Statistical Forecasting for Inventory Control*. McGraw-Hill, 1959.
40. C. C. Holt. *Forecasting Seasonals and Trends by Exponentially Weighted Moving Averages* (báo cáo 1957), in lại trong International Journal of Forecasting 20(1), 5–10, 2004.
41. D. Billsus, M. J. Pazzani. *User Modeling for Adaptive News Access*. User Modeling and User-Adapted Interaction 10(2–3), 147–180, 2000.
42. L. Xiang, Q. Yuan, S. Zhao, L. Chen, X. Zhang, Q. Yang, J. Sun. *Temporal Recommendation on Graphs via Long- and Short-term Preference Fusion*. KDD 2010, 723–732.
43. E. A. Fox, J. A. Shaw. *Combination of Multiple Searches*. TREC-2, NIST Special Publication 500-215, 1994, 243–252.
44. M. Montague, J. A. Aslam. *Relevance Score Normalization for Metasearch*. CIKM 2001, 427–433.
45. D. Jannach, M. Ludewig. *When Recurrent Neural Networks Meet the Neighborhood for Session-Based Recommendation*. RecSys 2017, 306–310.
46. M. Ludewig, D. Jannach. *Evaluation of Session-based Recommendation Algorithms*. User Modeling and User-Adapted Interaction 28(4–5), 331–390, 2018.
47. D. Garg, P. Gupta, P. Malhotra, L. Vig, G. Shroff. *Sequence and Time Aware Neighborhood for Session-based Recommendations: STAN*. SIGIR 2019, 1069–1072.
48. R. Burke. *Hybrid Recommender Systems: Survey and Experiments*. User Modeling and User-Adapted Interaction 12(4), 331–370, 2002.
49. R. S. Sutton, A. G. Barto. *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press, 2018 (ε-greedy, softmax action selection).
50. A. J. B. Chaney, B. M. Stewart, B. E. Engelhardt. *How Algorithmic Confounding in Recommendation Systems Increases Homogeneity and Decreases Utility*. RecSys 2018, 224–232.
51. L. Li, W. Chu, J. Langford, R. E. Schapire. *A Contextual-Bandit Approach to Personalized News Article Recommendation*. WWW 2010, 661–670.
52. J. L. Herlocker, J. A. Konstan, J. Riedl. *Explaining Collaborative Filtering Recommendations*. CSCW 2000, 241–250.
53. N. Tintarev, J. Masthoff. *Designing and Evaluating Explanations for Recommender Systems*. Trong: Recommender Systems Handbook, Springer, 2011, 479–510.
54. G. Adomavicius, A. Tuzhilin. *Context-Aware Recommender Systems*. Trong: Recommender Systems Handbook, Springer, 2011, 217–253.
55. G. Linden, B. Smith, J. York. *Amazon.com Recommendations: Item-to-Item Collaborative Filtering*. IEEE Internet Computing 7(1), 76–80, 2003.

**Đánh giá và thực nghiệm**

56. P. G. Campos, F. Díez, I. Cantador. *Time-aware Recommender Systems: a Comprehensive Survey and Analysis of Existing Evaluation Protocols*. User Modeling and User-Adapted Interaction 24(1–2), 67–119, 2014.
57. Z. Meng, R. McCreadie, C. Macdonald, I. Ounis. *Exploring Data Splitting Strategies for the Evaluation of Recommendation Models*. RecSys 2020, 681–686.
58. Y. Ji, A. Sun, J. Zhang, C. Li. *A Critical Study on Data Leakage in Recommender System Offline Evaluation*. ACM Transactions on Information Systems 41(3), 75, 2023.
59. J. L. Herlocker, J. A. Konstan, L. G. Terveen, J. T. Riedl. *Evaluating Collaborative Filtering Recommender Systems*. ACM Transactions on Information Systems 22(1), 5–53, 2004. DOI 10.1145/963770.963772.
60. K. Järvelin, J. Kekäläinen. *Cumulated Gain-based Evaluation of IR Techniques*. ACM Transactions on Information Systems 20(4), 422–446, 2002. DOI 10.1145/582415.582418.
61. B. Smyth, P. McClave. *Similarity vs. Diversity*. ICCBR 2001, LNCS 2080, 347–361.
62. M. D. Smucker, J. Allan, B. Carterette. *A Comparison of Statistical Significance Tests for Information Retrieval Evaluation*. CIKM 2007, 623–632.
63. A. Saltelli, M. Ratto, T. Andres, F. Campolongo, J. Cariboni, D. Gatelli, M. Saisana, S. Tarantola. *Global Sensitivity Analysis: The Primer*. Wiley, 2008.
64. S. Wellek. *Testing Statistical Hypotheses of Equivalence and Noninferiority*, 2nd ed. CRC Press, 2010.
65. R. Kohavi, R. Longbotham, D. Sommerfield, R. M. Henne. *Controlled Experiments on the Web: Survey and Practical Guide*. Data Mining and Knowledge Discovery 18(1), 140–181, 2009.
66. C. W. Dunnett. *A Multiple Comparison Procedure for Comparing Several Treatments with a Control*. Journal of the American Statistical Association 50(272), 1096–1121, 1955.
