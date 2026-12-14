# Hợp Đồng Bàn Giao Nội Bộ (Team Contract)

Tài liệu này thống nhất **quy ước tối thiểu** giữa 5 thành viên để mỗi người tự do phát triển trên nhánh/thư mục riêng, nhưng khi ghép lại ở giai đoạn cuối (Module 6–7 — MLOps) **không phải viết lại code từ đầu**.

---

## 1. Quy tắc chung về môi trường & dữ liệu

- **Phiên bản Python thống nhất:** `Python 3.12`.
- **Không ép buộc thuật toán ML:** Các ML Engineer tự do chọn thuật toán tốt nhất (Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, K-Means, Hierarchical Clustering...).
- **Tự khai báo thư viện bổ sung:** Bất cứ khi nào bạn cài thêm thư viện ngoài danh sách nền (ví dụ `xgboost`, `lightgbm`, `catboost`, `imbalanced-learn`, `plotly`, `scipy`...), hãy ghi rõ `ten-thu-vien==phien-ban` vào cuối file `requirements.txt` trong Pull Request của mình. Ở Phase 2, MLOps sẽ đóng gói Docker dựa đúng theo danh sách này.
- **Đặt tên cột:** Toàn bộ cột mới (synthetic & engineered features) dùng chuẩn `snake_case` viết thường, không dấu, không khoảng trắng (ví dụ: `monthly_tx_count`, `app_logins_30d`, `complaints_count`).
- **Khóa nối & cột mục tiêu cố định:**
  - Khóa khách hàng: `customer_id` (khớp 1-1 với dữ liệu gốc `data/raw/Bank Customer Churn Prediction.csv`).
  - Biến mục tiêu churn: `churn` (số nguyên `0` = ở lại, `1` = rời bỏ).
- **Tính tái lập:** Dùng cố định `random_state=42` cho bước sinh dữ liệu tổng hợp, chia tập train/test và huấn luyện mô hình.

---

## 2. Đầu ra bàn giao theo từng vai trò

### A. Data Engineer (Module 1 & Module 3 — nhánh `de/data-pipeline`)
- **Đầu vào:** `data/raw/Bank Customer Churn Prediction.csv` (không sửa file gốc).
- **Đầu ra bắt buộc khi merge Checkpoint Module 1–3:**
  1. Dữ liệu tổng hợp (giao dịch theo tháng, tần suất đăng nhập app, khiếu nại CSKH, kênh sử dụng...) lưu tại `data/synthetic/`.
  2. Dữ liệu đã gộp và làm sạch (xử lý missing, duplicate, outlier, chuẩn hóa category) lưu tại `data/processed/` (khuyến nghị đặt tên rõ ràng, ví dụ `bank_churn_clean.csv` hoặc `.parquet`).
  3. **Data Dictionary hoàn chỉnh** tại `docs/data_dictionary.md` (hoặc `.xlsx`) với đầy đủ 5 cột theo đề bài: tên cột, kiểu dữ liệu, đơn vị, khoảng hợp lệ, logic sinh dữ liệu / giả định nghiệp vụ.
  4. Ghi nhận tóm tắt **trước/sau khi làm sạch** (số dòng, số missing/outlier đã xử lý) trong notebook/script `src/data_engineering/` hoặc `notebooks/01_data_engineering/`.

### B. Data Analyst (Module 2 — nhánh `da/eda-visualization`)
- **Đầu vào:** Dữ liệu từ `data/raw/` và dữ liệu sau gộp từ `data/processed/` (sau khi DE merge vào `main`).
- **Đầu ra bắt buộc khi merge Checkpoint Module 1–3:**
  1. Notebook EDA phân tích phân phối, outlier, tương quan, tỷ lệ churn theo phân khúc và hành vi kiểu RFM trong `notebooks/02_eda/`.
  2. Các biểu đồ sắc nét dùng cho báo cáo cuối kỳ lưu tại `reports/figures/`.

### C. ML Engineer — Classification (Module 4 & Module 5A — nhánh `ml/churn-classification`)
- **Đầu vào:** Dữ liệu sạch trong `data/processed/`.
- **Đầu ra bắt buộc khi merge Checkpoint Module 4–5:**
  1. **Model đóng gói trọn gói (`models/churn_pipeline.joblib`):**
     - Phải là một `scikit-learn` `Pipeline` (hoặc object tương thích chuẩn sklearn) **bao gồm cả bước tiền xử lý** (impute, encode categorical, scale, tạo feature dẫn xuất nếu có) + bộ phân loại cuối cùng.
     - Nhận đầu vào là `pandas.DataFrame` chứa đúng các cột raw/synthetic (chưa one-hot encode bằng tay trong notebook!).
     - Hỗ trợ 2 hàm chuẩn: `.predict(df)` trả về `0/1` và `.predict_proba(df)[:, 1]` trả về xác suất churn từ `0.0` đến `1.0`.
     - **Lưu ý SMOTE:** Nếu dùng SMOTE/oversampling để xử lý mất cân bằng lớp, chỉ áp dụng trên **tập train** (hoặc dùng `imblearn.pipeline.Pipeline` — bước sampler tự bỏ qua lúc inference), **tuyệt đối không** leak sang tập test.
     - **Lưu ý khi dùng `joblib.dump()`:** Nếu bạn tự viết custom transformer/wrapper class, **bắt buộc đặt class đó trong file `.py` thuộc `src/`** (không định nghĩa trực tiếp trong cell của file `.ipynb`), nếu không `joblib.load()` ở Phase 2 FastAPI sẽ báo lỗi `AttributeError: Can't get attribute ... on <module '__main__'>`.
  2. **Reference dataset (`models/reference_data.parquet` hoặc `.csv`):** Tập **held-out test/validation** (không dùng tập train để tránh metrics bị overfit gây báo động giả drift/suy giảm hiệu năng) gồm đầy đủ các cột feature đầu vào + cột `churn` thực tế để MLOps chạy Evidently monitoring ở Module 7.
  3. **Metrics tập test:** Điền `roc_auc`, `precision`, `recall`, `f1` và `decision_threshold` vào `models/model_manifest.json`.
  4. **Cập nhật `requirements.txt`** nếu có dùng thư viện mới (ví dụ `xgboost`, `lightgbm`, `catboost`, `imbalanced-learn`).

### D. ML Engineer — Segmentation (Module 5B — nhánh `ml/customer-segmentation`)
- **Đầu vào:** Dữ liệu sạch trong `data/processed/`.
- **Đầu ra bắt buộc khi merge Checkpoint Module 4–5:**
  1. **Model phân cụm trọn gói (`models/segmentation_pipeline.joblib`):**
     - Bao gồm đầy đủ bước tiền xử lý (scaling/encoding trên nhóm đặc trưng RFM/hành vi) + bước gán nhãn cụm.
     - Phải gọi được `.predict(df)` cho **1 khách hàng mới bất kỳ** (trả về mã cụm nguyên `0, 1, 2...`).
     - > **Cảnh báo kỹ thuật quan trọng (Hierarchical Clustering & `joblib`):** Nếu chọn `AgglomerativeClustering` trong `scikit-learn`, thuật toán này **chỉ có `.fit_predict()` chứ KHÔNG có `.predict()`** cho dữ liệu mới. Nếu dùng Hierarchical Clustering, bắt buộc phải bọc thêm bước gán cụm theo tâm cụm gần nhất (`NearestCentroid`) hoặc bộ phân loại phụ (`KNeighborsClassifier` / `DecisionTreeClassifier` train trên nhãn cụm) trong Pipeline để MLOps triển khai được trên API. Nếu tự viết wrapper class, đặt class trong `src/segmentation/` thay vì chỉ viết trong notebook `.ipynb`.
  2. **Bảng định nghĩa Persona:** Điền đầy đủ `persona_name`, `description`, `recommended_action` cho từng mã cụm vào mục `segments` của `models/model_manifest.json`.
  3. **Sample khách hàng tra cứu (`models/sample_customers.csv`):** ~100–200 dòng mẫu có `customer_id` và đủ cột feature để phục vụ màn hình tra cứu của nhân viên ngân hàng (Module 6).

### E. Thống nhất tích hợp giữa Classification (5A) & Segmentation (5B)
Đề bài gợi ý 2 cách kết hợp 2 mô hình — **cả 2 cách đều được MLOps hỗ trợ**, hai ML Engineer chỉ cần chốt sớm với nhau và ghi vào trường `integration_mode` của `models/model_manifest.json`:
- `"independent"`: Hai mô hình chạy song song độc lập trên cùng dữ liệu khách hàng; tầng ứng dụng/báo cáo tổng hợp tỷ lệ churn theo từng phân khúc.
- `"segment_as_feature"`: Chạy `segmentation_pipeline` trước để tạo cột `segment_id`, sau đó truyền `segment_id` làm thêm 1 feature đầu vào cho `churn_pipeline`.

---

## 3. Checklist bàn giao cho MLOps (Cuối Module 5)

Trước khi báo MLOps Lead bắt đầu Phase 2 (Module 6–7), nhánh `main` cần có đủ:
- [ ] `data/processed/` chứa bộ dữ liệu sạch chốt cuối.
- [ ] `docs/data_dictionary.md` hoàn chỉnh (cả cột Kaggle lẫn cột synthetic).
- [ ] `models/churn_pipeline.joblib` gọi được `.predict_proba(df)` trên `DataFrame` thô.
- [ ] `models/segmentation_pipeline.joblib` gọi được `.predict(df)` cho 1 dòng khách hàng mới.
- [ ] `models/reference_data.parquet` (hoặc `.csv`) và `models/sample_customers.csv`.
- [ ] `models/model_manifest.json` đã điền đầy đủ từ mẫu [models/model_manifest.template.json](../models/model_manifest.template.json) (đã xóa ví dụ `example_monthly_tx_count_replace_me`).
- [ ] `requirements.txt` đã ghi đủ mọi thư viện mà 2 model đang sử dụng.
