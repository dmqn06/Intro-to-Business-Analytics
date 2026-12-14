# Churn Classification (`src/classification/`)

- **Phụ trách:** ML Engineer — Classification (Module 4 & Module 5 — Branch A)
- **Nhánh Git:** `ml/churn-classification`
- **Thư mục liên quan:** `notebooks/03_classification/`, `models/`

## Đầu ra cần bàn giao (Checkpoint Module 4–5)
1. Code feature engineering (xu hướng giao dịch, tần suất đăng nhập, RFM...), xử lý mất cân bằng lớp (ví dụ SMOTE) và chọn mô hình tốt nhất (Logistic Regression, Random Forest, XGBoost, LightGBM... — **tự do chọn thuật toán tốt nhất**).
2. Lưu mô hình cuối dạng **Pipeline trọn gói** (gồm cả tiền xử lý + mô hình, có `.predict()` và `.predict_proba()`) vào `models/`.
3. Ghi lại metrics tập test (AUC-ROC, Precision, Recall, F1), tập reference để phục vụ monitoring (Module 7), và cập nhật phần liên quan trong `models/model_manifest.json` (từ mẫu `models/model_manifest.template.json`).
4. Thêm thư viện mới (nếu dùng) cùng phiên bản vào `requirements.txt`.

Xem chi tiết hợp đồng bàn giao tại [docs/TEAM_CONTRACT.md](../../docs/TEAM_CONTRACT.md).
