# Customer Segmentation (`src/segmentation/`)

- **Phụ trách:** ML Engineer — Segmentation (Module 5 — Branch B)
- **Nhánh Git:** `ml/customer-segmentation`
- **Thư mục liên quan:** `notebooks/04_segmentation/`, `models/`

## Đầu ra cần bàn giao (Checkpoint Module 4–5)
1. Code phân cụm khách hàng (K-Means hoặc Hierarchical Clustering trên đặc trưng RFM/hành vi) và phân tích tỷ lệ churn theo từng cụm.
2. Lưu mô hình phân cụm trọn gói (gồm cả scaling/encoding) vào `models/` sao cho **gán được cụm cho 1 khách hàng mới lúc deploy**.
   - **Lưu ý quan trọng:** Nếu dùng `AgglomerativeClustering` (Hierarchical Clustering), scikit-learn **không có hàm `.predict()`** cho dữ liệu mới — cần bọc thêm lớp ánh xạ theo tâm cụm gần nhất (Nearest Centroid) hoặc bộ phân loại phụ để triển khai được ở Module 6.
3. Định nghĩa bảng **Persona** diễn giải được (`persona_name`, `description`, `recommended_action`) cho từng cluster ID trong `models/model_manifest.json`.
4. Thêm thư viện mới (nếu dùng) cùng phiên bản vào `requirements.txt`.

Xem chi tiết hợp đồng bàn giao tại [docs/TEAM_CONTRACT.md](../../docs/TEAM_CONTRACT.md).
