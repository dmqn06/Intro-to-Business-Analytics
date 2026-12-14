# Model Artifacts (`models/`)

Thư mục này là **điểm bàn giao cuối cùng** giữa 2 ML Engineer (sau Module 5) và MLOps Lead (bắt đầu Module 6–7).

## Các file cần bàn giao khi hoàn thành Module 5
1. `churn_pipeline.joblib` — Pipeline hoàn chỉnh (tiền xử lý + mô hình phân loại churn, hỗ trợ `.predict()` và `.predict_proba()`).
2. `segmentation_pipeline.joblib` — Pipeline hoàn chỉnh (tiền xử lý + mô hình phân cụm, hỗ trợ gán cụm cho khách hàng mới).
3. `reference_data.parquet` (hoặc `.csv`) — Dữ liệu tham chiếu (tập **held-out test/validation** gồm các cột feature + nhãn `churn`, khớp đúng tập dùng để tính `baseline_metrics` trong `model_manifest.json`) để MLOps chạy Evidently monitoring (Module 7).
4. `sample_customers.csv` — Một tập mẫu khách hàng (có `customer_id`) phục vụ tính năng tra cứu nhanh cho nhân viên ngân hàng trên Streamlit (Module 6).
5. `model_manifest.json` — Tạo từ mẫu [model_manifest.template.json](model_manifest.template.json), điền đầy đủ danh sách feature thật, metrics baseline, persona phân khúc và chế độ tích hợp (`independent` hoặc `segment_as_feature`).

## Lưu ý
- Chỉ commit **mô hình chốt cuối** (không commit hàng loạt checkpoint thử nghiệm nặng).
- Nếu file mô hình lớn hơn 50 MB, trao đổi trước với MLOps Lead.
- Xem quy chuẩn chi tiết tại [docs/TEAM_CONTRACT.md](../docs/TEAM_CONTRACT.md).
