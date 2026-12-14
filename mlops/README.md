# MLOps (`mlops/`) — Phase 2 (Modules 6 & 7)

- **Phụ trách:** MLOps Lead
- **Nhánh Git:** `mlops/deploy-monitoring`
- **Trạng thái hiện tại:** Đang để trống khung chờ hoàn thành Module 1–5 từ nhóm Data & ML.

## Kiến trúc dự kiến cho Phase 2 (đã chốt)
- `mlops/api/` — REST API bằng **FastAPI** (đóng gói Docker chạy cổng `7860`, deploy lên **Hugging Face Spaces — Docker SDK, 16 GB RAM**), đọc cấu hình động từ `models/model_manifest.json`.
- `mlops/ui/` — Giao diện demo **Streamlit** (công cụ tra cứu khách hàng cho nhân viên ngân hàng + màn hình giám sát), deploy lên **Streamlit Community Cloud** gọi tới API.
- `mlops/monitoring/` — Giám sát data drift & performance over time bằng **Evidently** (`0.7.x`) kèm ngưỡng kích hoạt retrain (retraining triggers) và dữ liệu pre-seed 3 kỳ cho cold-start demo.
- `mlops/deploy/` — Cấu hình Docker, `docker-compose.yml` chạy local bằng Docker Desktop và metadata/hướng dẫn deploy lên Hugging Face Spaces.
