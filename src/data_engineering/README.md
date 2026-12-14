# Data Engineering (`src/data_engineering/`)

- **Phụ trách:** Data Engineer (Module 1 & Module 3)
- **Nhánh Git:** `de/data-pipeline`
- **Thư mục liên quan:** `data/raw/`, `data/synthetic/`, `data/processed/`, `notebooks/01_data_engineering/`, `docs/data_dictionary.md`

## Đầu ra cần bàn giao (Checkpoint Module 1–3)
1. Script sinh dữ liệu giao dịch/hành vi tổng hợp (Python + `faker` + business logic) xuất ra `data/synthetic/`.
2. Script làm sạch & gộp dữ liệu (xử lý missing, duplicate, outlier, chuẩn hóa category) xuất ra `data/processed/`.
3. Hoàn thiện Data Dictionary tại `docs/data_dictionary.md` (hoặc `.xlsx`) đủ 5 cột yêu cầu của đề bài.
4. Ghi nhận so sánh trước/sau khi làm sạch (before/after cleaning summary).

Xem chi tiết hợp đồng bàn giao tại [docs/TEAM_CONTRACT.md](../../docs/TEAM_CONTRACT.md).
