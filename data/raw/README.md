# Raw Data (`data/raw/`)

- **Phụ trách chính:** Data Engineer (nhánh `de/data-pipeline`)
- **Nội dung:** Chứa dữ liệu gốc chưa qua chỉnh sửa (`Bank Customer Churn Prediction.csv` — 10.000 khách hàng, 12 cột, giải nén từ file Kaggle `archive.zip`).

## Quy tắc
- **Không chỉnh sửa trực tiếp** file trong `data/raw/`.
- Mọi dữ liệu tổng hợp mới đưa vào `data/synthetic/`.
- Mọi dữ liệu đã gộp và làm sạch đưa vào `data/processed/`.
- Xem thêm quy ước dữ liệu tại [docs/TEAM_CONTRACT.md](../../docs/TEAM_CONTRACT.md).
