## Thông tin Pull Request

- **Vai trò:**
  - [ ] Data Engineer (`de/data-pipeline`)
  - [ ] Data Analyst (`da/eda-visualization`)
  - [ ] ML Engineer — Classification (`ml/churn-classification`)
  - [ ] ML Engineer — Segmentation (`ml/customer-segmentation`)
  - [ ] MLOps Lead (`mlops/deploy-monitoring`)
- **Mốc Checkpoint:**
  - [ ] Checkpoint 1 (Modules 1–3: Data, EDA, Cleaning)
  - [ ] Checkpoint 2 (Modules 4–5: Feature Engineering & Models)
  - [ ] Checkpoint 3 (Modules 6–7: Deployment & Monitoring)
  - [ ] Final (Module 8: Report & Slides)

## Tóm tắt thay đổi
- ...

## Checklist trước khi Merge vào `main`
- [ ] Chỉ chỉnh sửa các file trong thư mục phụ trách của mình (và không sửa `data/raw/Bank Customer Churn Prediction.csv`).
- [ ] Nếu có cài thêm thư viện mới (ví dụ `xgboost`, `lightgbm`, `imbalanced-learn`...), đã ghi rõ tên + phiên bản vào `requirements.txt`.
- [ ] Không commit file bí mật (`.env`, token), `.venv/`, `.ipynb_checkpoints/`, hay file tạm dung lượng lớn.
- [ ] *(Nếu là Data Engineer)* Đã hoàn thiện/cập nhật `docs/data_dictionary.md` đủ 5 cột yêu cầu của đề bài và ghi nhận so sánh trước/sau khi làm sạch.
- [ ] *(Nếu là ML Engineer)* Mô hình đã đóng gói trọn gói (tiền xử lý + dự đoán cho khách hàng mới theo `docs/TEAM_CONTRACT.md`) và đã cập nhật `models/model_manifest.json`.
