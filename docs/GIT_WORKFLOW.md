# Hướng Dẫn Quy Trình Git 5 Nhánh (Git Workflow)

Quy trình này giúp 5 thành viên **làm việc song song không xung đột (no merge conflict)** và ghép bài mượt theo từng mốc checkpoint.

---

## 1. Bước khởi tạo 1 lần duy nhất (dành cho MLOps Lead / Chủ repo)

Sau khi đã tạo một **repository trống trên GitHub** (không chọn Add README/.gitignore trên web GitHub để tránh lệch lịch sử), chạy các lệnh sau trong thư mục dự án:

```powershell
# 1. Khởi tạo Git local với nhánh mặc định là main
git init -b main

# 2. Commit bộ khung ban đầu lên main
git add .
git commit -m "chore: initialize Phase 1 team repository skeleton"

# 3. Kết nối tới GitHub repo (thay <URL_GITHUB_REPO> bằng link repo của nhóm)
git remote add origin <URL_GITHUB_REPO>
git push -u origin main

# 4. Tạo và đẩy sẵn 5 nhánh làm việc cho 5 vai trò
$branches = @(
  "de/data-pipeline",
  "da/eda-visualization",
  "ml/churn-classification",
  "ml/customer-segmentation",
  "mlops/deploy-monitoring"
)
foreach ($b in $branches) {
  git branch $b main
  git push -u origin $b
}
```

> **Gợi ý trên GitHub Settings:** Bật *Branch protection* cho nhánh `main` (chỉ cho phép merge qua Pull Request, không push trực tiếp lên `main`).

---

## 2. Danh sách nhánh & phạm vi chỉnh sửa của từng thành viên

| Thành viên | Nhánh Git | Chỉ chỉnh sửa trong các thư mục |
| :--- | :--- | :--- |
| Data Engineer | `de/data-pipeline` | `data/synthetic/`, `data/processed/`, `src/data_engineering/`, `notebooks/01_data_engineering/`, `docs/data_dictionary.md`, `requirements.txt` |
| Data Analyst | `da/eda-visualization` | `src/eda/`, `notebooks/02_eda/`, `reports/figures/`, `requirements.txt` |
| ML Engineer — Classification | `ml/churn-classification` | `src/classification/`, `notebooks/03_classification/`, `models/`, `requirements.txt` |
| ML Engineer — Segmentation | `ml/customer-segmentation` | `src/segmentation/`, `notebooks/04_segmentation/`, `models/`, `requirements.txt` |
| MLOps Lead | `mlops/deploy-monitoring` | `mlops/`, `models/` (kiểm tra/cập nhật manifest nếu cần), `requirements.txt` |

---

## 3. Quy trình làm việc hằng ngày cho mỗi thành viên

```bash
# Lần đầu lấy code về máy
git clone <URL_GITHUB_REPO>
cd <ten-thu-muc-repo>

# Chuyển sang ĐÚNG nhánh của bạn (ví dụ Data Engineer)
git checkout de/data-pipeline
```

Khi code xong một phần việc:

```bash
# Kiểm tra mình chỉ sửa đúng thư mục được phân công
git status

# Lưu thay đổi và đẩy lên nhánh của bạn
git add .
git commit -m "feat(de): generate synthetic transaction and login features"
git push origin de/data-pipeline
```

Khi hoàn thành mốc checkpoint, mở **Pull Request (PR)** trên GitHub từ nhánh của bạn vào `main` và điền nhanh checklist mẫu.

---

## 4. Lịch Merge theo Checkpoint (Tránh đợi cuối kỳ mới gộp)

1. **Checkpoint 1 — Modules 1–3 (Data + EDA + Cleaning):**
   - `de/data-pipeline` mở PR merge dữ liệu sạch (`data/processed/`) và `docs/data_dictionary.md` vào `main` **trước tiên**.
   - `da/eda-visualization` đồng bộ dữ liệu sạch mới nhất từ `main` về nhánh của mình trước khi hoàn thiện EDA rồi merge PR vào `main`:
     ```bash
     git fetch origin
     git merge origin/main
     ```
   - Sau khi Checkpoint 1 đã ở trên `main`, cả 2 ML Engineer chạy lệnh tương tự (`git fetch origin` rồi `git merge origin/main`) trên nhánh của mình trước khi train.
2. **Checkpoint 2 — Modules 4–5 (Features + Classification + Segmentation):**
   - Để tránh xung đột khi cùng chỉnh `models/model_manifest.json` và `requirements.txt`, áp dụng **thứ tự merge tuần tự** (áp dụng cho cả chế độ `"independent"` lẫn `"segment_as_feature"`):
     1. `ml/customer-segmentation` tạo `models/model_manifest.json` (từ template), điền phần `segments` + `sample_customers.csv` + `segmentation_pipeline.joblib` và **merge trước** vào `main`.
     2. `ml/churn-classification` chạy `git fetch origin` và `git merge origin/main` để lấy `models/model_manifest.json` + `requirements.txt` mới nhất (và `segment_id` nếu chọn `"segment_as_feature"`), sau đó điền thêm phần `churn_config` + `churn_pipeline.joblib` + `reference_data.parquet` rồi mở PR **merge sau** vào `main`.
3. **Checkpoint 3 — Modules 6–7 (MLOps Deployment & Monitoring):**
   - `mlops/deploy-monitoring` kéo toàn bộ `main` mới nhất về và triển khai FastAPI + Docker (Hugging Face Spaces), Streamlit (Streamlit Community Cloud) và Evidently Monitoring.

---

## 5. Những điều tuyệt đối tránh

- **Không** `git push origin main` trực tiếp.
- **Không** sửa file trong thư mục của thành viên khác (nếu cần sửa, nhắn người phụ trách hoặc tạo PR riêng).
- **Không** sửa file gốc `data/raw/Bank Customer Churn Prediction.csv`.
- **Không** commit file bí mật (`.env`, API token), thư mục `.venv/`, `.ipynb_checkpoints/`, hay hàng chục checkpoint model thử nghiệm dung lượng lớn.
