# Customer Churn Prediction & Segmentation for a Digital Bank

Dự án nhóm môn **Business Analytics** — xây dựng sản phẩm phân tích dữ liệu trọn vòng đời cho ngân hàng số nhằm trả lời câu hỏi kinh doanh:

> *"Which customers are likely to churn in the next quarter, and which segment do they belong to, so that retention efforts can be targeted effectively?"*

---

## 1. Phân công vai trò, thư mục & nhánh Git

Mỗi thành viên làm việc trên **nhánh Git và thư mục riêng** để tránh xung đột mã nguồn, sau đó merge vào `main` theo từng mốc checkpoint.

| Vai trò | Module phụ trách | Nhánh Git | Thư mục làm việc chính |
| :--- | :--- | :--- | :--- |
| **Data Engineer** | Module 1 (Synthetic Data & Data Dictionary), Module 3 (Data Cleaning) | `de/data-pipeline` | `data/synthetic/`, `data/processed/`, `src/data_engineering/`, `notebooks/01_data_engineering/`, `docs/data_dictionary.md` |
| **Data Analyst** | Module 2 (EDA & Visualization) | `da/eda-visualization` | `src/eda/`, `notebooks/02_eda/`, `reports/figures/` |
| **ML Engineer — Classification** | Module 4 (Feature Engineering), Module 5A (Churn Prediction) | `ml/churn-classification` | `src/classification/`, `notebooks/03_classification/`, `models/` |
| **ML Engineer — Segmentation** | Module 5B (Customer Clustering & Personas) | `ml/customer-segmentation` | `src/segmentation/`, `notebooks/04_segmentation/`, `models/` |
| **MLOps Lead** | Khung repo (Phase 1), Module 6 (Deployment) & Module 7 (Monitoring) (Phase 2) | `mlops/deploy-monitoring` | `mlops/`, `models/` (nhận bàn giao) |

> **Lưu ý:** Toàn bộ code phải do thành viên nhóm tự viết (không sử dụng nền tảng no-code / AutoML).

---

## 2. Cấu trúc thư mục

```text
.
├── .github/
│   └── PULL_REQUEST_TEMPLATE.md       # Checklist khi tạo Pull Request vào main
├── data/
│   ├── raw/                           # Dữ liệu gốc Kaggle (KHÔNG chỉnh sửa trực tiếp)
│   ├── synthetic/                     # [DE] Dữ liệu giao dịch/hành vi tổng hợp
│   └── processed/                     # [DE] Dữ liệu đã gộp & làm sạch dùng chung
├── src/
│   ├── data_engineering/              # [DE] Script sinh synthetic data & cleaning
│   ├── eda/                           # [DA] Helper phân tích & vẽ biểu đồ
│   ├── classification/                # [MLE-Class] Feature engineering & train model churn
│   └── segmentation/                  # [MLE-Seg] Clustering & gán persona
├── notebooks/
│   ├── 01_data_engineering/           # [DE]
│   ├── 02_eda/                        # [DA]
│   ├── 03_classification/             # [MLE-Class]
│   └── 04_segmentation/               # [MLE-Seg]
├── models/                            # Điểm bàn giao model cuối + model_manifest.template.json
├── mlops/                             # [MLOps - Phase 2] API, UI, Monitoring, Docker
├── reports/
│   └── figures/                       # Biểu đồ, báo cáo PDF & slides PPTX (Module 8)
├── docs/
│   ├── TEAM_CONTRACT.md               # Quy ước môi trường & hợp đồng bàn giao model
│   └── GIT_WORKFLOW.md                # Hướng dẫn tạo repo, làm việc theo nhánh & checkpoint
├── .gitignore
├── requirements.txt                   # Thư viện nền dùng chung (Python 3.12)
└── README.md
```

---

## 3. Cài đặt môi trường nhanh

Nhóm thống nhất dùng **Python 3.12**.

```bash
# Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Cài thư viện nền dùng chung
pip install -r requirements.txt
```

*(macOS/Linux kích hoạt bằng `source .venv/bin/activate`)*

---

## 4. Tài liệu bắt buộc đọc trước khi code

1. **Quy ước dữ liệu & bàn giao model (không ép thuật toán):** [docs/TEAM_CONTRACT.md](docs/TEAM_CONTRACT.md)
2. **Quy trình Git 5 nhánh & merge theo checkpoint:** [docs/GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md)
3. **Mẫu Manifest bàn giao model (dành cho 2 ML Engineer):** [models/model_manifest.template.json](models/model_manifest.template.json)

---

## 5. Lộ trình 2 giai đoạn

- **Phase 1 (Hiện tại — Modules 1–5):** 4 thành viên Data & ML phát triển độc lập trên nhánh/folder riêng, merge qua PR vào `main` theo 2 mốc Checkpoint (Module 1–3, rồi Module 4–5).
- **Phase 2 (Sau khi merge xong Module 5 — Modules 6–7):** MLOps Lead nhận các file trong `models/` từ `main` để dựng **FastAPI + Docker (Hugging Face Spaces)**, **Streamlit Bank-Staff Lookup Tool (Streamlit Community Cloud)** và **Evidently Monitoring + Retraining Triggers**.
