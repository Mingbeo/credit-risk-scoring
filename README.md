# 🏦 Credit Risk Scoring – Hệ hỗ trợ quyết định phê duyệt tín dụng

Xây dựng mô hình học máy dự đoán rủi ro vỡ nợ của khoản vay trên bộ dữ liệu ngân hàng **Berka (Czech Bank, PKDD'99)**, làm lõi cho một Hệ hỗ trợ quyết định (DSS) tự động phân luồng hồ sơ thành **Auto-Approve / Manual Review / Auto-Reject**.

## 🎯 Kết quả chính

| Chỉ số (tập Test) | Baseline (Random Forest) | Mô hình cuối (Optuna XGBoost + SHAP top-12) |
|---|---|---|
| **F1-Score** | 0.5455 | **0.7407** (+36%) |
| Recall | 0.4000 | **0.6667** |
| Precision | 0.8571 | 0.8333 |
| Accuracy | 0.9270 | **0.9489** |
| ROC-AUC | 0.9320 | 0.9240 |

Mô hình cuối phát hiện đúng **10/15** hồ sơ nợ xấu trên tập Test (baseline chỉ được 6/15) và chỉ gắn cờ nhầm **2/122** khách hàng tốt.

![F1 improvement](04_models/f1_improvement_chart.png)

## 📌 Bài toán

- **Phân lớp nhị phân:** Good (trạng thái khoản vay A, C) và Bad (B, D)
- **Mất cân bằng nặng:** lớp Bad chỉ chiếm khoảng 11% (61/545 hồ sơ Train), một mô hình luôn đoán "Good" vẫn đạt Accuracy 89% → dùng **F1-Score** làm tiêu chí chính, theo dõi thêm **PR-AUC**
- **Đầu ra:** xác suất P(Bad) đóng vai trò Risk Score, dùng hai ngưỡng để phân luồng quyết định

## 🗃️ Dữ liệu

12 bảng (khoảng 1,1 triệu bản ghi), được làm sạch và lưu trong `Data_cleaned/`:
- **Core Banking:** khách hàng, tài khoản, giao dịch (1.056.320 dòng), lệnh thanh toán, thẻ, khu vực
- **Tín dụng:** khoản vay chuẩn (682), khoản vay giá trị cao
- **CRM:** sự kiện/khiếu nại, log tổng đài, đánh giá

## ⚙️ Quy trình

### 1. Xử lý dữ liệu & feature engineering
- Xử lý giá trị khuyết thiếu theo logic nghiệp vụ từng bảng, kèm cờ đánh dấu missing
- Xử lý ngoại lai bằng IQR capping + log1p (ví dụ skewness của `payments` giảm từ 35.99 xuống -0.12)
- Gộp 8 bảng thành **24 đặc trưng** cho mỗi khoản vay, tính số dư, giao dịch, lệnh thanh toán, thẻ…
- **Chống rò rỉ thời gian:** mọi đặc trưng hành vi chỉ được tính từ dữ liệu phát sinh **trước ngày vay**

### 2. Khung đánh giá
- Chia Train/Test 80/20 có phân tầng (stratify), Test giữ kín đến bước cuối
- Stratified 5-Fold CV trên Train để chọn mô hình, siêu tham số và ngưỡng
- Toàn bộ tiền xử lý đặt trong `Pipeline` và chỉ fit trên fold huấn luyện

### 3. Cải tiến lặp qua 9 mốc

| # | Kỹ thuật | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| 0 | Baseline – Random Forest (balanced) | 0.8571 | 0.4000 | 0.5455 | 0.7412 |
| 1 | Weighted RF (Bad:Good = 5:1) | 0.8571 | 0.4000 | 0.5455 | 0.7094 |
| 2 | Stacking RF + ExtraTrees → LR | 0.8889 | 0.5333 | 0.6667 | 0.7060 |
| 3 | Optuna LightGBM (24 đặc trưng) | 0.6667 | 0.6667 | 0.6667 | 0.7386 |
| 4 | RF + SHAP top-8 | 0.8182 | 0.6000 | 0.6923 | **0.7728** |
| 5 | LightGBM + SHAP top-8 | 0.7143 | 0.6667 | 0.6897 | 0.7536 |
| 6 | LightGBM + SHAP top-12 | 0.8182 | 0.6000 | 0.6923 | 0.7524 |
| **7** | **Optuna XGBoost + SHAP top-12** ✅ | 0.8333 | 0.6667 | **0.7407** | 0.7003 |
| 8 | RealMLP (NeurIPS 2024) + SHAP top-12 | 0.8889 | 0.5333 | 0.6667 | 0.7081 |

![PR-AUC improvement](04_models/pr_auc_improvement_chart.png)

### 4. Giải thích mô hình bằng SHAP

![SHAP XGBoost](04_models/shap_summary_xgb_step7.png)

- Nhóm đặc trưng **số dư trước khi vay** (`min/avg/last/std_balance_before_loan`) chi phối dự đoán
- **Không có đặc trưng nhân khẩu học** (tuổi, giới tính, khu vực) nào lọt top-12, nên mô hình minh bạch và công bằng hơn

## 💡 Bài học rút ra

1. Với dữ liệu nhỏ và mất cân bằng, **chọn lọc đặc trưng bằng SHAP** hiệu quả hơn việc chỉ chỉnh trọng số lớp
2. **Gradient boosting** (XGBoost, LightGBM) phù hợp với quy mô dữ liệu hơn deep learning (RealMLP)
3. Ngưỡng quyết định có thể điều chỉnh theo khẩu vị rủi ro: 0.50 (mặc định), 0.35 (tối ưu F1), 0.26 (ưu tiên Recall / tối thiểu chi phí khi FN nặng gấp 5 lần FP)

## 📂 Cấu trúc thư mục

```
├── 01_EDA_thong_so_chinh.ipynb   # Làm sạch dữ liệu, xử lý ngoại lai, EDA
├── 02_baseline.ipynb             # Feature engineering, chọn baseline
├── 03_cai_tien.ipynb             # 8 bước cải tiến, SHAP, chọn mô hình
├── Data_cleaned/                 # 11 bảng dữ liệu đã làm sạch
└── 04_models/
    ├── best_model.pkl            # Pipeline hoàn chỉnh (tiền xử lý + XGBoost)
    ├── preprocessing_pipeline.pkl
    ├── model_metrics.json        # Chỉ số, ngưỡng, danh sách đặc trưng
    └── *.png                     # Biểu đồ kết quả, SHAP, confusion matrix
```

## 🚀 Cách chạy

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost lightgbm optuna shap matplotlib seaborn
```

Chạy các notebook theo thứ tự 01 → 02 → 03 (có thể chạy trên Google Colab).

Dùng mô hình đã huấn luyện:

```python
import joblib
model = joblib.load("04_models/best_model.pkl")
risk_score = model.predict_proba(X_new)[:, 1]   # X_new gồm 12 đặc trưng trong model_metrics.json



