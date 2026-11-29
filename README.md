# Constrained Hyperparameter Optimization of a Random Forest: Accuracy vs. Inference Cost

> **Author:** `<Họ tên – MSSV>` · **Course:** Nhập môn Tối ưu hóa (Văn Lang University) · **Repo:** `https://github.com/<your-username>/optimization-rf-accuracy-cost` · **Release:** `v1.0`

Tìm cấu hình Random Forest **chính xác nhất** trong giới hạn **chi phí suy luận** cho trước (bài toán tối ưu có ràng buộc, black-box), so sánh Random Search, Grid Search, Genetic Algorithm, Particle Swarm Optimization và Differential Evolution với cùng ngân sách 80 lần đánh giá, 10 random seed.

## Problem
Một mô hình nhận diện chữ số viết tay cần chạy trên thiết bị hạn chế tài nguyên. Random Forest mặc định chính xác nhưng tốn chi phí suy luận ~3× so với mức cho phép. Câu hỏi: **cấu hình nào tối đa hóa độ chính xác khi chi phí suy luận ≤ C_MAX = 300?** và phương pháp tìm kiếm nào làm việc đó hiệu quả/ổn định nhất với ngân sách đánh giá hạn chế?

## Optimization Formulation
- **Biến quyết định** x = (`n_estimators` ∈ [5,150], `max_depth` ∈ [2,30], `min_samples_leaf` ∈ [1,10], `max_features` ∈ [0.10,1.00] bước 0.05) – 4 biến nguyên/rời rạc.
- **Hàm mục tiêu:** min f(x) = 1 − accuracy trên **validation** của RF huấn luyện trên train (`random_state=0` nên f là hàm tất định theo x).
- **Ràng buộc:** g(x) = cost(x) − C_MAX ≤ 0, với cost(x) = *số nút trung bình phải duyệt cho 1 mẫu (cộng trên mọi cây)*; cộng thêm ràng buộc hộp lên x.
- **Xử lý ràng buộc:** quy tắc "khả thi luôn tốt hơn bất khả thi": obj = f(x) nếu khả thi, ngược lại obj = 1 + (cost − C_MAX)/C_MAX.
- **Kiểm chứng proxy:** cost tương quan mạnh với latency đo thật (Spearman ρ = 0.968, 60 cấu hình ngẫu nhiên).

## Dataset
UCI *Optical Recognition of Handwritten Digits* (qua `sklearn.datasets.load_digits`): 1 797 mẫu, 64 đặc trưng, 10 lớp; chia phân tầng 60/20/20 (train/val/test, `random_state=0`). **Test chỉ dùng một lần ở bước cuối.** Chi tiết nguồn: [`data/README.md`](data/README.md).

## Method
| Vai trò | Phương pháp | Ghi chú |
|---|---|---|
| Baseline | B0 `RandomForest` mặc định (100 cây) | mốc không ràng buộc |
| Baseline | B1 RF nhỏ theo kinh nghiệm (30 cây, depth 8) | chọn trước, không tune |
| Baseline tìm kiếm | Random Search, Grid Search (64 điểm) | cùng ngân sách |
| Phương pháp chính | **GA** (pop 16, tournament, arithmetic crossover, Gaussian mutation, elitism 2), **PSO** (16 hạt, w=0.72, c1=c2=1.5), **DE** (SciPy, best1bin, 16 cá thể) | không dùng gradient vì f không khả vi (biến nguyên, RF) |

Giao thức công bằng: cùng dữ liệu/metric, cùng ngân sách **80 evaluations** (Grid: 64), 10 seed (0–9), mỗi lần đánh giá được log vào `results/evaluations.csv`.

## Key Results
**Bảng 1 – So sánh phương pháp tìm kiếm (validation, ràng buộc cost ≤ 300).**

| Method | Runs | Feasible runs | Mean ± std best val. error | Median | Median evals to 1st feasible | Reached ≤5% error | Mean runtime (s) | p vs Random* |
|---|---|---|---|---|---|---|---|---|
| Random | 10 | 100% | 4.54% ± 0.81% | 4.74% | 4.5 | 50% | 21.9 | — |
| Grid | 1 | 100% | 3.90% (1 run) | 3.90% | 1 | 100% | 21.5 | — |
| GA | 10 | 100% | 4.12% ± 0.91% | 3.90% | 4.5 | 90% | 11.4 | 0.084 |
| PSO | 10 | 100% | 4.15% ± 0.78% | 3.90% | 4.5 | 80% | 8.0 | 0.132 |
| DE | 10 | 100% | 3.93% ± 0.42% | 3.90% | 2.5 | 100% | 13.3 | 0.041 |

\* Mann-Whitney U một phía (H1: lỗi thấp hơn Random), 10 vs 10 seed, chưa hiệu chỉnh đa so sánh.

![convergence](figures/fig_convergence.png)
![stability](figures/fig_stability.png)

**Bảng 2 – Cấu hình cuối và baseline (test chỉ đánh giá một lần).**

| Configuration | Val. error | Cost (nodes/sample) | Feasible (≤300) | Test accuracy [95% Wilson CI] | Latency (µs/sample) |
|---|---|---|---|---|---|
| B0: sklearn default RF (100 cây) | 3.62% | 869.5 | **no** | 98.06% [96.04%, 99.05%] | 23.3 |
| B1: RF nhỏ theo kinh nghiệm (30 cây, depth 8) | 5.01% | 242.2 | yes | 94.44% [91.58%, 96.38%] | 6.6 |
| B2: Random Search (best of 10 seeds) | 3.06% | 209.7 | yes | 95.56% [92.90%, 97.25%] | 5.9 |
| FINAL h*: DE (best of 10 seeds) | 3.06% | 298.8 | yes | 95.83% [93.24%, 97.46%] | 7.8 |

**Nghiệm chọn h\*** (theo quy tắc đặt trước): **DE** với `n_estimators=37, max_depth=22, min_samples_leaf=2, max_features=0.55`: val. error 3.06%, cost 298.8, test accuracy 95.83%.

![pareto](figures/fig_pareto.png)

**Bảng 3 – Sensitivity theo mức ràng buộc (DE, 5 seed).**

| C_MAX | Best feasible val. error (mean ± std, 5 seeds) |
|---|---|
| 100 | 6.18% ± 0.91% |
| 200 | 4.12% ± 0.50% |
| 300 | 3.84% ± 0.54% |
| 500 | 3.62% ± 0.62% |
| 1000 | 2.84% ± 0.36% |

![sensitivity](figures/fig_sensitivity.png)

### Kết luận / quyết định
- Dưới ràng buộc cost ≤ 300, cấu hình h\* đạt test accuracy 95.83%, so với 98.06% của RF mặc định (không khả thi) nhưng latency thấp hơn ≈ 3.0×.
- Cả 3 thuật toán quần thể và Grid đều đạt val. error trung vị 3.90%, tốt hơn Random Search (4.74%); **chỉ DE khác Random có ý nghĩa ở mức 5%** (p = 0.041; GA 0.084, PSO 0.132). Với 4 biến và ngân sách 80, **chưa đủ bằng chứng để nói metaheuristic vượt hẳn Grid Search có cấu trúc**.
- Chênh lệch test accuracy giữa các cấu hình đã tune nằm trong khoảng tin cậy của nhau (test chỉ 360 mẫu); h\* và B2 (Random Search) bằng nhau trên validation, B2 rẻ hơn (cost 209.7) – lựa chọn thực tế có thể ưu tiên B2 nếu cần dư địa chi phí.

## How to Run
```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.12 (đã chạy trên 3.12.3)
pip install -r requirements.txt
python -m src.run_experiments --budget 80 --seeds 10 --c-max 300   # ~15 phút, 1 CPU
python -m src.sensitivity        # sensitivity theo C_MAX
python -m src.latency_check      # kiểm chứng proxy chi phí
python -m src.final_evaluation   # chốt h*, đánh giá test một lần
python -m src.analyze            # bảng tổng hợp + hình
```
Hoặc mở `notebooks/optimization_rf_accuracy_cost.ipynb` (đọc log đã sinh; có ô chạy lại thí nghiệm nhỏ). Seed: dữ liệu `0`, mô hình `0`, thuật toán `0–9`. Phiên bản thư viện: `results/config.json`. Số runtime phụ thuộc phần cứng (Xeon 2.3 GHz, 1 luồng).

## Repository Structure
```
├─ README.md   requirements.txt   .gitignore
├─ src/        problem.py (x, f, ràng buộc, logging) · optimizers.py · run_experiments.py
│              sensitivity.py · latency_check.py · final_evaluation.py · analyze.py
├─ notebooks/  optimization_rf_accuracy_cost.ipynb
├─ results/    evaluations.csv (mọi lần đánh giá) · runs.csv · summary_methods.csv · final_comparison.csv · ...
├─ figures/    hình dùng trong README/báo cáo
├─ report/     báo cáo (docx/pdf) + tóm tắt 1 trang
└─ data/       README.md (nguồn dữ liệu)
```

## Limitations
- Chỉ 4 biến và một dataset nhỏ (359 mẫu validation: độ phân giải lỗi 0.28%); kết luận về thứ hạng phương pháp có thể không khái quát.
- Chi phí suy luận là proxy (số nút duyệt); tương quan với latency cao (ρ = 0.97) nhưng latency thật phụ thuộc phần cứng.
- Chọn h\* là "tốt nhất trong 10 seed" nên val. error của h\* hơi lạc quan; test (360 mẫu) có khoảng tin cậy ±~2%.
- Chưa so sánh với Bayesian optimization (Optuna/TPE) hay tối ưu đa mục tiêu NSGA-II.

## AI assistance / Công cụ hỗ trợ
Mã nguồn khung, thí nghiệm và bản nháp README/báo cáo được tạo với sự hỗ trợ của **Claude (Anthropic)**. Sinh viên chịu trách nhiệm kiểm chứng. Checklist cần tự hoàn thành trước khi nộp (đánh dấu khi đã làm thật):
- [ ] Đọc và giải thích được `problem.py` (x, f, ràng buộc, penalty) và từng thuật toán trong `optimizers.py`.
- [ ] Chạy lại toàn bộ pipeline trên máy cá nhân và đối chiếu số liệu với `results/`.
- [ ] Kiểm tra nguồn/giấy phép dataset và điền tên/MSSV/link repo.

## References
- Alpaydin, E., Kaynak, C. *Optical Recognition of Handwritten Digits*. UCI ML Repository.
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12.
- Storn, R., Price, K. (1997). Differential Evolution. J. Global Optimization 11.
