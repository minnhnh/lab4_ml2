# Labwork 4 - Checklist của Nguyễn Hoàng Anh

**Random Forest, so sánh với Decision Tree và viết phần báo cáo tương ứng**

Hoàng Anh dùng lại dữ liệu, cách chia tập và các hàm mình đã chuẩn bị nhé. Mình đã chạy xong Decision Tree trên cả Spambase và Dry Bean. Phần của bạn là huấn luyện rừng 100 cây trên từng bộ rồi so sánh hai mô hình trên đúng từng mẫu test.

[Đề gốc, trang 1 và 2](docs/TD-Classification-II.pdf) · [Quy ước thực nghiệm](docs/LABWORK_REQUIREMENTS.md) · [README](README.md) · [Notebook Decision Tree](notebooks/02_decision_tree.ipynb)

Các tên file mới dưới đây là gợi ý để hai phần dễ ghép với nhau. Riêng `rf_metrics.csv` cần theo đúng các cột trong [bảng DT](outputs/tables/dt_metrics.csv). Khi làm đến đâu, bạn có thể đánh dấu vào ô tương ứng trong bản Markdown.

## Phân công

| Phần việc | Phụ trách | Tình trạng |
| --- | --- | --- |
| Dữ liệu, phân tích ban đầu, tiền xử lý, chia tập và kiểm tra trùng mẫu | Nguyễn Hoàng Minh | Đã xong |
| Decision Tree (DT), cắt tỉa, đánh giá, vẽ cây và phân tích lỗi | Nguyễn Hoàng Minh | Đã xong |
| Bootstrap, Random Forest (RF), bỏ phiếu và đánh giá | Nguyễn Hoàng Anh | Bước 1 đến 10 |
| So sánh DT và RF trên cả hai bộ | Nguyễn Hoàng Anh | Bước 11 |
| Notebook RF, notebook so sánh và nội dung báo cáo tương ứng | Nguyễn Hoàng Anh | Bước 12 |
| Ghép báo cáo, rà số liệu và kết luận | Cả hai | Sau khi có kết quả RF |

## Lịch 7 ngày dự kiến

| Ngày | Bước | Kết quả cần có |
| --- | --- | --- |
| 1 | 1, 2, 3 | Chạy được môi trường, lấy đúng tập dữ liệu, kiểm tra cách tạo bootstrap |
| 2 | 4, 5 | Rừng 100 cây và hàm bỏ phiếu đã kiểm thử |
| 3 | 6, 7 | Kết quả theo số cây, số đặc trưng và tiêu chí chia nút |
| 4 | 8 | Chốt hai cấu hình bằng dữ liệu train |
| 5 | 9, 10 | Điểm test, dự đoán từng mẫu, hình và phân tích lỗi |
| 6 | 11 | Bảng so sánh, đo thời gian và bản nháp nhận xét |
| 7 | 12 | Hai notebook chạy lại được, phần báo cáo và kiểm thử hoàn chỉnh |

## Bước 1 - Kiểm tra repository và môi trường

- [ ] Cập nhật phiên bản mới nhất của `main`. Đọc [README](README.md), [đề bài](docs/TD-Classification-II.pdf) và [quy ước chung](docs/LABWORK_REQUIREMENTS.md).
- [ ] Tạo môi trường Python riêng, cài các phiên bản trong [requirements.txt](requirements.txt) và chạy `pip check`. Các lệnh cho Windows có ở cuối README.
- [ ] Chạy [00_environment.ipynb](notebooks/00_environment.ipynb) để kiểm tra kernel và thư viện.
- [ ] Chạy [01_eda.ipynb](notebooks/01_eda.ipynb) để tải hoặc đọc dữ liệu và xem phân bố lớp.
- [ ] Đọc [02_decision_tree.ipynb](notebooks/02_decision_tree.ipynb). Có thể đặt `REBUILD_CV = False` khi xem nhanh để dùng kết quả kiểm định chéo (CV) đã lưu.
- [ ] Chạy `python -m unittest discover -s tests -v` từ thư mục gốc bằng Python của môi trường vừa tạo.

| Thiết lập | Giá trị nhóm đang dùng |
| --- | --- |
| Python | 3.13.7 |
| Seed | 42 |
| Train/test | 80/20 |
| CV trên train | 5 fold, giữ các mẫu trùng trong cùng nhóm |
| Số cây trong mỗi rừng chính | 100 |

**Xong khi** chạy được các notebook và 24 kiểm thử hiện có đều đạt với dữ liệu cục bộ. Giữ nguyên cấu hình và kết quả DT của mình.

## Bước 2 - Dùng đúng dữ liệu và kiểm tra data leakage

- [ ] Dùng [load_split](src/splits.py) và [chỉ số chia tập](outputs/tables/data_split_indices.csv) để lấy đúng các dòng train và test của mỗi bộ.
- [ ] Kiểm tra số dòng, thứ tự cột, số lớp và [phân bố lớp](outputs/tables/class_distribution.csv).
- [ ] Kiểm tra cả mã dòng và toàn bộ đặc trưng giữa train và test. Trong mỗi lượt CV cũng kiểm tra phần dùng để học với phần validation.
- [ ] Giữ nhãn `Class`, mã dòng và các cột `dataset`, `split`, `group`, `fold` ngoài ma trận đặc trưng.
- [ ] Dùng trực tiếp các biến số gốc như phần DT. Không tự chia lại tập, xóa thêm dòng lặp, chuẩn hóa hoặc chạy PCA.
- [ ] Khi chọn cấu hình, chỉ dùng [5 fold đã lưu](outputs/tables/train_cv_folds.csv) trong tập train. Giữ tập test cho Bước 9.

```python
from src.splits import load_split
from src.validation import load_training_cv

name = "spambase"  # Đổi thành "dry_bean" cho bộ thứ hai
X_train, X_test, y_train, y_test = load_split(name)
X_cv, y_cv, cv = load_training_cv(name)
assert X_cv.equals(X_train) and y_cv.equals(y_train)
```

Các cặp chỉ số trong `cv` là vị trí dòng. Dùng `.iloc` trên đúng thứ tự vừa nhận. Khi xuất dự đoán thì lấy mã dòng gốc từ `X_test.index`.

| Dataset | Train | Test | Đặc trưng | Lớp |
| --- | ---: | ---: | ---: | ---: |
| Spambase | 3.680 | 921 | 57 | 2 |
| Dry Bean | 10.888 | 2.723 | 16 | 7 |

**Xong khi** cả hai bộ khớp bảng trên, không có mẫu trùng toàn bộ đầu vào giữa hai phía của từng lần chia. Các hàm dùng chung nằm trong [datasets.py](src/datasets.py), [splits.py](src/splits.py), [validation.py](src/validation.py) và [config.py](src/config.py).

## Bước 3 - Kiểm tra 100 mẫu bootstrap cho mỗi bộ

Bootstrap là lấy mẫu có hoàn lại. Một dòng train có thể xuất hiện nhiều lần trong tập học của một cây, trong khi một số dòng khác không được chọn lần nào.

| Dataset | Số mẫu bootstrap của rừng chính | Số lượt lấy mẫu cho mỗi cây khi học toàn bộ train |
| --- | ---: | ---: |
| Spambase | 100 | 3.680 |
| Dry Bean | 100 | 10.888 |

- [ ] Chuẩn bị hàm đọc các chỉ số bootstrap của từng cây. Nếu dùng `RandomForestClassifier`, lấy `estimators_samples_` sau khi fit ở Bước 4. Tránh tự lấy mẫu trước rồi lại bật bootstrap trong mô hình.
- [ ] Đối chiếu chỉ số với đúng phần dữ liệu đã truyền vào `fit`. Khi chạy CV, mỗi cây chỉ được lấy mẫu từ 4 fold dùng để học.
- [ ] Kiểm tra mỗi cây có đúng số lượt lấy bằng số dòng đầu vào với `max_samples=None`.
- [ ] Đếm số mã dòng duy nhất, số lượt lặp và số lần từng dòng được chọn. Hai dòng gốc có cùng đặc trưng vẫn là hai mã dòng khác nhau.
- [ ] Xác định các dòng không được chọn, gọi là Out-of-Bag (OOB). Kiểm tra số dòng duy nhất cộng số dòng OOB bằng kích thước tập học của cây.
- [ ] Đối chiếu khi dùng lại seed 42 và xác nhận không có mẫu test trong bootstrap.
- [ ] Tổng hợp tỷ lệ và vẽ phân bố trên 100 cây. Kiểm tra lại với hai rừng cuối ở Bước 9.

Khi lấy có hoàn lại n lượt từ n dòng, tỷ lệ dòng duy nhất kỳ vọng là `1 - (1 - 1/n)^n`, xấp xỉ 63,2% với hai tập này. Tỷ lệ OOB trung bình tương ứng khoảng 36,8%. Mỗi cây có thể dao động quanh hai mức đó.

**Đầu ra** gồm `src/rf_bootstrap.py`, `outputs/tables/rf_bootstrap_summary.csv` và `outputs/figures/rf_bootstrap_distribution.png`.

**Xong khi** thống kê phản ánh đúng các mẫu mà 100 cây thực sự dùng trên mỗi bộ và có bằng chứng về lấy mẫu có hoàn lại.

## Bước 4 - Xây dựng Random Forest ban đầu

- [ ] Dùng `RandomForestClassifier` trên cả hai bộ với cấu hình ban đầu bên dưới.
- [ ] Kiểm tra `len(forest.estimators_) == 100` và đối chiếu bootstrap từ Bước 3.
- [ ] Kiểm tra số đặc trưng mỗi cây xét tại từng nút chia qua `max_features_`.
- [ ] Lưu mã cây, độ sâu thực tế, số nút, số lá, số lượt lấy mẫu, số dòng duy nhất và số dòng OOB.
- [ ] Đo thời gian fit. Sau Bước 5, dùng hàm bỏ phiếu để tính accuracy trên train, accuracy CV và Macro F1 cho từng bộ.
- [ ] Lưu cả kết quả từng fold và kết quả gộp. Chưa chấm test.

```python
from sklearn.ensemble import RandomForestClassifier
from src.config import N_TREES, RANDOM_STATE

forest = RandomForestClassifier(
    n_estimators=N_TREES,
    criterion="gini",
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    bootstrap=True,
    max_samples=None,
    random_state=RANDOM_STATE,
    n_jobs=1,
)
forest.fit(X_train, y_train)
```

Với `sqrt`, số đặc trưng dự kiến xét ở mỗi nút là 7 trên 57 của Spambase và 4 trên 16 của Dry Bean. Tập đặc trưng được chọn ngẫu nhiên lại ở mỗi nút chia. Đừng chọn cố định một bộ cột cho cả cây.

**Đầu ra** gồm `src/rf_baseline.py` và ba bảng trong `outputs/tables/` là `rf_baseline.csv`, `rf_baseline_folds.csv`, `rf_tree_statistics.csv`.

**Xong khi** mỗi rừng có đủ 100 cây, có thống kê độ phức tạp và điểm train, validation theo cùng cách bỏ phiếu.

## Bước 5 - Đếm phiếu của từng cây

Đề yêu cầu majority voting. Ví dụ, nếu 37 cây chọn thư thường và 63 cây chọn spam thì rừng dự đoán spam. Với Dry Bean, lấy giống nhận nhiều phiếu nhất trong 7 giống, kể cả khi số phiếu dẫn đầu dưới 50.

- [ ] Lấy nhãn dự đoán riêng của từng cây và tạo ma trận có một hàng cho mỗi mẫu, một cột cho mỗi cây.
- [ ] Kiểm tra cách mã hóa lớp. Với cây con của rừng scikit-learn, ánh xạ chỉ số lớp về đúng nhãn trong `forest.classes_`. Đặc biệt lưu ý tên giống đậu ở Dry Bean.
- [ ] Đếm số phiếu theo lớp, chọn lớp có số phiếu cao nhất.
- [ ] Khi hòa phiếu, lấy lớp đứng trước theo thứ tự cố định của `forest.classes_`. Ghi nhận số lần hòa, không nhìn nhãn thật để quyết định.
- [ ] Kiểm tra tổng phiếu mỗi mẫu bằng số cây đang dùng. Với rừng chính, tổng phải bằng 100.
- [ ] Viết kiểm thử cho hai lớp, nhiều lớp, hòa phiếu, ánh xạ tên lớp và trường hợp đếm nhãn khác với lấy trung bình xác suất.
- [ ] Dùng chung hàm này cho train, validation và test. Hoàn thiện các điểm ở Bước 4 trước khi sang Bước 6.

Hàm [predict của RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html#sklearn.ensemble.RandomForestClassifier.predict) chọn lớp có xác suất trung bình cao nhất. Kết quả có thể khác với đếm trực tiếp nhãn từng cây. Nếu dùng `forest.score()` hoặc cách chấm mặc định của thư viện, cần kiểm tra lại vì có thể đang chấm theo cách tổng hợp xác suất.

**Đầu ra** gồm `src/rf_voting.py` và `tests/test_rf_voting.py`.

**Xong khi** mỗi cây đóng một phiếu, tất cả nhãn đều hợp lệ và kết quả xử lý hòa phiếu có thể tái lập.

## Bước 6 - Ảnh hưởng của số lượng cây

Phần này giúp giải thích hiệu quả và chi phí khi tăng số cây. Mô hình chính vẫn phải dùng đúng 100 cây.

```python
tree_counts = [1, 5, 10, 20, 30, 50, 75, 100]
```

- [ ] Chạy đủ 8 mức trên cả hai bộ với 5 fold đã lưu. Giữ nguyên các tham số khác.
- [ ] Tính accuracy train, accuracy validation, tỷ lệ sai, Macro F1 và độ lệch chuẩn accuracy giữa 5 fold.
- [ ] Đo riêng thời gian fit và thời gian dự đoán có đếm phiếu.
- [ ] Vẽ accuracy, tỷ lệ sai, thời gian fit và thời gian dự đoán theo số cây. Có thể ghép thành 4 ô trong một hình.
- [ ] Nhận xét mức thay đổi từ 1 lên 100 cây, khoảng bắt đầu ổn định và lợi ích thực tế khi tăng từ 50 lên 100 cây.

Có thể lấy lần lượt các cây đầu tiên của cùng một rừng để so sánh dự đoán. Muốn báo cáo thời gian huấn luyện ở từng mức thì cần fit riêng với đúng số cây. Rừng một cây ở đây vẫn dùng bootstrap và chọn đặc trưng ngẫu nhiên, nên dùng kết quả DT của mình làm mốc riêng khi so sánh hai mô hình.

**Đầu ra** gồm `src/rf_n_estimators.py`, `outputs/tables/rf_n_estimators.csv`, `outputs/tables/rf_n_estimators_folds.csv` và `outputs/figures/rf_n_estimators.png`.

**Xong khi** có đủ 8 mức cho mỗi bộ, dùng dữ liệu train và validation trong suốt thí nghiệm.

## Bước 7 - Số đặc trưng và tiêu chí chia nút

Giữ nguyên 100 cây để so sánh tác động của `max_features` và hai tiêu chí `gini`, `entropy`.

| max_features | Spambase | Dry Bean |
| --- | ---: | ---: |
| `"log2"` | 5 | 4 |
| `"sqrt"` | 7 | 4 |
| `0.25` | 14 | 4 |
| `0.5` | 28 | 8 |
| `1.0` | 57 | 16 |

- [ ] Với Dry Bean, ba mức đầu cùng cho 4 đặc trưng. Chạy một lần cho mỗi giá trị thực sự khác nhau, có thể bổ sung mức 2 đặc trưng.
- [ ] So sánh Gini và Entropy trên cùng các mức số đặc trưng, seed và fold.
- [ ] Tính accuracy validation, Macro F1, tỷ lệ sai và thời gian.
- [ ] So sánh độ sâu trung bình và số lá trung bình của các cây.
- [ ] Phân tích riêng từng bộ. So với mức xét tất cả các biến, chọn ít biến hơn giúp hay làm giảm accuracy, và tiết kiệm được bao nhiêu thời gian?

Giữ `1.0` làm đối chứng. Cấu hình RF cuối phải chọn ngẫu nhiên một tập con đặc trưng ở từng nút theo đề.

**Đầu ra** gồm `src/rf_features.py`, `outputs/tables/rf_features.csv`, `outputs/tables/rf_features_folds.csv` và `outputs/figures/rf_features.png`.

**Xong khi** có số liệu giải thích lựa chọn tiêu chí chia nút và số đặc trưng cho từng bộ.

## Bước 8 - Kiểm soát overfitting và chốt cấu hình

Mình đề xuất thử khoảng 20-30 cấu hình hợp lý cho mỗi bộ trong thời gian còn lại. Dựa vào Bước 7 để thu hẹp lựa chọn trước khi chạy. Không cần chạy mọi tổ hợp trong bảng.

| Tham số | Giá trị gợi ý |
| --- | --- |
| `n_estimators` | 100 |
| `max_depth` | 7, 10, 15, None |
| `min_samples_leaf` | 1, 2, 5, 10 |
| `min_samples_split` | 2, 5, 10 |
| `criterion` | Gini, Entropy |
| `max_features` | Các mức phù hợp từ Bước 7 |

- [ ] So sánh accuracy trên train và validation. Tính chênh lệch theo điểm phần trăm.
- [ ] Thử giới hạn độ sâu, tăng số mẫu tối thiểu ở lá hoặc tăng số mẫu để tách một nút.
- [ ] Tính Macro F1, số lá và độ sâu trung bình của rừng.
- [ ] Tính thêm OOB score nếu có thời gian. Báo cáo rõ cách tổng hợp dự đoán và số mẫu có phiếu OOB.
- [ ] Chọn cấu hình cuối cho mỗi bộ và lưu lại trước khi chấm test.

**Lưu ý về OOB.** Một dòng có thể vắng mặt trong mẫu bootstrap của một cây nhưng một dòng khác có cùng đặc trưng vẫn có mặt. Vì vậy, mình dùng 5 fold giữ nguyên nhóm làm căn cứ chọn mô hình. OOB chỉ để đối chiếu thêm. Nếu đếm phiếu OOB trực tiếp thì chỉ lấy các cây không học dòng đang xét. Số phiếu mỗi dòng lúc này có thể khác nhau. Nếu dùng điểm mặc định của thư viện, ghi rõ cách tổng hợp xác suất.

**Quy tắc chọn cây đề xuất.** Để thống nhất với DT, lấy accuracy trung bình cao nhất qua 5 fold trừ đi một sai số chuẩn của chính cấu hình đó. Sai số chuẩn bằng độ lệch chuẩn mẫu của 5 giá trị accuracy chia cho căn bậc hai của 5. Trong nhóm đạt ngưỡng, ưu tiên rừng có số lá trung bình mỗi cây thấp hơn qua các fold. Nếu bằng nhau, xét tiếp accuracy trung bình rồi Macro F1 gộp. Khoảng cách train và validation nhỏ vẫn có thể đi kèm accuracy thấp trên cả hai, nên đừng chỉ tối thiểu hóa chênh lệch này.

**Đầu ra** gồm `src/rf_tuning.py`, `outputs/tables/rf_tuning.csv`, `outputs/tables/rf_tuning_folds.csv`, `outputs/tables/rf_selected.csv` và `outputs/figures/rf_overfitting.png`.

**Xong khi** giải thích được mức độ học quá khớp và lựa chọn của từng bộ, có hai cấu hình cuối được chốt bằng dữ liệu train.

## Bước 9 - Đánh giá chính thức trên tập test

- [ ] Đọc lại `rf_selected.csv` và fit từng rừng trên toàn bộ tập train tương ứng.
- [ ] Xác nhận mỗi rừng có 100 cây, bootstrap đúng và chỉ dùng tập con đặc trưng ở mỗi nút.
- [ ] Dự đoán trên test bằng hàm bỏ phiếu ở Bước 5. Lưu phiếu theo lớp, nhãn thắng và số lần hòa.
- [ ] Đếm số mẫu đúng và sai. Tính accuracy, error rate và chênh lệch accuracy train với test.
- [ ] Tính Precision, Recall và F1 từng lớp. Lấy trung bình đều giữa các lớp cho Macro Precision, Macro Recall và Macro F1.
- [ ] Đo riêng thời gian huấn luyện và dự đoán cả tập test. Tính cả thời gian đếm phiếu vào phần dự đoán.
- [ ] Lưu dự đoán theo mã dòng gốc. Không điều chỉnh tham số dựa trên kết quả test hay ghi đè kết quả DT.

| Dataset | Mẫu test | Phiếu trên mỗi mẫu |
| --- | ---: | ---: |
| Spambase | 921 | 100 |
| Dry Bean | 2.723 | 100 |

Dùng đúng thứ tự cột của `rf_metrics.csv` như sau. Cột `model` ghi `RF`. Trong CSV lưu tỷ lệ từ 0 đến 1 và thời gian theo giây. Khi đưa vào báo cáo mới đổi sang phần trăm hoặc mili giây.

```csv
dataset,model,n_train,n_test,n_correct,n_errors,train_accuracy,test_accuracy,test_error_rate,fit_seconds,predict_seconds
```

Cấu trúc của `rf_test_predictions.csv` giống [bảng dự đoán DT](outputs/tables/dt_test_predictions.csv).

```csv
dataset,row_id,actual,predicted
```

**Đầu ra** gồm `src/rf_final.py` và các file sau trong `outputs/tables/`.

- `rf_metrics.csv`
- `rf_test_macro.csv`
- `rf_test_classes.csv`
- `rf_test_predictions.csv`
- `rf_test_votes.csv`

**Xong khi** có đúng 3.644 dự đoán, mỗi cặp `dataset` và `row_id` xuất hiện một lần. Với từng bộ, số đúng cộng số sai bằng số mẫu test, accuracy cộng error rate bằng 1 trong giới hạn làm tròn.

## Bước 10 - Vẽ hình và phân tích lỗi Random Forest

### 10.1. Ma trận nhầm lẫn

- [ ] Vẽ một ma trận cho Spambase và một ma trận cho Dry Bean.
- [ ] Đặt nhãn thật theo hàng và nhãn dự đoán theo cột. Hiển thị số lượng và phần trăm theo từng hàng.
- [ ] Giữ cùng thứ tự nhãn và cách trình bày với hình [Spambase](outputs/figures/dt_spambase_confusion.png) và [Dry Bean](outputs/figures/dt_dry_bean_confusion.png) của DT.
- [ ] Chỉ ra chiều nhầm lẫn chính và số mẫu tương ứng.

### 10.2. Feature importance

- [ ] Tính mức đóng góp của từng đặc trưng trên toàn rừng. Xếp hạng và vẽ 8 biến đứng đầu mỗi bộ.
- [ ] Dùng mức giảm độ hỗn tạp có trọng số để đối chiếu với [hình DT](outputs/figures/dt_importance.png).
- [ ] Nhận xét biến nào đổi thứ hạng. Chỉ số dựa trên độ hỗn tạp có thể ưu tiên các biến có nhiều giá trị phân biệt. Tránh suy ra quan hệ nhân quả từ thứ hạng này.

### 10.3. Mức đồng thuận giữa các cây

- [ ] Lấy số phiếu cao nhất và cao thứ hai của từng mẫu. Tính chênh lệch giữa hai số này.
- [ ] So sánh phân bố chênh lệch phiếu của nhóm dự đoán đúng với nhóm sai.
- [ ] Chọn ví dụ thực tế có mã dòng để giải thích các trường hợp đúng, sai hoặc hòa phiếu.

Ví dụ minh họa cho bài toán hai lớp. Khi viết báo cáo, thay bằng số đo thật.

| Mẫu | Phiếu A | Phiếu B | Dự đoán | Chênh lệch |
| --- | ---: | ---: | --- | ---: |
| A | 98 | 2 | A | 96 |
| B | 52 | 48 | A | 4 |
| C | 47 | 53 | B | 6 |

Hai mẫu đầu được dự đoán cùng lớp nhưng mức đồng thuận rất khác nhau. Với Dry Bean, lấy hai lớp dẫn đầu trong cả 7 lớp.

### 10.4. Một cây đại diện

- [ ] Chọn một cây có độ sâu gần trung vị của rừng và ghi lại mã cây. Nếu chọn nhiều cây tương đương có thể lấy mã nhỏ nhất.
- [ ] Vẽ cây, ghi rõ đây là một trong 100 cây và ghi giới hạn độ sâu nếu chỉ hiện vài tầng đầu.
- [ ] Lần theo một mẫu từ gốc đến lá, rồi đối chiếu phiếu của cây đó với kết quả bỏ phiếu của cả rừng.

**Đầu ra đề xuất**

```text
src/rf_analysis.py
src/rf_plots.py
outputs/figures/rf_spambase_confusion.png
outputs/figures/rf_dry_bean_confusion.png
outputs/figures/rf_importance.png
outputs/figures/rf_voting_margin.png
outputs/figures/rf_representative_tree.png
outputs/tables/rf_confusion.csv
outputs/tables/rf_importance.csv
outputs/tables/rf_errors.csv
```

**Xong khi** các hình có số liệu đối chiếu được, có ví dụ về lỗi từng bộ và giải thích được cách rừng đưa ra quyết định.

## Bước 11 - So sánh Decision Tree và Random Forest

Đây là phần cần dành đủ thời gian. Trang 2 của đề yêu cầu bảng so sánh trên hai bộ và thảo luận về hiệu quả phân loại, overfitting, khả năng giải thích và chi phí tính toán.

### 11.1. Hiệu quả phân loại

Dùng [kết quả DT](outputs/tables/dt_metrics.csv) và [Macro F1 của DT](outputs/tables/dt_test_macro.csv) làm mốc. Các ô RF còn trống để điền sau Bước 9.

| Dataset | Model | Accuracy test | Error rate | Macro F1 | Số lỗi |
| --- | --- | ---: | ---: | ---: | ---: |
| Spambase | DT | 91,21% | 8,79% | 0,9061 | 81 |
| Spambase | RF | | | | |
| Dry Bean | DT | 91,48% | 8,52% | 0,9279 | 232 |
| Dry Bean | RF | | | | |

- [ ] Ghép `dt_metrics.csv` và `rf_metrics.csv` theo chiều dọc, đủ 4 dòng phân biệt bằng `dataset` và `model`.
- [ ] Tính thay đổi accuracy theo điểm phần trăm bằng `100 * (accuracy_RF - accuracy_DT)` với dữ liệu tỷ lệ trong CSV.
- [ ] Tính số lỗi giảm bằng `errors_DT - errors_RF` và tỷ lệ giảm lỗi tương đối bằng `100 * (errors_DT - errors_RF) / errors_DT`. Nếu âm thì số lỗi đã tăng.
- [ ] So sánh Macro F1 và phân tích kết quả riêng từng bộ. Kết luận theo số liệu thực tế.

### 11.2. Overfitting

| Dataset | Model | Accuracy train | Accuracy test | Chênh lệch, điểm phần trăm |
| --- | --- | ---: | ---: | ---: |
| Spambase | DT | 94,73% | 91,21% | 3,52 |
| Spambase | RF | | | |
| Dry Bean | DT | 92,36% | 91,48% | 0,88 |
| Dry Bean | RF | | | |

- [ ] So sánh chênh lệch train với test và kết quả CV của hai mô hình.
- [ ] Thảo luận vai trò của bootstrap, chọn ngẫu nhiên đặc trưng và độ phức tạp của từng cây.
- [ ] Nhớ là DT của mình đã được cắt tỉa. Nếu RF có accuracy test cao hơn nhưng chênh lệch train với test cũng lớn hơn thì giải thích cả hai kết quả.

### 11.3. Khả năng giải thích

- [ ] So sánh độ sâu và số lá của cây đơn với phân bố của 100 cây trong RF.
- [ ] So sánh thứ hạng các đặc trưng.
- [ ] Lấy cùng một mẫu, giải thích đường đi của DT và kết quả bỏ phiếu của RF. Nêu rõ giới hạn khi dùng một cây đại diện để giải thích cả rừng.

### 11.4. Chi phí tính toán

- [ ] Đo lại DT và RF trên cùng máy, cùng môi trường và cùng tập dữ liệu. Dùng `n_jobs=1` cho RF khi so chi phí tuần tự.
- [ ] Giữ nguyên hai cấu hình đã chốt. Có thể dựng lại DT qua [selected_tree và selected_settings](src/dt_final.py).
- [ ] Đo riêng fit và predict, tính cả thời gian đếm phiếu của RF. Không tính thời gian đọc CSV, vẽ hình hay tính điểm.
- [ ] Chạy khởi động một lượt rồi đo 6 lượt, luân phiên mô hình chạy trước. Báo cáo trung vị và tỷ số thời gian RF chia cho DT.
- [ ] Lưu bảng đo riêng, không sửa thời gian gốc trong `dt_metrics.csv`.

### 11.5. Đối chiếu từng mẫu

**Có 181 mã dòng test xuất hiện ở cả hai bộ.** Ghép bằng mỗi `row_id` sẽ trộn email với hạt đậu. Mình đã viết [hàm ghép theo cả hai khóa](src/predictions.py) để đối chiếu với tập test và phát hiện thiếu dòng, trùng dòng, lệch nhãn hoặc tên lớp chưa được ánh xạ.

```python
import pandas as pd
from src.config import TABLES_DIR
from src.predictions import align_test_predictions

rf_predictions = pd.read_csv(TABLES_DIR / "rf_test_predictions.csv")
paired = align_test_predictions(rf_predictions)
dt_ok = paired["DT"].eq(paired["actual"])
rf_ok = paired["RF"].eq(paired["actual"])
comparison = pd.DataFrame({
    "both_correct": dt_ok & rf_ok,
    "both_wrong": ~dt_ok & ~rf_ok,
    "fixed_by_rf": ~dt_ok & rf_ok,
    "new_rf_errors": dt_ok & ~rf_ok,
}).groupby(paired["dataset"]).sum()
print(comparison)
```

- [ ] Đếm số mẫu cả hai cùng đúng, cả hai cùng sai, DT sai nhưng RF đúng, DT đúng nhưng RF sai.
- [ ] Kiểm tra tổng 4 nhóm bằng số mẫu test và số lỗi giảm bằng `fixed_by_rf - new_rf_errors`.
- [ ] Trên Spambase, xem RF sửa được bao nhiêu trong 59 email spam DT bỏ sót và 22 email thường bị DT đánh dấu nhầm.
- [ ] Trên Dry Bean, đối chiếu 65 hạt SIRA bị DT xếp thành DERMASON và 44 hạt DERMASON bị xếp thành SIRA. Kiểm tra cả các lỗi mới xuất hiện.

**Đầu ra đề xuất**

```text
src/model_comparison.py
outputs/tables/model_comparison.csv
outputs/tables/model_timing_comparison.csv
outputs/tables/model_error_comparison.csv
outputs/tables/model_complexity_comparison.csv
outputs/figures/model_accuracy_comparison.png
outputs/figures/model_overfitting_comparison.png
outputs/figures/model_timing_comparison.png
outputs/figures/model_error_comparison.png
```

**Xong khi** có bảng 4 dòng, đủ bốn khía cạnh đề yêu cầu và có số liệu cụ thể cho từng nhận xét trên từng bộ.

## Bước 12 - Hoàn thiện notebook, báo cáo và kiểm tra cuối

### 12.1. Notebook Random Forest

Tạo `notebooks/03_random_forest.ipynb`. Trình bày xen kẽ giải thích, code, bảng và hình như [notebook Decision Tree](notebooks/02_decision_tree.ipynb).

- [ ] Nêu mục đích, đọc dữ liệu, kiểm tra split.
- [ ] Trình bày bootstrap, cách chọn đặc trưng, huấn luyện 100 cây và majority voting.
- [ ] Giải thích CV, lựa chọn tham số và phân tích overfitting.
- [ ] Đưa kết quả test, ma trận nhầm lẫn, feature importance và ví dụ dự đoán sai.

### 12.2. Notebook so sánh

Tạo `notebooks/04_model_comparison.ipynb`.

- [ ] Đọc kết quả DT và RF, kiểm tra cùng mẫu test, tạo bảng tổng hợp.
- [ ] So sánh hiệu quả phân loại, overfitting, khả năng giải thích và chi phí tính toán.
- [ ] Phân tích các mẫu hai mô hình dự đoán khác nhau. Kết luận riêng cho Spambase và Dry Bean.

### 12.3. Nội dung báo cáo chung

| Phần | Nội dung Hoàng Anh phụ trách |
| --- | --- |
| Materials and Methods | Random Forest, bootstrap, lựa chọn đặc trưng, bỏ phiếu và cấu hình thực nghiệm |
| Results | Kết quả RF, phân tích lỗi và bảng so sánh hai mô hình |
| Discussion | Hiệu quả phân loại, overfitting, khả năng giải thích và chi phí tính toán |
| Conclusion | Cùng Minh chốt nhận xét chính dựa trên kết quả cả hai bộ |

- [ ] Viết bằng tiếng Anh, dùng chung template của nhóm. Giữ thống nhất tên biến, tên mô hình và cách làm tròn.
- [ ] Lấy số liệu từ CSV. Gọi tên và giải thích từng bảng, hình trong mạch văn.
- [ ] Viết đầy đủ các thuật ngữ trước khi dùng từ viết tắt, đặt trích dẫn ở đúng phần kiến thức hoặc phương pháp sử dụng.
- [ ] Giải thích lý do chọn cấu hình, nêu mức thay đổi và phân tích các trường hợp cụ thể. Chỉ kết luận RF tốt hơn ở chỉ số mà kết quả thực tế ủng hộ.
- [ ] Khi ghép báo cáo, cùng Minh kiểm tra họ tên, mã sinh viên hai thành viên, bản PDF cuối và thống nhất một người nộp.

### 12.4. Kiểm tra trước khi bàn giao

- [ ] Khởi động kernel mới và chạy từng notebook từ đầu. Đảm bảo số liệu tái lập được, thời gian chạy có thể dao động.
- [ ] Kiểm tra CSV, nhãn hình, chú thích, tên lớp và toàn bộ đường dẫn trong README.
- [ ] Rà lại data leakage, 100 bootstrap samples, 100 cây và cách đếm phiếu.
- [ ] Kiểm tra 3.644 mẫu test, các bảng tổng hợp và dự đoán từng dòng khớp nhau.
- [ ] Chạy toàn bộ kiểm thử cũ và mới. Kiểm tra lại các file đã thay đổi trước khi commit.
- [ ] Giữ nguyên kết quả DT. Không đưa môi trường ảo, cache, dữ liệu thô hoặc thông tin cá nhân không cần thiết vào Git. Kiểm tra tác giả commit và bỏ dòng đồng tác giả tự động.

**Xong khi** cả hai notebook chạy được, phần báo cáo có thể ghép trực tiếp và mọi số liệu đều tra lại được từ bảng của nhóm.

## Nếu thời gian còn ít

| Ưu tiên | Nội dung |
| --- | --- |
| Đề yêu cầu | Cùng dữ liệu, cách chia và tiền xử lý. Mỗi bộ có 100 bootstrap samples, 100 cây, chọn tập con đặc trưng tại từng nút, majority voting, accuracy và error rate trên test, bảng so sánh cùng thảo luận đủ 4 khía cạnh. |
| Thiết yếu về phương pháp | Kiểm soát data leakage, giữ tập test riêng, kiểm tra nhãn và đúng từng dòng khi so sánh. |
| Nên làm | CV, lựa chọn tham số, kiểm soát overfitting, ma trận nhầm lẫn, Macro F1 và feature importance. |
| Bổ sung để phân tích sâu hơn | Thay đổi số cây, OOB, chênh lệch phiếu, ví dụ cây đại diện và đối chiếu lỗi từng mẫu. |

Nếu phải thu gọn thí nghiệm, mình ưu tiên giữ **Bước 5, Bước 8 và Bước 11**. Phần bỏ phiếu phải đúng đề, cấu hình cần được chốt trước khi chấm test và phần so sánh phải giải thích được kết quả trên từng bộ.
