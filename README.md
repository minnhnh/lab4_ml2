# Labwork 4 - Classification II

**Machine Learning and Data Mining II** · [Đề bài gốc](docs/TD-Classification-II.pdf) · [Yêu cầu thực nghiệm](docs/LABWORK_REQUIREMENTS.md)

Lab này nhóm mình so sánh một cây quyết định (Decision Tree) với một rừng gồm 100 cây (Random Forest). Cả hai mô hình đều chạy trên Spambase và Dry Bean. Với mỗi bộ dữ liệu, mình muốn xem khi chuyển từ một cây sang 100 cây thì số mẫu dự đoán sai thay đổi bao nhiêu và thời gian chạy tăng hay giảm thế nào.

## Hai bộ dữ liệu dùng chung

| Dữ liệu gốc từ UCI | Số mẫu | Số đặc trưng | Bài toán |
| --- | ---: | ---: | --- |
| [Spambase](https://archive.ics.uci.edu/dataset/94/spambase) | 4.601 | 57 | Phân biệt email thường và thư rác |
| [Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) | 13.611 | 16 | Phân biệt 7 giống đậu qua kích thước và hình dạng hạt |

Với Spambase, ngoài tổng số lỗi, mình sẽ xem có bao nhiêu email thường bị đánh dấu nhầm là spam. Còn với Dry Bean, nhìn vào ma trận nhầm lẫn sẽ thấy cụ thể giống đậu nào hay bị nhầm với nhau.

## Chia việc

### Nguyễn Hoàng Minh - Dữ liệu chung và Decision Tree

Mình phụ trách đọc dữ liệu, kiểm tra đặc trưng, phân bố lớp, giá trị thiếu và các mẫu trùng. Mỗi bộ mình chia train/test một lần theo tỷ lệ 80/20 rồi lưu lại chỉ số từng dòng để Hoàng Anh dùng luôn cho phần Random Forest. Mình cũng phụ trách phần tiền xử lý chung và kiểm tra data leakage.

Với Decision Tree, mình chạy trên cả hai bộ, lưu kết quả, vẽ cây và giải thích một vài nhánh tiêu biểu. Phần mô tả dữ liệu, cách chia tập và kết quả của cây đơn trong báo cáo mình viết.

### Nguyễn Hoàng Anh - Random Forest và so sánh hai mô hình

Hoàng Anh dùng lại đúng các dòng train/test và cách xử lý dữ liệu ở phần trên nhé. Mỗi bộ chạy một Random Forest gồm 100 cây, lấy mẫu có hoàn lại từ tập train và chọn ngẫu nhiên một nhóm đặc trưng ở mỗi nút chia. Phần bỏ phiếu lấy nhãn dự đoán của từng cây để đếm trực tiếp.

Hoàng Anh ghép kết quả của rừng với kết quả cây đơn vào cùng một bảng, sau đó viết phần Random Forest và phần so sánh. Khi nhận xét, nhớ đối chiếu cả số lỗi, mức độ học quá khớp, khả năng giải thích và chi phí tính toán trên từng bộ dữ liệu.

## Dùng chung kết quả

Hai phần dùng cùng quy ước trong [tài liệu thực nghiệm](docs/LABWORK_REQUIREMENTS.md#dữ-liệu-và-kết-quả-dùng-chung). Mình lưu cách chia tập ở `outputs/tables/data_split_indices.csv`. Hoàng Anh đọc lại file này để hai mô hình được chấm trên cùng từng mẫu. Khi ghép báo cáo, cả hai cùng đối chiếu số liệu với các bảng và hình đã xuất.

Để lập bảng so sánh trong báo cáo, ghép các dòng của [dt_metrics.csv](outputs/tables/dt_metrics.csv) và `rf_metrics.csv` theo chiều dọc. Bảng có 4 dòng, mỗi dòng ứng với một cặp `dataset` và `model`. Nhớ đo thời gian hai mô hình trên cùng máy, kể cả thời gian đếm phiếu của rừng.

Khi so từng dự đoán, dùng cả `dataset` và `row_id` nhé. Có 181 mã dòng xuất hiện ở cả hai tập test vì mỗi bộ bắt đầu đánh số lại từ 0. Ghép bằng mỗi `row_id` sẽ trộn email với hạt đậu.

Mình đã thêm [hàm ghép dự đoán](src/predictions.py). Truyền vào bảng `rf_predictions` của cả hai bộ với 4 cột giống [bảng của cây đơn](outputs/tables/dt_test_predictions.csv). Lấy `row_id` từ `X_test.index`, `actual` từ `y_test` và `predicted` từ kết quả đếm phiếu theo cùng thứ tự. Với Dry Bean, dùng tên giống đậu cho cả hai cột nhãn.

```python
from src.predictions import align_test_predictions

paired = align_test_predictions(rf_predictions)
errors = paired[["DT", "RF"]].ne(paired["actual"], axis="index")
print(errors.groupby(paired["dataset"]).sum())
```

Hàm đối chiếu với danh sách 3.644 mẫu test, kiểm tra các dòng thiếu, thừa, trùng và nhãn gốc không khớp trước khi trả kết quả. Nếu ghép đúng, cột DT trong bảng số lỗi có 81 email và 232 hạt đậu.

## Đọc dữ liệu

Sau khi cài thư viện, chạy `python -m src.datasets` từ thư mục gốc bằng Python trong môi trường của nhóm. Trên Windows có thể dùng trực tiếp `.\.venv\Scripts\python.exe -m src.datasets`.

Lần đầu, chương trình tải hai CSV của UCI vào `data/raw/` trên máy và xuất [bảng tổng quan](outputs/tables/dataset_overview.csv). Những lần sau, chương trình đọc lại file đã lưu và kiểm tra SHA-256 để đảm bảo cả nhóm dùng đúng bản dữ liệu, kể cả thứ tự dòng. Nếu mã kiểm tra khác, cần đối chiếu lại file với nguồn trước khi dùng các chỉ số chia tập.

```python
from src.datasets import load_dataset

X, y = load_dataset("spambase")  # hoặc "dry_bean"
```

`X` chỉ chứa đặc trưng. `y` giữ nhãn gốc từ cột `Class`. Cả hai dùng chung index `row_id` bắt đầu từ 0. Khi lọc dữ liệu, giữ lại index này để đối chiếu với file chia tập.

## Chia tập và phân tích dữ liệu

Hoàng Anh dùng hàm này để lấy đúng tập của nhóm cho phần Random Forest nhé. Đổi tên bộ dữ liệu thành `"dry_bean"` để chạy bộ còn lại.

```python
from src.splits import load_split

X_train, X_test, y_train, y_test = load_split("spambase")
```

| Bộ dữ liệu | Train | Test | Nhóm có nhãn mâu thuẫn | Nhóm xuất hiện ở cả hai tập |
| --- | ---: | ---: | ---: | ---: |
| Spambase | 3.680 | 921 | 3 | 0 |
| Dry Bean | 10.888 | 2.723 | 0 | 0 |

Mỗi nhóm gồm các dòng giống hệt nhau trên tất cả các cột đầu vào. Mình giữ nguyên nhãn và để cả nhóm ở cùng một phía khi chia tập. Hai bộ đều có đặc trưng số, đủ dữ liệu và không có giá trị vô hạn. Cả DT và RF dùng trực tiếp các đặc trưng này, giữ nguyên đơn vị và thứ tự cột.

Từ thư mục gốc, chạy `python -m src.splits` để kiểm tra hoặc tái tạo file chia tập. Chạy `python -m src.eda` để xuất bảng và hình. Phần [EDA](notebooks/01_eda.ipynb) có diễn giải chi tiết về [chất lượng dữ liệu](outputs/tables/data_quality_summary.csv), [phân bố lớp](outputs/figures/class_distribution.png) và đặc trưng trên tập train của [Spambase](outputs/figures/spambase_train_features.png) và [Dry Bean](outputs/figures/dry_bean_train_features.png).

## Dùng chung 5 fold trên tập train

Khi so sánh các cấu hình, Hoàng Anh dùng lại các fold đã lưu để các mô hình được đánh giá trên cùng từng dòng nhé.

```python
from src.validation import load_training_cv

X_train, y_train, cv = load_training_cv("spambase")
```

Có thể truyền `cv=cv` vào hàm cross-validation của scikit-learn. Nếu tự lặp qua từng cặp chỉ số trong `cv`, dùng `.iloc` trên đúng thứ tự dòng vừa nhận. File [train_cv_folds.csv](outputs/tables/train_cv_folds.csv) lưu mã dòng gốc và số fold mà dòng đó được dùng để validation.

Chạy `python -m src.validation` để kiểm tra lại cách chia. Với seed 42, nếu chỉ phân tầng theo lớp thì có 408 dòng validation của Spambase và 88 dòng của Dry Bean trùng đặc trưng với phần dùng để huấn luyện trong cùng lượt. Khi giữ nguyên nhóm, số dòng trùng về 0 ở cả 10 lượt. [Bảng đối chiếu theo fold](outputs/tables/cv_overlap.csv) chỉ dùng để kiểm tra trùng mẫu.

## Chạy notebook Decision Tree

Mở [02_decision_tree.ipynb](notebooks/02_decision_tree.ipynb) để xem từ lúc chia fold đến khi lần theo một email và một hạt đậu bị phân loại sai. Các bảng và hình đã được lưu trong notebook để đọc ngay trên GitHub.

Trong JupyterLab, chọn **Restart Kernel and Run All Cells**. Lần đầu cần tải dữ liệu UCI nếu máy chưa có hai file CSV gốc. Có hai cách chạy tùy giá trị ở ô mã đầu tiên.

- `REBUILD_CV = True` chạy lại 78 cấu hình trên mỗi bộ, đối chiếu 780 lượt validation và kiểm tra hai cấu hình đã chọn.
- `REBUILD_CV = False` đọc kết quả CV đã lưu rồi áp dụng lại quy tắc chọn cây, tiện khi chỉ cần xem phần phân tích.

Cả hai cách đều huấn luyện lại hai cây cuối trên tập train, đối chiếu từng dự đoán test và giữ nguyên các file trong `outputs/`. Hình và số đo thời gian lấy từ lần chạy đã lưu. Phần [phân tích dữ liệu](notebooks/01_eda.ipynb) giải thích chi tiết cách xử lý các mẫu trùng.

## Decision Tree ban đầu

Chạy `python -m src.dt_baseline` từ thư mục gốc. Cây dùng Gini, không giới hạn độ sâu, tối thiểu 2 mẫu để tách nút và 1 mẫu ở mỗi lá. Seed của cây là 42.

| Bộ dữ liệu | Accuracy trên train | Số lỗi validation | Accuracy qua 5 fold | Macro F1 qua 5 fold | Độ sâu | Số lá |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spambase | 99,95% | 372/3.680 | 89,89% | 0,8942 | 32 | 231 |
| Dry Bean | 100,00% | 1.168/10.888 | 89,27% | 0,9076 | 25 | 711 |

Mỗi dòng train nhận một dự đoán từ cây học trên bốn fold còn lại. Accuracy và macro F1 qua 5 fold được tính trên toàn bộ các dự đoán đó. Các số đo trên train, độ sâu, số lá và thời gian fit lấy từ cây học trên toàn bộ tập train. Kết quả chưa bao gồm tập test.

Trên Spambase, cả hai lỗi của cây khi học trên toàn bộ tập train đều thuộc hai cặp có cùng đầu vào nhưng khác nhãn. Với Dry Bean, cây dự đoán đúng toàn bộ tập train nhưng sai hơn 10% khi kiểm định. Trong các lượt validation, BOMBAY có ít mẫu nhất nhưng cây nhận đúng 417/418 mẫu. SIRA có recall thấp nhất, đạt 81,31%.

[Kết quả tổng hợp](outputs/tables/dt_baseline.csv) · [Từng fold](outputs/tables/dt_baseline_folds.csv) · [Từng lớp](outputs/tables/dt_baseline_classes.csv)

## Độ sâu của Decision Tree

Chạy `python -m src.dt_depth` để so sánh 9 mức `max_depth` trên cùng 5 fold đã lưu. Mình giữ nguyên Gini, seed 42 và các tham số khác của cây ban đầu. Đường xanh đậm nét đứt là accuracy của cây học trên toàn bộ tập train. Đường xanh lá gộp các dự đoán validation của 5 fold. Các vạch đứng thể hiện khoảng từ accuracy thấp nhất đến cao nhất giữa các fold.

![Accuracy theo giới hạn độ sâu của cây](outputs/figures/dt_depth.png)

| Bộ dữ liệu | Giới hạn độ sâu | Số lá | Accuracy train | Accuracy validation | Số lỗi validation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spambase | 7 | 48 | 94,27% | 90,73% | 341 |
| Spambase | 10 | 96 | 96,71% | 91,11% | 327 |
| Spambase | Không giới hạn | 231 | 99,95% | 89,89% | 372 |
| Dry Bean | 7 | 97 | 92,43% | 90,33% | 1.053 |
| Dry Bean | 10 | 304 | 96,22% | 90,36% | 1.050 |
| Dry Bean | Không giới hạn | 711 | 100,00% | 89,27% | 1.168 |

Ở độ sâu 2, cây chỉ có 4 lá nên không thể dự đoán đủ 7 giống đậu. Accuracy trên train và validation đều dưới 66%. Tăng giới hạn lên 7 giúp accuracy validation của Dry Bean vượt 90%. Từ 7 lên 10, cây thêm 207 lá nhưng chỉ giảm 3 lỗi trong 10.888 dự đoán. Cây sâu 7 còn có ít lỗi hơn ở 3 trong 5 fold.

Với Spambase, giới hạn 10 giảm 45 lỗi so với cây không giới hạn. Mức cải thiện khác nhau giữa các fold. Ở fold đầu, cây sâu 10 sai thêm 3 email, còn ở fold 3 và 4, mỗi fold giảm 18 lỗi.

Ở cả hai bộ, từ 10 lên 15, accuracy train tăng trong khi số lỗi validation tăng. Dấu hiệu học quá khớp này là lý do để giữ cả mức 7 và 10 khi so sánh các cách giới hạn cây. Tập test vẫn dành cho lần đánh giá cuối.

[Toàn bộ 9 mức độ sâu](outputs/tables/dt_depth.csv) · [Kết quả từng fold](outputs/tables/dt_depth_folds.csv)

## So sánh Gini và Entropy

Chạy `python -m src.dt_criterion` để thử cả hai tiêu chí chia nút ở từng mức `max_depth` trên cùng 5 fold của tập train. Trong hình, mỗi thanh biểu diễn accuracy validation của Entropy trừ đi accuracy của Gini, tính theo điểm phần trăm. Thanh bên phải mốc 0 nghiêng về Entropy, bên trái nghiêng về Gini.

![Chênh lệch accuracy giữa Entropy và Gini theo độ sâu](outputs/figures/dt_criterion.png)

Khi cùng giới hạn độ sâu ở 10, đổi từ Gini sang Entropy giúp giảm 35 lỗi trên Spambase nhưng lại tăng 20 lỗi trên Dry Bean. Nếu cho phép mỗi tiêu chí dùng mức độ sâu có ít lỗi validation nhất trong 9 mức đã thử, kết quả như sau.

| Bộ dữ liệu | Tiêu chí | Độ sâu tối đa | Số lỗi validation | Accuracy validation | Macro F1 | Số lá | Thời gian fit trung vị |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spambase | Gini | 10 | 327 | 91,11% | 0,9060 | 96 | 99 ms |
| Spambase | Entropy | 20 | 280 | 92,39% | 0,9203 | 200 | 118 ms |
| Dry Bean | Gini | 10 | 1.050 | 90,36% | 0,9168 | 304 | 443 ms |
| Dry Bean | Entropy | 7 | 1.031 | 90,53% | 0,9162 | 97 | 650 ms |

Trên Spambase, trong số 47 lỗi giảm được, 35 lỗi đã giảm ngay khi đổi tiêu chí ở độ sâu 10. Tăng giới hạn của cây Entropy từ 10 lên 20 chỉ giảm thêm 12 lỗi, trong khi số lá tăng từ 116 lên 200.

Với Dry Bean, cây Entropy sâu 7 ít hơn 19 lỗi và có chưa đến một phần ba số lá của cây Gini sâu 10. Tuy vậy, nếu tính F1 cho từng giống đậu rồi lấy trung bình, Gini nhỉnh hơn 0,0006. Hai cách đánh giá cho thứ tự khác nhau vì mỗi giống đậu có trọng số bằng nhau trong Macro F1, còn accuracy tính theo từng hạt.

Số lá và thời gian fit lấy từ cây học trên toàn bộ tập train. Mình đo riêng 6 lần fit cho mỗi cấu hình, luân phiên tiêu chí chạy trước. Thời gian trong bảng chỉ phản ánh các lần đo trên máy chạy thí nghiệm.

[Kết quả 36 cấu hình](outputs/tables/dt_criterion.csv) · [Kết quả từng fold](outputs/tables/dt_criterion_folds.csv) · [Thời gian từng lần fit](outputs/tables/dt_criterion_timings.csv)

## Cắt tỉa và chọn cây

Chạy `python -m src.dt_pruning` để so sánh 78 cấu hình trên mỗi bộ dữ liệu. Với cả Gini và Entropy, mình giữ một cây không giới hạn làm mốc. Có hai cách giảm số nhánh.

- Giới hạn cây ngay khi học bằng độ sâu tối đa, số mẫu tối thiểu để chia một nút hoặc số mẫu tối thiểu ở mỗi lá.
- Cho cây phát triển rồi cắt các nhánh có mức giảm độ hỗn tạp nhỏ so với số lá phát sinh. Mình dùng 10 mức `ccp_alpha` cố định trước khi chạy 5 fold. Giá trị càng lớn thì mức phạt cho mỗi lá càng cao.

Mình chọn cây theo quy tắc một sai số chuẩn. Trước hết, lấy accuracy trung bình cao nhất qua 5 fold trừ đi sai số chuẩn của chính cấu hình đó. Sai số chuẩn được ước tính bằng độ lệch chuẩn mẫu của 5 giá trị accuracy chia cho căn bậc hai của 5. Trong các cấu hình đạt ngưỡng, ưu tiên cây có ít lá nhất tính trung bình qua các fold. Nếu bằng nhau, xét tiếp accuracy trung bình rồi đến Macro F1 gộp.

Bảng dưới so sánh ở cùng tiêu chí chia nút để thấy riêng ảnh hưởng của việc cắt tỉa. Số lá, độ sâu và accuracy train lấy từ cây học trên toàn bộ tập train. Accuracy validation và Macro F1 gộp các dự đoán ngoài fold của từng mẫu. Chênh lệch là accuracy train trừ accuracy validation, tính theo điểm phần trăm.

| Dữ liệu và tiêu chí | ccp_alpha | Độ sâu | Số lá | Accuracy train | Accuracy validation | Chênh lệch | Macro F1 | Lỗi validation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spambase, Entropy | 0 | 21 | 200 | 99,95% | 91,90% | 8,04 | 0,9154 | 298 |
| Spambase, Entropy | 0,0024 | 13 | 49 | 94,73% | 92,42% | 2,31 | 0,9201 | 279 |
| Dry Bean, Gini | 0 | 25 | 711 | 100,00% | 89,27% | 10,73 | 0,9076 | 1.168 |
| Dry Bean, Gini | 0,0008 | 10 | 40 | 92,36% | 90,91% | 1,45 | 0,9198 | 990 |

![Accuracy trên train và validation ở các mức cắt tỉa đã thử](outputs/figures/dt_pruning.png)

Trên Spambase, cây Entropy còn 49 lá và sai ít hơn 19 email so với cây chưa cắt. Nếu cắt tiếp đến khi chỉ còn 16 lá, chênh lệch giữa train và validation nhỏ hơn nữa nhưng accuracy validation giảm từ 92,42% xuống 90,00%.

Với Dry Bean, cây Gini 48 lá ở `ccp_alpha = 0.0006` có ít lỗi nhất, 958 lỗi và accuracy validation 91,20%. Mức tối thiểu theo quy tắc trên là 90,89%. Cây 40 lá đạt 90,91% nên vẫn được chọn dù sai thêm 32 hạt. Cả hai cấu hình đã chọn đều dùng `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1` và seed 42. Tập test chưa tham gia lựa chọn.

[Hai cấu hình đã chọn](outputs/tables/dt_selected.csv) · [Toàn bộ kết quả](outputs/tables/dt_pruning.csv) · [Chi tiết từng fold](outputs/tables/dt_pruning_folds.csv)

## Kết quả Decision Tree trên tập test

Chạy `python -m src.dt_final` để đọc lại hai cấu hình đã chốt, huấn luyện từng cây trên toàn bộ tập train và dự đoán trên tập test tương ứng. Trước khi dự đoán, chương trình đối chiếu mã dòng train với 5 fold đã lưu, sau đó kiểm tra số lỗi train, độ sâu, số nút và số lá của cây vừa huấn luyện. Mình giữ nguyên các tham số đã chọn qua validation.

| Bộ dữ liệu | Đúng / tổng | Số lỗi | Accuracy train | Accuracy test | Error rate test | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spambase | 840 / 921 | 81 | 94,73% | 91,21% | 8,79% | 0,9061 |
| Dry Bean | 2.491 / 2.723 | 232 | 92,36% | 91,48% | 8,52% | 0,9279 |

Trên Spambase, 22 trong 558 email thường bị đánh dấu là spam. Ở chiều ngược lại, cây bỏ sót 59 trong 363 email spam. Như vậy, dù accuracy vượt 91%, cây chỉ phát hiện được 83,75% số email spam. Chênh lệch giữa accuracy train và test là 3,52 điểm phần trăm, lớn hơn mức 2,31 điểm khi đối chiếu với validation.

Dry Bean có chênh lệch train và test nhỏ hơn, ở mức 0,88 điểm phần trăm. Riêng hai giống SIRA và DERMASON đã chiếm 109 trong 232 lỗi. Cây nhầm 65 hạt SIRA thành DERMASON và 44 hạt theo chiều ngược lại.

Hoàng Anh dùng [dt_metrics.csv](outputs/tables/dt_metrics.csv) để ghép với kết quả Random Forest nhé. Hai cột thời gian tính bằng giây, đo riêng một lần huấn luyện và một lần dự đoán toàn bộ tập test, không tính thời gian đọc file hay chấm điểm. Để so thời gian, chạy cả hai mô hình trên cùng máy và tính cả bước bỏ phiếu của rừng.

[Precision, recall và F1 theo lớp](outputs/tables/dt_test_classes.csv) · [Trung bình macro và chênh lệch train với test](outputs/tables/dt_test_macro.csv) · [Nhãn gốc và dự đoán theo mã dòng](outputs/tables/dt_test_predictions.csv)

## Random Forest và so sánh hai mô hình

Từ thư mục gốc, dùng lại dữ liệu, các fold và kết quả Decision Tree ở trên. Nếu đã có các bảng DT trong repository thì không cần chạy lại phần DT để đo thời gian. Chạy lần lượt 6 lệnh dưới đây. Lệnh đầu chọn cấu hình trên 5 fold của tập train. Các bước còn lại sẽ dừng nếu thiếu `rf_selected.csv` hoặc nếu cấu hình khác với kết quả trong `rf_tuning.csv`.

```bash
python -m src.rf_experiments
python -m src.rf_bootstrap
python -m src.rf_final
python -m src.rf_analysis
python -m src.rf_timing
python -m src.model_comparison
```

Mở [notebook Random Forest](notebooks/03_random_forest.ipynb) và [notebook so sánh](notebooks/04_model_comparison.ipynb) từ thư mục gốc hoặc `notebooks/`. Hai notebook đọc bảng và hình đã lưu, không tự huấn luyện lại. Phần [báo cáo của Nguyễn Hoàng Anh](report/rf_and_comparison.md) giải thích thêm từng thí nghiệm.

Ở Spambase, RF bỏ sót 27 email spam, trong khi DT bỏ sót 59. Tổng số lỗi giảm từ 81 xuống 42 và accuracy của RF đạt 95,44%. Với Dry Bean, số lỗi giảm từ 232 xuống 203, tương ứng accuracy 92,54% và error rate 7,46% cho RF. Riêng chiều nhầm SIRA thành DERMASON vẫn có 65 hạt ở cả hai mô hình.

Bản Gini ban đầu đã được chấm trên cùng tập test. Phần chọn cấu hình cuối dùng điểm validation trong tập train. Khi đọc [bảng so sánh](outputs/tables/model_comparison.csv), hai cột CV là trung bình của 5 fold cho cả DT và RF. Độ sâu và số lá lấy từ các cây học trên toàn bộ train. Cột `max_depth` ghi giới hạn đã đặt, còn `mean_tree_depth` là độ sâu thực tế trung bình.

Trong [thí nghiệm thay đổi số cây](outputs/tables/rf_n_estimators.csv), thời gian dự đoán là trung bình trên 5 fold. Để [so tốc độ DT với RF](outputs/tables/model_timing_summary.csv), mình dùng trung vị của 6 lượt đo trên cùng máy sau một lượt chạy thử. Bảng đo riêng này không ghi đè thời gian gốc trong `dt_metrics.csv`.

[Đối chiếu từng mẫu](outputs/tables/dt_rf_paired_predictions.csv) · [Tổng hợp lỗi](outputs/tables/model_error_comparison.csv) · [Ma trận nhầm lẫn](outputs/tables/rf_confusion.csv) · [Chênh lệch phiếu](outputs/tables/rf_vote_margin_summary.csv) · [Mức độ quan trọng của đặc trưng](outputs/tables/rf_importance.csv)

## Đọc cây và phân tích lỗi trên tập test

Chạy `python -m src.dt_analysis` sau khi có bảng dự đoán. Chương trình dựng lại hai cây từ tập train và kiểm tra nhãn ở lá của từng dòng test với dự đoán đã lưu. Trong ma trận nhầm lẫn, đọc theo hàng để biết các mẫu thuộc cùng một lớp thực tế được dự đoán thành những lớp nào.

| Bộ dữ liệu | Ma trận nhầm lẫn | Ba tầng đầu của cây |
| --- | --- | --- |
| Spambase | [921 email](outputs/figures/dt_spambase_confusion.png) | [Độ sâu 0 đến 2](outputs/figures/dt_spambase_tree.png) |
| Dry Bean | [2.723 hạt đậu](outputs/figures/dt_dry_bean_confusion.png) | [Độ sâu 0 đến 2](outputs/figures/dt_dry_bean_tree.png) |

### Spambase

Email có `row_id = 14` là spam nhưng cây xếp vào nhóm thư thường. Hai đặc trưng `char_freq_$` và `word_freq_remove` đều bằng 0 nên mẫu đi qua hai nhánh trái đầu tiên. Đến nút 2, tần suất dấu chấm than là 0,357, vượt ngưỡng 0,191. Cây tiếp tục xét độ dài trung bình của chuỗi chữ in hoa, tần suất từ “free” rồi lại xét dấu chấm than với ngưỡng cao hơn là 0,5325.

Đường đi kết thúc ở lá 52. Trong 23 email train ở lá này có 14 thư thường và 9 spam nên cây gán nhãn thư thường cho mọi email tới đây. Trên tập test, tỷ lệ lại đảo chiều với 9 spam trong 13 email. Riêng lá này đã bỏ sót 9 trong tổng số 59 thư rác bị phân loại sai. Số mẫu ở lá còn ít nên khó suy rộng tỷ lệ đó cho các email khác.

### Dry Bean

Hạt SIRA có `row_id = 7467` đi qua nút 0 và nút 1 vì độ dài trục lớn là 265,19 và `ShapeFactor1` bằng 0,007544. Đến nút 11, chu vi 711,89 vượt ngưỡng 704,897. Ở nút 19, cây lại dùng chu vi để chia hai nhóm.

| Điều kiện tại nút 19 | Lá | Lớp đông nhất trên train | Lỗi giữa SIRA và DERMASON trên test |
| --- | ---: | --- | --- |
| Chu vi tối đa 739,548 | 20 | DERMASON, 410/570 | 36 hạt SIRA bị xếp vào DERMASON |
| Chu vi trên 739,548 | 21 | SIRA, 89/150 | 16 hạt DERMASON bị xếp vào SIRA |

Hạt 7467 rơi vào lá 20. Cả hai lá đều chứa hạt của hai giống ngay từ lúc học, nên ngưỡng chu vi này vẫn để lại khá nhiều mẫu lẫn nhau. Riêng hai lá đã chiếm 52/109 lỗi giữa hai giống. Lá 20 còn nhận nhầm 2 hạt HOROZ và 1 hạt SEKER, nâng tổng số lỗi tại lá đó lên 39.

### Đặc trưng được cây sử dụng

![Tám đặc trưng đóng góp nhiều nhất vào mức giảm độ hỗn tạp của mỗi cây](outputs/figures/dt_importance.png)

Trên Spambase, tần suất ký tự `$`, từ “remove” và ký tự `!` đóng góp 60,94% tổng mức giảm entropy có trọng số. Với Dry Bean, cây chia lần đầu theo độ dài trục lớn nhưng `ShapeFactor1` đứng đầu khi cộng mức giảm Gini trên toàn cây. Các tỷ lệ này mô tả cách cây chia tập train. Muốn biết cây sai ở đâu trên tập test thì cần đối chiếu với các mẫu ở từng lá.

Để lần lại một lỗi, tìm `dataset` và `row_id` trong [danh sách dự đoán sai](outputs/tables/dt_errors.csv), rồi tra số `leaf` ở cột `node` của [bảng đầy đủ 176 nút](outputs/tables/dt_nodes.csv) trên cùng bộ dữ liệu. Các ngưỡng trong hình và cột `path` được làm tròn. Cột `threshold` lưu ngưỡng gốc.

[Số lượng và tỷ lệ theo hàng](outputs/tables/dt_confusion.csv) · [Mức đóng góp của toàn bộ đặc trưng](outputs/tables/dt_importance.csv)

## Cài đặt và cấu trúc thư mục

Nhóm dùng Python 3.13.7. Trên Windows, mở PowerShell ở thư mục gốc của repo và chạy các lệnh sau để tạo môi trường riêng cho Lab 4.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m jupyterlab
```

Trên macOS hoặc Linux, tạo môi trường bằng `python3.13 -m venv .venv` và thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python` trong các lệnh còn lại.

Lệnh kiểm tra tự chạy [notebook môi trường](notebooks/00_environment.ipynb) trong một kernel mới. Có thể mở lại notebook trong JupyterLab để xem phiên bản thư viện và thông số thí nghiệm. Cả hai phần lấy seed, tỷ lệ chia tập, mã UCI và quy ước xuất CSV từ [src/config.py](src/config.py).

| Thư mục | Nội dung |
| --- | --- |
| `docs/` | Đề PDF và yêu cầu của bài |
| `src/` | Mã xử lý dữ liệu, huấn luyện và đánh giá |
| `notebooks/` | Notebook phân tích và trình bày kết quả |
| `tests/` | Kiểm tra tự động |
| `outputs/tables/` | Chỉ số chia tập và các bảng CSV |
| `outputs/figures/` | Hình cây và biểu đồ cho báo cáo |
| `report/` | Báo cáo chung của nhóm |
