# Classification II - Yêu cầu thực nghiệm

[Đề gốc, trang 1-2](TD-Classification-II.pdf) áp dụng cho từng bộ dữ liệu. Mỗi bộ cho hai kết quả chính, một của Decision Tree (DT) và một của Random Forest (RF).

## Decision Tree

Mô tả số mẫu, đặc điểm các biến, phân bố lớp và giá trị thiếu. Tiền xử lý nếu cần. Chia dữ liệu thành hai tập rời nhau, 80% để huấn luyện và 20% để kiểm tra, giữ tỷ lệ lớp khi phù hợp.

Huấn luyện cây trên tập train, dự đoán trên tập test và báo cáo cả accuracy lẫn error rate. Vẽ cây nếu khả thi và thảo luận kết quả. Nếu chỉ hiển thị vài tầng đầu của một cây lớn, ghi rõ giới hạn hiển thị trong chú thích hình.

## Random Forest

Giữ nguyên hai bộ dữ liệu, các dòng train/test và quy trình tiền xử lý của DT. Với mỗi bộ, tạo 100 mẫu bootstrap bằng cách lấy mẫu có hoàn lại từ tập train. Mỗi cây học từ một mẫu bootstrap. Tại mỗi nút chia, cây xét một tập con đặc trưng được chọn ngẫu nhiên.

Đề yêu cầu majority voting trên tập test. Mỗi cây bỏ một phiếu cho một nhãn. Nhãn nhận nhiều phiếu nhất là dự đoán của rừng. Nhóm thống nhất khi hòa phiếu sẽ chọn nhãn đứng trước trong thứ tự lớp cố định của mô hình và ghi nhận số lần hòa. Với Dry Bean, cần ánh xạ chỉ số lớp về đúng tên giống đậu.

Đề cho phép dùng `RandomForestClassifier`. Hàm [predict của scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html#sklearn.ensemble.RandomForestClassifier.predict) chọn lớp có xác suất trung bình cao nhất. Vì vậy, kết quả RF chính trong bảng so sánh dùng số phiếu đếm từ dự đoán của từng cây.

## Bảng kết quả và thảo luận

Trên cùng tập test, accuracy bằng số dự đoán đúng chia cho tổng số mẫu. Error rate bằng số dự đoán sai chia cho tổng số mẫu. Báo cáo cả hai dưới dạng phần trăm trong một bảng có bốn dòng, tương ứng với DT và RF trên mỗi bộ dữ liệu.

Phần thảo luận cần giải thích ưu điểm và hạn chế của RF so với DT trên cả hai bộ. Nhóm dùng thêm các phép đo dưới đây để có căn cứ cho từng nhận xét.

| Khía cạnh đề yêu cầu | Căn cứ để nhận xét |
| --- | --- |
| Hiệu quả phân loại | Accuracy, error rate, số lỗi và các lớp dễ nhầm trên test |
| Học quá khớp | Chênh lệch accuracy giữa train và test của từng mô hình |
| Khả năng giải thích | Một đường đi từ gốc đến lá của DT và cách 100 cây cùng quyết định một nhãn |
| Chi phí tính toán | Thời gian huấn luyện và dự đoán đo riêng trên cùng máy, tính cả bước bỏ phiếu của RF |

## Dữ liệu và kết quả dùng chung

Nhóm dùng hai file CSV do UCI cung cấp cho [Spambase, ID 94](https://doi.org/10.24432/C53G6X) và [Dry Bean, ID 602](https://doi.org/10.24432/C50S4B). Các cột, kiểu dữ liệu, thứ tự dòng và nhãn đã được đối chiếu với `ucimlrepo`. Trong cả hai CSV, cột `Class` là nhãn. Với Spambase, 1 là spam và 0 là email thường. Với Dry Bean, nhãn là tên giống đậu. Chỉ dùng các cột đặc trưng làm đầu vào.

Giữ mã dòng gốc trước khi xử lý. Kiểm tra các dòng trùng đặc trưng, kể cả khi khác nhãn, để tránh đưa cùng một mẫu vào cả train và test. Dùng seed 42 khi chia tập và lưu kết quả vào `outputs/tables/data_split_indices.csv` với các cột `dataset`, `row_id`, `split`. Mã dòng bắt đầu từ 0 trong từng bộ dữ liệu. Cột `split` nhận giá trị `train` hoặc `test`.

Nhóm chia theo các tổ hợp đặc trưng giống nhau, kể cả khi nhãn khác nhau. Với mỗi bộ dữ liệu, `StratifiedGroupKFold` tạo 5 phần với `shuffle=True` và seed 42. Phần đầu tiên có số dòng bằng 20% tổng số mẫu làm tròn lên được giữ làm test. Bốn phần còn lại hợp thành train. Tiêu chí chọn phần test chỉ dựa trên số dòng. Các bản ghi lặp vẫn đóng góp theo số lần xuất hiện trong dữ liệu gốc.

Mọi bước tiền xử lý cần học tham số chỉ được fit trên train. Nếu thử nhiều cấu hình, tạo lại các fold bên trong tập train, giữ trọn từng nhóm ở mỗi lần chia. Mã dòng, mã nhóm, nhãn và cột chỉ định tập đều nằm ngoài ma trận đặc trưng.

Hai phần lưu kết quả ở `outputs/tables/dt_metrics.csv` và `outputs/tables/rf_metrics.csv`. Dùng tên bộ dữ liệu `spambase` và `dry_bean`, tên mô hình `DT` và `RF`. Mỗi file có hai dòng dữ liệu theo cùng thứ tự cột.

```csv
dataset,model,n_train,n_test,n_correct,n_errors,train_accuracy,test_accuracy,test_error_rate,fit_seconds,predict_seconds
```

Trong CSV, các tỷ lệ nằm trong khoảng từ 0 đến 1. Chỉ đổi sang phần trăm khi trình bày. Với mỗi dòng, tổng số dự đoán đúng và sai phải bằng `n_test`.
