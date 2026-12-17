# Random Forest và so sánh với Decision Tree

**Phần thực hiện: Nguyễn Hoàng Anh — 2410064**

## Phương pháp

Thí nghiệm dùng hai bộ dữ liệu [Spambase của UCI](https://doi.org/10.24432/C53G6X) (4.601 dòng, 57 đặc trưng) và [Dry Bean của UCI](https://doi.org/10.24432/C50S4B) (13.611 dòng, 16 đặc trưng). Hai mô hình dùng cùng các đặc trưng số, cùng tiền xử lý và cùng các dòng train/test đã lưu. Tập train/test lần lượt có 3.680/921 dòng với Spambase và 10.888/2.723 dòng với Dry Bean. Các dòng có cùng vector đặc trưng được giữ cùng một phía khi chia tập.

Mỗi Random Forest có 100 cây. Mỗi cây được học trên mẫu bootstrap gồm số lượt lấy mẫu bằng kích thước tập train, lấy có hoàn lại. Ở mỗi nút, cây xét ngẫu nhiên số đặc trưng bằng căn bậc hai số đặc trưng đầu vào, làm tròn xuống (7 đặc trưng với Spambase, 4 với Dry Bean). Cây dùng Gini và không giới hạn độ sâu. Thí nghiệm dùng seed 42. Dự đoán của rừng được tính bằng cách lấy dự đoán của từng cây và đếm phiếu trực tiếp. Khi hòa phiếu, chọn lớp đứng trước theo `classes_` của mô hình; số mẫu hòa được ghi lại.

Accuracy train cũng được tính bằng cách bỏ phiếu của cả rừng trên tập train. Tập test có 2 trường hợp hòa phiếu trên Spambase và 6 trên Dry Bean. Thời gian huấn luyện được đo riêng với thời gian dự đoán. Thời gian dự đoán RF bao gồm dự đoán của 100 cây và bước đếm phiếu. DT được chạy lại trong cùng môi trường để đối chiếu thời gian. Mỗi cấu hình được đo một lần trên Python 3.14.10 và scikit-learn 1.10.0, nên thời gian phản ánh lần chạy này, không phải mức đảm bảo cho mọi máy.

## Kết quả

| Dữ liệu | Mô hình | Accuracy test | Error rate | Số lỗi | Accuracy train | Fit (ms) | Dự đoán (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spambase | DT | 91,21% | 8,79% | 81/921 | 94,73% | 79,08 | 1,38 |
| Spambase | RF | **95,44%** | **4,56%** | **42/921** | 99,95% | 678,01 | 36,03 |
| Dry Bean | DT | 91,48% | 8,52% | 232/2.723 | 92,36% | 249,73 | 1,29 |
| Dry Bean | RF | **92,62%** | **7,38%** | **201/2.723** | 100,00% | 3.831,43 | 58,98 |

RF tăng accuracy test 4,23 điểm phần trăm trên Spambase và 1,14 điểm trên Dry Bean. Số lỗi giảm tương ứng 39 email và 31 hạt đậu. Khi so từng dòng test, RF sửa được 46 lỗi của DT và tạo thêm 7 lỗi trên Spambase; trên Dry Bean, RF sửa được 73 lỗi và tạo thêm 42 lỗi. Hai mô hình cùng sai 35 email và 159 hạt đậu.

Với Spambase (`Class 0` là email thường, `Class 1` là spam), RF giảm số email thường bị gắn nhầm là spam từ 22 xuống 12, đồng thời giảm số email spam bị bỏ sót từ 59 xuống 30. Với Dry Bean, hai hướng nhầm phổ biến nhất vẫn là SIRA thành DERMASON (65 xuống 56) và DERMASON thành SIRA (44 xuống 42). Như vậy, RF cải thiện tổng thể nhưng chưa loại bỏ được sự nhầm lẫn giữa hai giống đậu này.

## Thảo luận

**Hiệu quả phân loại.** RF đạt accuracy và macro F1 cao hơn DT trên cả hai tập test. Macro F1 tăng từ 0,9061 lên 0,9518 với Spambase và từ 0,9279 lên 0,9386 với Dry Bean. Mức tăng lớn hơn trên Spambase; trên Dry Bean, lợi ích có nhưng nhỏ hơn. F1 tăng ở 6/7 giống đậu; riêng BOMBAY giảm nhẹ từ 1,0000 xuống 0,9952.

**Khả năng khái quát hóa.** Bootstrap và việc chọn đặc trưng ngẫu nhiên giúp các cây trong rừng khác nhau; bỏ phiếu có thể giảm phương sai so với một cây đơn. Trong kết quả này, RF gần như hoặc hoàn toàn phân loại đúng tập train, nhưng khoảng cách accuracy train–test lớn hơn DT trên cả hai bộ. Với Spambase, khoảng cách tăng từ 3,52 lên 4,51 điểm phần trăm. Với Dry Bean, khoảng cách tăng từ 0,88 lên 7,38 điểm. Đây là dấu hiệu RF khớp tập train mạnh hơn; dù vậy, accuracy test của RF vẫn cao hơn DT trong thí nghiệm này. Kết quả không cho thấy RF làm giảm khoảng cách train–test ở hai bộ dữ liệu này.

**Khả năng giải thích.** Một cây DT cho phép lần theo một đường từ nút gốc đến lá để giải thích một dự đoán. RF gộp phiếu từ 100 cây nên khó giải thích quyết định của một mẫu cụ thể hơn. Có thể xem mức quan trọng đặc trưng dựa trên mức giảm impurity trung bình của rừng để mô tả xu hướng chung, nhưng bảng đó không thay thế được lời giải thích theo từng mẫu. Năm đặc trưng có importance cao nhất là `char_freq_!`, `char_freq_$`, `word_freq_remove`, `word_freq_free`, `capital_run_length_average` trên Spambase; và `Perimeter`, `ShapeFactor3`, `Compactness`, `ShapeFactor1`, `MinorAxisLength` trên Dry Bean.

**Chi phí tính toán.** Trong lần đo này, RF mất khoảng 8,6 lần thời gian fit của DT trên Spambase và 15,3 lần trên Dry Bean. Thời gian dự đoán, gồm bước bỏ phiếu trực tiếp, cao hơn khoảng 26,2 và 45,8 lần. RF đổi thêm thời gian và độ phức tạp lấy accuracy test tốt hơn; DT nhẹ hơn và dễ trình bày từng quyết định hơn.

## Tệp kết quả và cách chạy lại

Chạy `python -m src.rf_final` từ thư mục gốc để tạo lại kết quả RF và bảng so sánh. Dữ liệu được kiểm tra bằng SHA-256 trước khi dùng.

- [Bảng 4 kết quả DT/RF](../outputs/tables/dt_rf_comparison.csv)
- [Chỉ số RF](../outputs/tables/rf_metrics.csv), [dự đoán test theo từng dòng](../outputs/tables/rf_test_predictions.csv)
- [Macro và theo lớp](../outputs/tables/rf_test_macro.csv), [rf_test_classes.csv](../outputs/tables/rf_test_classes.csv)
- [Kết quả đối chiếu lỗi theo dòng](../outputs/tables/dt_rf_error_comparison.csv), [dự đoán đã ghép](../outputs/tables/dt_rf_paired_predictions.csv)
- [Ma trận nhầm lẫn dạng dài](../outputs/tables/dt_rf_test_confusion.csv), [phiếu hòa](../outputs/tables/rf_vote_ties.csv)
- [Feature importance của RF](../outputs/tables/rf_importance.csv)
