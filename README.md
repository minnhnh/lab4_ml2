# Labwork 4 – Classification II

**Machine Learning and Data Mining II** · [Đề bài gốc](docs/TD-Classification-II.pdf) · [Yêu cầu thực nghiệm](docs/LABWORK_REQUIREMENTS.md)

Lab này nhóm mình so sánh một cây quyết định (Decision Tree) với một rừng gồm 100 cây (Random Forest). Cả hai mô hình đều chạy trên Spambase và Dry Bean. Với mỗi bộ dữ liệu, mình muốn xem khi chuyển từ một cây sang 100 cây thì số mẫu dự đoán sai thay đổi bao nhiêu và thời gian chạy tăng hay giảm thế nào.

## Hai bộ dữ liệu dùng chung

| Dữ liệu gốc từ UCI | Số mẫu | Số đặc trưng | Bài toán |
| --- | ---: | ---: | --- |
| [Spambase](https://archive.ics.uci.edu/dataset/94/spambase) | 4.601 | 57 | Phân biệt email thường và thư rác |
| [Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) | 13.611 | 16 | Phân biệt 7 giống đậu qua kích thước và hình dạng hạt |

Với Spambase, ngoài tổng số lỗi, mình sẽ xem có bao nhiêu email thường bị đánh dấu nhầm là spam. Còn với Dry Bean, nhìn vào ma trận nhầm lẫn sẽ thấy cụ thể giống đậu nào hay bị nhầm với nhau.

## Chia việc

### Nguyễn Hoàng Minh — Dữ liệu chung và Decision Tree

Mình phụ trách đọc dữ liệu, kiểm tra đặc trưng, phân bố lớp, giá trị thiếu và các mẫu trùng. Mỗi bộ mình chia train/test một lần theo tỷ lệ 80/20 rồi lưu lại chỉ số từng dòng để Hoàng Anh dùng luôn cho phần Random Forest. Mình cũng phụ trách phần tiền xử lý chung và kiểm tra data leakage.

Với Decision Tree, mình chạy trên cả hai bộ, lưu kết quả, vẽ cây và giải thích một vài nhánh tiêu biểu. Phần mô tả dữ liệu, cách chia tập và kết quả của cây đơn trong báo cáo mình viết.

### Nguyễn Hoàng Anh — Random Forest và so sánh hai mô hình

Hoàng Anh dùng lại đúng các dòng train/test và cách xử lý dữ liệu ở phần trên nhé. Mỗi bộ chạy một Random Forest gồm 100 cây, lấy mẫu có hoàn lại từ tập train và chọn ngẫu nhiên một nhóm đặc trưng ở mỗi nút chia. Phần bỏ phiếu lấy nhãn dự đoán của từng cây để đếm trực tiếp.

Hoàng Anh ghép kết quả của rừng với kết quả cây đơn vào cùng một bảng, sau đó viết phần Random Forest và phần so sánh. Khi nhận xét, nhớ đối chiếu cả số lỗi, mức độ học quá khớp, khả năng giải thích và chi phí tính toán trên từng bộ dữ liệu.

## Dùng chung kết quả

Hai phần dùng cùng quy ước trong [tài liệu thực nghiệm](docs/LABWORK_REQUIREMENTS.md#dữ-liệu-và-kết-quả-dùng-chung). Mình lưu cách chia tập ở `outputs/tables/data_split_indices.csv`. Hoàng Anh đọc lại file này để hai mô hình được chấm trên cùng từng mẫu. Khi ghép báo cáo, cả hai cùng đối chiếu số liệu với các bảng và hình đã xuất.

## Cài đặt và cấu trúc thư mục

Từ thư mục gốc của repo, chạy lệnh sau trong môi trường Python của bạn.

```bash
python -m pip install -r requirements.txt
```

| Thư mục | Nội dung |
| --- | --- |
| `docs/` | Đề PDF và yêu cầu của bài |
| `src/` | Mã xử lý dữ liệu, huấn luyện và đánh giá |
| `notebooks/` | Notebook phân tích và trình bày kết quả |
| `outputs/tables/` | Chỉ số chia tập và các bảng CSV |
| `outputs/figures/` | Hình cây và biểu đồ cho báo cáo |
| `report/` | Báo cáo chung của nhóm |
