# V16 · Bản hiện hành

[PDF](main.pdf) · [Gói rà soát và chỉnh trực tiếp](../paper-brainstorm/output/pdf/P2_EXPERT_PACKET_V16.zip) · [Thay đổi và bằng chứng](../paper-brainstorm/p2/analysis/v16/README.md). 8 trang nội dung chính, 16 trang tổng cộng. Kết quả theo vị trí dùng Bảng 13–15, pilot người chấm ở Phụ lục I. Các đường dẫn PDF và LaTeX dùng chung luôn trỏ tới bản mới nhất.

# V15 · Lịch sử

[PDF](main.pdf) · [Kết quả sau phản biện V14](../paper-brainstorm/p2/analysis/v15/README.md) · [Prompt V15](../paper-brainstorm/output/pdf/P2_EXPERT_PROMPT_V15.md). Bốn hình đã cập nhật. Hình 3 biểu diễn trực tiếp hàm tuyến tính. Hình 4 có khoảng từng phân vị. Phụ lục G và H kiểm tra lựa chọn ngưỡng và biến đổi phân phối điểm. Bảng 8–14 dùng số liệu mới và các kiểm tra phụ. Ghi chú dưới đây ghi lại bản trước V15.

# P2 · Bản đọc cho ARR tháng 1/2027

[PDF](main.pdf) · [Nguồn LaTeX để biên dịch độc lập](../paper-brainstorm/output/pdf/P2_ACL_2027_ARR_LaTeX.zip) · [Đối chiếu từng tệp TeX trước và sau](../paper-brainstorm/output/pdf/P2_review_diff.html) · [Bản lưu trước khi sửa](../paper-brainstorm/archive/p2-pre-v13-20261229/manuscript.tar.gz)

[Đối chiếu bốn hình trước và sau](../paper-brainstorm/output/pdf/P2_figure_comparison.html) · [Bản lưu trước khi đổi hình](../paper-brainstorm/archive/p2-before-figures-20261229/source.tar.gz)

Bốn hình hiện dùng dải tỷ trọng gradient, ma trận chênh lệch đi cùng so sánh ghép cặp, biểu đồ ký hiệu cho mô hình hai bước và sáu đồ thị cùng thang đo. Hình 2 có sáu cột theo từng tổ hợp mô hình và dữ liệu. Các biểu đồ đều đọc cùng nguồn với bản trước. Mã vẽ dùng Arial và Georgia Italic trên macOS.

## Trọng tâm để trao đổi với giáo sư

Khi huấn luyện một classifier đọc lời giải một lượt, ta có thể lấy trung bình mức phạt của các bước hợp lệ hoặc phạt điểm nghi ngờ cao nhất qua log-sum-exp. Hai cách này có thể thay đổi vị trí mô hình ngắt một lời giải đúng. Vì vậy, cần đọc kết quả định vị lỗi cùng với phân bố vị trí báo nhầm. Giữ nguyên tỷ lệ chấp nhận toàn lời giải chưa đủ để giữ nguyên phân bố đó.

Hướng dẫn đọc nhanh là Hình 1, Hình 2, Bảng 1 rồi Hình 4. Hình 3 là ví dụ toán học cho thấy vì sao thứ tự hai loss có thể đảo. Câu hỏi chính vẫn là chọn tín hiệu huấn luyện. Thay đổi ngưỡng theo vị trí là phép kiểm tra trên cùng điểm đã lưu.

## Rà từng đoạn

| Nội dung | Quyết định biên tập và lý do |
|---|---|
| Tên và abstract | Đổi tên để nêu đúng đối tượng là training loss và vị trí báo nhầm. Abstract giới thiệu cách dừng trước khi nói đến pooling. Nêu rõ kết quả tại phân vị được chọn sau khi xem dữ liệu. |
| Mở đầu, đoạn 1 | Giữ ví dụ tutor. Người đọc biết hai dạng phản hồi sai và mục tiêu trước khi gặp thuật ngữ PRM. |
| Mở đầu, đoạn 2 và Hình 1 | Dùng lại bài phương trình bậc nhất. Lời giải sạch có một logit dương. Hình minh họa tỷ trọng đạo hàm theo logit trên cùng ví dụ. Các logit ở đây là giả định. |
| Mở đầu, đoạn 3 và hai RQ | Giới thiệu hai verifier có thể ngắt cùng số lời giải đúng nhưng ở những thời điểm khác nhau. RQ1 nói về training, RQ2 kiểm tra phần còn lại sau khi khớp báo nhầm. |
| Hình 2 | Đặt vị trí báo nhầm trên lời giải sạch cạnh độ chính xác trên lời giải sai ngay từ bước đầu. Cùng thứ tự backbone và tập dữ liệu ở cả hai ô. Đọc khoảng trên hiệu ghép cặp ở Bảng 6 trước khi kết luận. |
| §2.1–2.3 | Giữ định nghĩa dừng tại bước đầu vượt ngưỡng và quy ước bằng ngưỡng là hợp lệ. Giới thiệu U, V, C tại nơi dùng. Tách mẫu số lời giải sai và lời giải sạch. Phân rã Hit, Blocked và Exact dùng cùng mẫu số lời giải sai. |
| §2.4 | Trình bày BCE, mean và smooth max. Hai loss sau cùng giữ nguyên margin và trọng số nhóm. Phản ví dụ pha loãng chỉ áp dụng cho thành phần phạt nhóm hợp lệ. |
| §3.1–3.2 | Nêu điều kiện phân phối trước mệnh đề. Phép biến đổi tăng ngặt theo vị trí giữ nguyên xếp hạng tại vị trí đó. Đổi tỷ lệ lỗi bước đầu có thể đảo lựa chọn loss. Mô hình hai bước là ví dụ tồn tại. Nghiệm smooth max được tính số. |
| §3.3 | Ngân sách theo dải lấy trên toàn bộ lớp sạch. Phân vị của từng dải được tính trong các lời giải còn lại. Tính bất biến cần cùng phép biến đổi tăng ngặt trên cả dải ở calibration lẫn evaluation. |
| §4 và Bảng 1 | E5 là đối chiếu khóa nội bộ trên PRM800K. Hai backbone 4B đều phải đạt tiêu chí. Thử nghiệm xếp hạng bổ sung thuộc so sánh có điều kiện, ngoài bộ 90 checkpoint. |
| §5.1 | Giữ kết quả bất lợi tại zero. Nêu điều kiện phụ tại ngưỡng dev đã thất bại dù metric cân bằng tăng. Không dùng kết quả sau để thay đổi quyết định trước. |
| §5.2 | Tách kết quả tại một phân vị, trung bình trên một dải và trung bình toàn dải. Phân biệt AUROC theo cặp với Exact theo đề. Hình 4 dùng lưới để vẽ. Bảng dùng tích phân chính xác trên phân vị thực nghiệm. |
| §5.3 | Nêu cả cỡ nhóm lỗi bước đầu và khoảng cho chênh lệch sau khi khớp. Tách chênh lệch này khỏi thay đổi của chính nó. Giữ kết quả tổng hợp còn dương trên ProcessBench và phép thử độ nhạy hai dải. |
| §6–8 | Chuyển từ mô tả sang khuyến nghị đánh giá. Phân biệt với P1 ở đơn vị phân tích và câu hỏi huấn luyện. Không suy ra cơ chế nhân quả, năng lực sửa lỗi hay giới hạn compute. |
| Phụ lục A–F | Ghi cách chọn cohort, loss và batch, cách lấy mẫu lại, ví dụ chuẩn, công thức tích phân với ties và kiểm tra đổi tỷ trọng lỗi. Bảng 7 thay đổi tỷ trọng giữa ba dải, giữ nguyên phân phối trong từng dải. Các khoảng cách là độ nhạy của ước lượng điểm. |

## Bằng chứng

| Phạm vi | Điểm bắt đầu để kiểm tra |
|---|---|
| Kết luận khóa trước | [Thiết kế E5](../paper-brainstorm/results_p2_e5/lock/PROTOCOL.md), [điểm theo seed](data/v13/e5_scores.csv), [khoảng đã khóa](data/v13/e5.json) |
| Thăm dò có đối chứng | [Giao thức 4B](../paper-brainstorm/p2/amean/PROTOCOL.md), [giao thức 9B](../paper-brainstorm/p2/scale9/PROTOCOL.md), [bảng 4B](data/v13/effects4.csv), [bảng 9B](data/v13/effects9.csv) |
| Hình 1 và 3 | [Đạo hàm trên điểm huấn luyện](data/v13/gradient.csv), [ví dụ tính số](../paper-brainstorm/p2/analysis/v13/check_review.py), [kết quả tính số](data/v13/review_checks.json) |
| Hình 2 và Bảng 5–6 | [Báo nhầm](data/v13/matched.csv), [khoảng khi fit lại](data/v13/refit.csv), [độ nhạy hai dải](data/v13/sensitivity.csv) |
| Hình 4 và Bảng 2, 4 | [Đường theo phân vị](data/v13/grid.csv), [diện tích theo dải](data/v13/bands.csv), [số cặp](data/v13/support.csv), [đối chiếu](data/v13/contrasts.csv) |
| Bảng 7 | [Trọng số và hiệu theo dải](data/v13/position.csv), [tính khoảng cách](paper_v13.py), [đối chiếu độc lập tại các đỉnh](verify_consistency.py) |

## Quy cách và các điểm còn mở

- Đã dùng mẫu review của [ACL](https://github.com/acl-org/acl-style-files) và đối chiếu [quy định ARR](https://aclrollingreview.org/cfp) cùng [định dạng ACLPUB](https://acl-org.github.io/ACLPUB/formatting.html). Đã đối chiếu P1 ở bố cục trang đầu và cách đặt hình hai cột.
- Các nguyên tắc biên tập đến từ [Writing Guide](https://github.com/zlab-princeton-internal/writing-guide), [Storytelling 101](https://practicespace.substack.com/p/storytelling-101-writing-tips-for), [Figure Guide](https://github.com/zlab-princeton-internal/figure-guide) và [AI Paper Checking](https://github.com/zlab-princeton-internal/ai-paper-checking). Mỗi đoạn đi từ câu hỏi hoặc định nghĩa đến chứng cứ và phạm vi diễn giải.
- Bản PDF có 7 trang nội dung chính, 11 trang tổng cộng. Cả 4 hình đều vẽ lại dạng vector. Có 7 bảng và 14 tài liệu được dẫn. Không có tràn khung, tham chiếu bỏ trống hoặc font Type 3. Log Tectonic còn cảnh báo khoảng trắng và một cảnh báo encoding trong lineno.sty. Kiểm tra văn bản xuất ra không thấy ký tự thay thế.
- Đã giữ trích dẫn ẩn danh tới P1 với trạng thái bản thảo. Nếu nộp đồng thời, cần đối chiếu trạng thái của cả hai, trích dẫn qua lại, nêu khác biệt và đính kèm mỗi bản ẩn danh theo [quy định nộp đồng thời](https://aclrollingreview.org/cfp). P1 không thay đổi trong lượt này.
- Đã thêm mục khai báo dùng trợ lý AI. Trước khi nộp cần rà lại cùng [checklist của ARR](https://aclrollingreview.org/authorchecklist) và xác nhận mô tả đúng toàn bộ quy trình nhóm. Bản nguồn độc lập dùng để biên dịch. Không chứa dữ liệu thô, checkpoint hoặc thông tin truy cập máy chủ.
- Phân tích trên các summary có sẵn. Không chạy lại các mô hình hoặc bootstrap lớn. Chưa có xác nhận độc lập cho mục tiêu chấp nhận đã chọn. Pilot 40 lời giải chưa có kết quả chấm trong bản thảo. Chưa mở E7.
