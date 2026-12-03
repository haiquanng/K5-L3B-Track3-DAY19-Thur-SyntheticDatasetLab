# LAB 19 · Thur · Dataset số học có verifier

Nguyễn Văn Hải Quân · 2A202603994 · L3B · nhóm một người. [Thông tin nhóm](TEAM.md) · [Đề](docs/assignment.md) · [Rubric](RUBRIC.md)

**Bài toán.** Model ghép đúng bốn thẻ bằng `+ - * /` và ngoặc để đạt số đích. Environment nhận một biểu thức hoặc ba thao tác trên thẻ. Verifier duyệt cây cú pháp, kiểm số lần xuất hiện của từng thẻ và dùng phân số chính xác để chấm. Solver độc lập chỉ kiểm tra bài có nghiệm khi sinh đề.

**Dataset nộp.** Trong lần hiệu chỉnh có dự đoán số, Qwen2.5-1.5B sinh 24 đáp án, đúng 15, sai 9, giữ **11 mẫu khác nhau** sau khi loại 4 mẫu trùng cây biểu thức. Cả ba họ bài đều có mẫu đúng. Ví dụ, với `[9,7,2,1]` và đích 24, model nộp `(9*2)+7-1`. File SFT chứa đề và biểu thức cuối đã kiểm. [SFT 11 mẫu](data/calibration-1p5b-numeric/sft.jsonl) · [Mẫu bị loại và lý do](data/calibration-1p5b-numeric/rejected.jsonl) · [Output gốc](data/calibration-1p5b-numeric/raw.jsonl)

| Hiệu chỉnh trên cùng 12 bài, hai lượt mỗi bài | Đúng | Sai | Giữ sau lọc | Bài có cả đúng lẫn sai |
| --- | ---: | ---: | ---: | ---: |
| [1.5B, prompt biểu thức cũ](data/calibration-1p5b-direct/summary.json) | 4/24 | 20 | 2 | 0/12 |
| [4B, nháp rồi nộp biểu thức](data/calibration-4b-draft/summary.json) | 12/24 | 12 | 9 | 4/12 |
| [1.5B, có dự đoán số](data/calibration-1p5b-numeric/summary.json) | 15/24 | 9 | 11 | 1/12 |

Phương pháp dự đoán số dùng model để ước lượng phép toán cuối của các biểu thức gợi ý. Câu hỏi số học chỉ chứa hai toán hạng và phép toán. Bước nộp thấy các gợi ý có **dự đoán** trùng đích và tự sinh biểu thức. Trên 12 bài, phương pháp này dùng 509 dự đoán số gộp trong 12 batch và 24 lượt nộp cuối. Model đúng 4/8 lượt ở họ cộng, 8/8 ở họ hỗn hợp và 3/8 ở họ đích 24. [Cách sinh, chi phí và toàn bộ kết quả hiệu chỉnh](docs/expression-calibration.md)

**Đánh giá độc lập trước đó.** Trên 24 bài riêng biệt, model 1.5B với prompt biểu thức cũ đúng **6/72**, giữ 5 mẫu. Cách từng bước đúng **3/72**, giữ 3 mẫu. Phương pháp dự đoán số mới chỉ được đo trên tập hiệu chỉnh. Chưa đo mức tăng của nó trên bài mới hoặc sau huấn luyện. Dataset nhỏ và các công thức gợi ý thuận lợi cho họ cộng và họ hỗn hợp. [So sánh ghép cặp](data/comparison.json) · [Protocol và giới hạn](docs/stepped-study.md)

**Tự thử lừa verifier.** Với các thẻ `[1,2,3,4]` và đích 10, câu trả lời `10` qua được bộ chấm ngây thơ chỉ tìm chuỗi đích. Verifier của bài loại nó. 26 ca kiểm biểu thức và 18 ca kiểm action đều cho kết quả mong đợi, kể cả các đối chứng hợp lệ dùng phân số. [Kết quả biểu thức](data/redteam.json) · [Kết quả action](data/step-redteam.json)

**Kiểm lại tại máy** bằng Python 3.12 và thư viện chuẩn. Các lệnh này chỉ đọc dữ liệu đã lưu.

```bash
python3 -m unittest discover -s tests -q
python3 -m arithmetic_lab audit data/calibration-1p5b-numeric
python3 -m arithmetic_lab compare data/evaluation-expression data/evaluation-steps
```

Có sử dụng OpenAI Codex hỗ trợ thiết kế, viết code, chạy model, kiểm tra và soạn báo cáo. Các run ban đầu cũng được lưu cùng số liệu và giới hạn. [Kết quả ban đầu](docs/initial-results.md)
