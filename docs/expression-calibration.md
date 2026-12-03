# Kết quả hiệu chỉnh biểu thức

Mỗi run hoàn tất có hai lượt cho mỗi bài. Tập 12 bài gồm bốn bài mỗi họ, lấy từ seed 2000 trở đi và loại nội dung trùng theo bốn thẻ đã sắp xếp cùng số đích. Các bài này tách khỏi các run trước và các ví dụ minh họa. Cùng một bộ bài đã được dùng nhiều lần khi thử prompt, vì vậy các số liệu dưới đây là kết quả hiệu chỉnh.

| Phương pháp | 1.5B đúng / giữ | 4B đúng / giữ |
| --- | ---: | ---: |
| v3 · tám biểu thức gợi ý | [4 / 2](../data/calibration-1p5b-direct/summary.json) | [2 / 1](../data/calibration-4b-direct/summary.json) |
| v4 · thêm phép tính trên cặp thẻ | [2 / 2](../data/calibration-1p5b-pairs/summary.json) | [2 / 1](../data/calibration-4b-pairs/summary.json) |
| v5 · nháp với gợi ý, chấm dòng FINAL | [1 / 1](../data/calibration-1p5b-worksheet/summary.json) | chưa chạy đủ |
| v6 · nháp tự do, chấm dòng FINAL | [0 / 0](../data/calibration-1p5b-free/summary.json) | [0 / 0](../data/calibration-4b-free/summary.json) |
| v7 · sinh biểu thức có ràng buộc cú pháp | [2 / 2](../data/calibration-1p5b-guided/summary.json) | [9 / 6](../data/calibration-4b-guided/summary.json) |
| v8 · chọn một trong 16 biểu thức | [4 / 3](../data/calibration-1p5b-choice/summary.json) | [0 / 0](../data/calibration-4b-choice/summary.json) |
| v9 · gọi model lần hai để nộp biểu thức từ bản nháp | chưa chạy đủ | [12 / 9](../data/calibration-4b-draft/summary.json) |
| v10 · so sánh toán hạng phải với giá trị cần đạt | [1 / 1](../data/calibration-1p5b-inverse/summary.json) | [10 / 5](../data/calibration-4b-inverse/summary.json) |
| v11 · gợi ý theo dự đoán số của model | [15 / 11](../data/calibration-1p5b-numeric/summary.json) | chưa chạy đủ |

Mỗi ô ghi số PASS trước dedupe và số mẫu giữ sau dedupe, cùng mẫu số 24. Chỉ các run đủ 24 lượt mới có manifest hoàn tất. Khi một số tiến trình chạy đồng thời vượt bộ nhớ GPU, chúng đã lưu lần lượt 11 lượt ở 4B/v5, 2 lượt ở 1.5B/v9 và 0 lượt ở 4B/v11. Lần chạy lại 4B/v11 đã dừng sau 10 lượt theo yêu cầu giảm tải máy. Các lượt dở dang không được gộp vào bảng.

## Cách sinh 11 mẫu

Code tạo các đề xuất từ 16 mẫu và ba hoán vị thẻ cố định, rút gọn hai toán hạng của phép cuối, rồi loại câu tính trùng. Model nhận từng câu như `7 * 4 =` bằng greedy decoding, tối đa 8 token. Các câu này được tạo độc lập với đích. Dòng số đầu tiên của mỗi câu trả lời là giá trị dự đoán. Code đưa những biểu thức có giá trị **dự đoán** trùng đích vào gợi ý. Nếu danh sách rỗng, model tự viết biểu thức từ bốn thẻ.

Ở lần sinh cuối, token hợp lệ phụ thuộc vào thẻ còn lại và cú pháp. Model vẫn có thể nộp sai giá trị hoặc chia cho 0. Verifier chấm biểu thức thực nộp, độc lập với các dự đoán. Unit test đưa vào một dự đoán sai nhưng trùng đích và kiểm rằng biểu thức sai vẫn bị loại. Dữ liệu SFT ghép đề trực tiếp với biểu thức cuối đã kiểm. Raw giữ cả các dự đoán, prompt có gợi ý và câu trả lời cuối.

12 bài dùng 509 dự đoán số và 24 đáp án cuối, tổng cộng 533 completion trong 36 lần gọi suy luận theo lô hoặc đơn lẻ. Hai lượt của một bài dùng lại cùng các dự đoán số. Cấu hình 1.5B cũ chỉ cần 24 completion, còn 4B với bản nháp cần 48. Do chênh lệch chi phí và do đã chọn phương pháp trên tập này, kết quả chỉ mô tả hiệu suất của từng cách trong lần hiệu chỉnh. Các gợi ý bao gồm dạng công thức đã dùng để sinh họ cộng và họ hỗn hợp.

## Tái lập

Dùng Python 3.12 để chấm lại offline hoặc tái tạo toàn bộ file dẫn xuất từ raw.

```bash
python3 -m arithmetic_lab audit data/calibration-1p5b-numeric
python3 -m arithmetic_lab replay data/calibration-1p5b-numeric --out scratch/numeric-replay
diff -ru data/calibration-1p5b-numeric scratch/numeric-replay
```

Muốn sinh mới trên Apple Silicon, cài dependencies trong `requirements-mlx.txt`, rồi chạy `python -m arithmetic_lab generate --config config/calibration-1p5b-numeric.json --out scratch/new-numeric` vào thư mục mới. Config pin model và revision, manifest ghi thư viện, seed và thời gian chạy. Mỗi run có thể audit trên CPU.
