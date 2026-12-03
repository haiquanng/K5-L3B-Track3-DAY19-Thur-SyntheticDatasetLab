# LAB 19 · Thur · Dataset biểu thức số học

**Nguyễn Văn Hải Quân · 2A202603994 · L3B · nhóm một người.**
[TEAM](../TEAM.md) · [Đề gốc](../docs/assignment.md) · [Rubric](../RUBRIC.md) · [Guide offline](../guide/index.html)

**Task và verifier.** Ghép bốn thẻ số nguyên 1–9 bằng `+ - * /` và ngoặc để
đạt số đích, dùng mỗi thẻ đúng một lần. `reset(seed)` tạo task có lời giải;
`step(expression)` nhận một biểu thức rồi kết thúc episode. Solver duyệt tổ
hợp độc lập kiểm tra tính khả thi. Verifier kiểm cú pháp bằng AST, đúng
multiset thẻ, chia khác 0 và kết quả bằng `Fraction`, không dùng `eval`.
Giới hạn 256 ký tự/16 AST node; trả PASS/FAIL, reason code và trace phép toán.

**Đã chạy thật ngày 03/12/2026, miễn phí tại máy.** Bộ chính dùng
[Qwen2.5-1.5B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit)
qua [MLX-LM](https://github.com/ml-explore/mlx-lm), revision
`8b403126fc14f14cfc99bb4cfa72ecbc129ea677`; seed task 0–23, 3 lượt/task,
temperature 0.8, top_p 0.95, tối đa 128 token. Prompt v3 có tám ứng viên
không gán nhãn, tạo từ template chỉ dựa trên thẻ; model được viết đáp án khác.
Không sửa output hoặc retry để thay một FAIL bằng PASS; không cần API key.

| Run riêng | Model / prompt | Sinh | PASS | FAIL | Giữ sau dedupe |
| --- | --- | ---: | ---: | ---: | ---: |
| [Pilot đầu](../data/pilot/summary.json) | 0.5B / v1 | 12 | 0 | 12 | 0 |
| [Pilot 1.5B](../data/pilot-1.5b/summary.json) | 1.5B / v1 | 12 | 0 | 12 | 0 |
| [Pilot v2](../data/pilot-v2/summary.json) | 1.5B / v2 | 12 | 0 | 12 | 0 |
| [Pilot v3](../data/pilot-v3/summary.json) | 1.5B / v3 | 12 | 1 | 11 | 1 |
| **[Bộ chính](../data/main/summary.json)** | **1.5B / v3** | **72** | **9** | **63** | **6** |

Bộ chính: **12,5% PASS**, 3 PASS trùng; 6/24 task có PASS, 5 task có cả
PASS và FAIL, 1 task toàn PASS, 18 task toàn FAIL. Loại 62 lượt sai giá trị
và 1 lượt sai thẻ. Dedupe theo thẻ/đích/cây biểu thức chuẩn hóa; chưa gộp
các biểu thức tương đương đại số. Pilot được giữ riêng, không gộp vào bộ chính.

**Bằng chứng và cách tính lại.** [Code](../arithmetic_lab), [raw đủ 72 lượt](../data/main/raw.jsonl),
[6 mẫu giữ](../data/main/accepted.jsonl), [63 mẫu loại kèm lý do](../data/main/rejected.jsonl),
[3 mẫu trùng](../data/main/duplicates.jsonl), [hội thoại SFT](../data/main/sft.jsonl),
[config](../config/experiment.json), [runtime và hash](../data/main/manifest.json).
Chạy tại gốc repo, chỉ cần Python 3.12, không cài thư viện hoặc kết nối mạng:

```bash
python3 -m unittest discover -s tests -v
python3 -m arithmetic_lab audit data/main
python3 -m arithmetic_lab redteam
python3 -m arithmetic_lab replay data/main --out scratch/replay
```

Audit chấm lại mọi raw output, kiểm task/prompt/seed, nhãn, trace, phân hoạch,
SFT và số liệu. Run thiếu dòng không được coi là hoàn thành. [Hướng dẫn sinh
lại bằng model và schema dữ liệu](../docs/reproducibility.md).

| Mẫu thật trong bộ chính | Kết quả |
| --- | --- |
| `1:1`: thẻ `[3,2,5,2]`, đích 9, `3*2+5-2` | PASS, giá trị 9 |
| `0:0`: thẻ `[7,7,1,5]`, đích 20, `7*7-1+5` | FAIL, giá trị 53 |
| `19:2`: thẻ `[1,9,2,9]`, đích 2, `1*9-2+2` | FAIL, thay một thẻ 9 bằng 2 |

**Tự thử lừa.** Với thẻ `[1,2,3,4]`, đích 10, chỉ trả `10` lừa được bộ
chấm demo kiểm chuỗi chứa số đích. Verifier dùng cho dataset chặn output này;
đồng thời kiểm thẻ và thực sự tính biểu thức. [26 ca đã chạy](../data/redteam.json):
chặn 22 ca tấn công/biên, nhận cả 4 đối chứng hợp lệ, không lệch kỳ vọng.
Bộ chấm yếu chỉ để minh họa, chưa từng dùng để gán nhãn dataset.

**Giới hạn và phần chưa làm.** Pass rate còn thấp dù đã hiệu chỉnh model và
prompt; đây là task có gợi ý, chưa đo khả năng giải tự do. Dataset cuối chỉ
có 5 mẫu họ `mixed`, 1 mẫu họ `24`, không có mẫu họ `sum`. Task nhỏ, ít đa
dạng; chưa đạt độ khó cân bằng. Main dùng lại 6 task pilot nên không phải
benchmark held-out. Trace là phép toán verifier tính lại, không phải suy nghĩ
của model. Chưa train hoặc đánh giá sau train; chưa chứng minh verifier không
còn exploit. Chấm lại raw xác định hoàn toàn; sinh lại trên runtime khác có
thể khác output. Có một smoke test trước pilot, không tính vào các run trên.

Có sử dụng **OpenAI Codex** hỗ trợ đọc đề, thiết kế, viết code, chạy model,
kiểm tra và soạn báo cáo. Toàn bộ số liệu trên lấy từ các file đã lưu.
