# LAB 19 · Thur · Dataset số học có verifier

**Nguyễn Văn Hải Quân · 2A202603994 · L3B · nhóm một người.**
[TEAM](TEAM.md) · [Đề gốc](docs/assignment.md) · [Rubric](RUBRIC.md) · [Guide](guide/index.html)

**Task và environment.** Ghép bốn thẻ 1–9 bằng `+ - * /` và ngoặc để đạt
đích, dùng mỗi thẻ đúng một lần. Có hai cách: nộp toàn bộ biểu thức hoặc
thao tác tối đa ba bước. Mỗi action chọn hai ID thẻ còn sống và một phép
toán; environment tính bằng `Fraction`, tiêu thụ hai ID và tạo ID mới.
Action sai kết thúc FAIL, không sửa hoặc retry. Biểu thức cuối còn phải qua
verifier AST/multiset ban đầu; không dùng `eval` hay chạy code model.

**Đánh giá tách riêng, đã chạy thật.** [Protocol v2](config/study.json) được
chốt tại commit `1f54356` **trước** evaluation. Task 1000–1023 gồm 8 task mỗi
họ; không trùng nội dung với 24 task cũ, 6 task hiệu chỉnh mới hoặc ví dụ.
Cùng Qwen2.5-1.5B-Instruct-4bit, revision `8b403126fc14f14cfc99bb4cfa72ecbc129ea677`,
3 lượt/task, seed ban đầu 1900–1971, temperature 0.8, top_p 0.95, 128 token/call.
Model chạy qua MLX tại máy, không cần API key. Config pin cả mode và prompt;
manifest ghi commit/hash source sạch. Sau evaluation không hiệu chỉnh thêm.

| Phương pháp trên cùng 24 task mới | Episode | PASS | FAIL | PASS % | Giữ sau dedupe | Gọi model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Biểu thức / prompt v3](data/evaluation-expression/summary.json) | 72 | 6 | 66 | 8.33 | 5 | 72 |
| [Từng bước / prompt v2](data/evaluation-steps/summary.json) | 72 | 3 | 69 | 4.17 | 3 | 186 |

Chênh lệch PASS của cách từng bước là -4.17 điểm phần trăm trên mẫu này. Cách mới chưa tăng tỉ lệ PASS trong lần chạy này.
**Đây không phải so sánh cùng compute:** cách từng bước có tới ba lần gọi
và prompt dài hơn. Biểu thức có 8 gợi ý; từng bước có menu mọi action hợp
lệ, không đánh dấu đáp án. Không quy chênh lệch riêng cho calculator.

| Họ task | PASS biểu thức | PASS từng bước |
| --- | ---: | ---: |
| `sum` | 1/24 | 3/24 |
| `mixed` | 5/24 | 0/24 |
| `24` | 0/24 | 0/24 |

Ghép theo task/attempt: cùng PASS 0, chỉ từng bước PASS
3, chỉ biểu thức PASS 6, cùng FAIL
63. [Báo cáo máy tính lại](data/comparison.json) có đầy đủ
số liệu từng task/họ, hash input và chi phí gọi. Dedupe theo thẻ/đích/AST;
chưa gộp tương đương đại số. Số PASS tính trước dedupe.

**Dữ liệu và thử nghiệm thất bại đều được giữ.** Mỗi run có `raw.jsonl`,
`accepted.jsonl`, `rejected.jsonl` kèm lý do, `duplicates.jsonl`, `sft.jsonl`,
summary và manifest. [Raw từng bước](data/evaluation-steps/raw.jsonl) lưu mọi
hội thoại/action thật; [mẫu giữ](data/evaluation-steps/accepted.jsonl) thêm mọi
transition đã replay. Hiệu chỉnh prompt từng bước v1: 0/18 PASS (32 calls);
v2 có action menu: 2/18 PASS (48 calls, giữ 1). [Các run ban đầu](docs/initial-results.md)
vẫn nguyên vẹn, gồm bộ cũ 72 lượt, 9 PASS, giữ 6; không gọi bộ cũ là held-out.

**Tính lại offline**, tại gốc repo, chỉ cần Python 3.12:

```bash
python3 -m unittest discover -s tests -v
python3 -m arithmetic_lab study-check config/study.json
python3 -m arithmetic_lab audit data/evaluation-steps
python3 -m arithmetic_lab compare data/evaluation-expression data/evaluation-steps
python3 -m arithmetic_lab replay data/evaluation-steps --out scratch/steps-replay
```

Audit kiểm mọi task/prompt/seed/action/state/nhãn/trace/SFT và số liệu;
run thiếu bước terminal bị từ chối. [Hướng dẫn và thiết kế](docs/stepped-study.md)
có lệnh sinh lại, schema và giới hạn. Trace gồm phản hồi environment được
kiểm lại, không phải suy nghĩ của model.

**Tự thử lừa.** [26 ca verifier biểu thức](data/redteam.json) và
[18 ca action](data/step-redteam.json) đều khớp kỳ vọng. Verifier chặn trả
hằng số đích, giả trường `result`, ID đã dùng, dùng cùng ID hai lần, boolean,
JSON trùng trường và chia cho 0; đối chứng có phân số/giá trị âm vẫn PASS.
Không khẳng định đã chứng minh hết exploit.

**Giới hạn.** Mẫu nhỏ, một model, cùng generator puzzle; chỉ kiểm task mới
trong phạm vi này. Tỉ lệ PASS còn thấp, model vẫn sai chiến lược/ID dù có
hỗ trợ. Cách từng bước giữ 3 mẫu họ `sum`, chưa giữ được mẫu `mixed` hoặc `24`. Chưa train,
đánh giá sau train hoặc chạy so sánh cùng ngân sách. Sinh mới có thể khác
trên runtime khác; replay raw xác định hoàn toàn. Dữ liệu/hash không phải
chữ ký xác thực nguồn gốc. Không dùng kết quả này để suy rộng năng lực model.

Có sử dụng **OpenAI Codex** hỗ trợ thiết kế, viết code, chạy model, kiểm tra
và soạn báo cáo. Toàn bộ số liệu lấy từ các output đã lưu.
