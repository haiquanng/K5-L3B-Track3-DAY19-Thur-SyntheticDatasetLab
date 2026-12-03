# Cách chạy và đọc dữ liệu

## Chấm lại offline (mọi hệ điều hành có Python 3.12)

Không cần cài package, model, API key hoặc kết nối mạng:

```bash
python3 -m unittest discover -s tests -v
python3 -m arithmetic_lab audit data/pilot
python3 -m arithmetic_lab audit data/pilot-1.5b
python3 -m arithmetic_lab audit data/main
python3 -m arithmetic_lab redteam --out scratch/redteam.json
python3 -m arithmetic_lab replay data/main --out scratch/replay
diff -ru data/main scratch/replay
```

Chạy ở thư mục gốc repo. Các thư mục output của `generate`/`replay` phải
chưa tồn tại, để tránh ghi đè kết quả cũ. Với lần chạy tiếp, chọn tên mới.
`audit` trả exit code 0 khi tất cả kết quả khớp, code 1 và lý do khi lỗi.

## Sinh lại bằng model thật (Mac Apple Silicon)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-mlx.txt
.venv/bin/python -m arithmetic_lab generate --config config/experiment.json --out scratch/new-run
python3 -m arithmetic_lab audit scratch/new-run
```

Hoặc dùng `uv venv --python 3.12` và
`uv pip install --python .venv/bin/python -r requirements-mlx.txt`.
Đây là model công khai, tải lần đầu từ Hugging Face, không cần API key.
Trọng số/cache và virtualenv không được commit. `requirements-mlx.txt`
đóng băng toàn bộ package trong môi trường đã chạy, chỉ dành cho Apple Silicon.
Config pin revision model bằng commit SHA, không dùng revision `main`.

Seed của một lượt = `sampling_seed + task_index * attempts_per_task + attempt`.
Model có chat template chính thức, temperature 0.8, top_p 0.95, giới hạn
128 token. Không ép grammar, không sửa đáp án, không retry khi FAIL.
Token bị cắt có thể làm output không hợp lệ; mẫu đó vẫn bị chấm và lưu.
Solver chỉ dùng để xác nhận task có lời giải, không thay thế lời đáp model.

Seed và phiên bản cố định giúp tái lập cấu hình, nhưng không bảo đảm output
sinh mới giống từng byte trên phần cứng/runtime khác. Chấm lại output gốc
thì xác định hoàn toàn và không cần model. Hash giúp phát hiện thay đổi
ngoài ý muốn; chúng không phải chữ ký chứng minh nguồn gốc của output.

## Task và episode

`ArithmeticEnv.reset(seed)` tạo task có bốn số nguyên 1..9 và đích 1..100.
Một action là nộp **toàn bộ một biểu thức**; `step(expression)` kết thúc
episode với PASS/FAIL và lý do. Không phải agent nhiều lượt. Mỗi lần thử
được reset độc lập và không thấy output lần trước.

Ba họ task xen kẽ theo `seed % 3`:

| Họ | Cách tạo đích |
| --- | --- |
| `sum` | Tổng bốn thẻ |
| `mixed` | `a*b+c-d`, chỉ nhận đích dương |
| `24` | Đích 24; lấy lại thẻ nếu solver không tìm được lời giải |

Đây là các họ sinh task, không phải nhãn độ khó được đo độc lập. Cùng seed
tạo cùng task. Solver duyệt mọi cách kết hợp từng cặp giá trị bằng bốn phép
tính, tính chính xác và memo các trạng thái thất bại. Prompt không có
reference solution và không cho biết họ task. Có một ví dụ định dạng cố định
trong system prompt, được lưu cùng mỗi output.

Verifier giới hạn 256 ký tự và 16 AST node; chỉ nhận chữ số ASCII, các phép
toán và ngoặc. Mỗi thẻ phải xuất hiện đúng số lần trong multiset, không ghép
số hay thêm hằng. `Fraction` kiểm chính xác từng phép tính và kết quả cuối.
Không gọi `eval`, không chạy code model. `trace` là các phép toán được
verifier tính lại, **không phải chain-of-thought do model sinh**.

## File và cách đếm

Mỗi thư mục run có:

| File | Nội dung |
| --- | --- |
| `config.json` | Model, revision, task seeds, số lượt và sampling |
| `raw.jsonl` | Tất cả output nguyên văn, task, prompt và sampling seed |
| `accepted.jsonl` | PASS duy nhất sau dedupe, kèm nhãn và trace |
| `rejected.jsonl` | Toàn bộ FAIL, kèm reason code và giải thích |
| `duplicates.jsonl` | PASS trùng đã loại khỏi dataset cuối |
| `sft.jsonl` | Hội thoại system/user/assistant của các mẫu giữ, có `source_id` |
| `summary.json` | Tổng số, từng task, từng họ và phân bố lý do loại |
| `manifest.json` | Trạng thái complete, phiên bản verifier, hash input và runtime |

Một dòng raw là một lần gọi model. `generated = passed + failed`;
`passed = kept + duplicates`. Pass rate tính trước dedupe.
`tasks_with_pass` là số task có ít nhất một PASS; `tasks_with_both` có cả
PASS và FAIL. Không suy rộng số liệu của mẫu nhỏ ra năng lực model nói chung.

Dedupe theo `(sorted(cards), target, canonical_AST)`: bỏ khác biệt khoảng
trắng/ngoặc dư, gộp task cùng nội dung. Chưa gộp các biểu thức giao hoán hoặc
tương đương đại số. `sft.jsonl` chỉ là format sẵn để dùng tiếp; chưa train.

Audit kiểm số dòng bằng số lượt đã cấu hình, dựng lại task/prompt/seed theo
thứ tự, chấm lại mọi raw output, so toàn bộ nhãn, trace, mẫu giữ/loại/trùng,
SFT và số liệu. Run thiếu dòng hoặc thiếu manifest complete không được coi
là hoàn thành. Output đang chạy được flush từng dòng; nếu bị ngắt, raw còn
để xem và `in_progress.json` ghi cấu hình runtime, nhưng audit sẽ từ chối.

## Pilot và phạm vi báo cáo

Giữ riêng pilot 0.5B và pilot 1.5B. Chọn model theo pilot nên đây là bước
hiệu chỉnh, không phải benchmark độc lập. Main có task 0..23, gồm cả 0..5
đã thấy ở pilot; không gọi đây là held-out evaluation.

Có một lời gọi smoke test 0.5B trước pilot để xác nhận MLX chạy được,
output `14 * (5 - 7) = 20`; không thuộc các run được đăng ký và không được
tính vào bất kỳ summary nào. Sau smoke test không thay đổi prompt/verifier.
Các con số README đề cập riêng từng run có đầy đủ raw rows.
