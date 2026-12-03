# Thí nghiệm cải thiện: tách đánh giá và thao tác từng bước

## Giao thức đã chốt

- Model Qwen2.5-1.5B-Instruct-4bit, revision `8b403126fc14f14cfc99bb4cfa72ecbc129ea677`.
- `config/study.json` dùng protocol v2, pin cả mode lẫn phiên bản prompt:
  `expression-v1` / `v3` và `steps-v1` / `v2`.
- Hiệu chỉnh: 6 task seed 100–105. Đánh giá mới: 24 task seed 1000–1023,
  mỗi họ `sum`, `mixed`, `24` có 8 task, 3 lượt/task.
- Khóa nội dung task bằng `(sorted(cards), target)`. Không trùng giữa đánh
  giá, hiệu chỉnh, 24 task cũ, các ví dụ cố định hoặc trong chính bộ đánh giá.
- Cùng task, attempt, seed ban đầu 1900–1971, temperature 0.8, top_p 0.95,
  giới hạn 128 token cho mỗi lần gọi. Mỗi episode khởi tạo lại RNG; các lượt
  thao tác sau tiếp tục RNG đó, không retry và không tự sửa action.
- Commit `1f54356` chốt code, prompt, config và study **trước** khi chạy
  đánh giá. Generation từ chối evaluation nếu code/config chưa commit.
  Manifest ghi commit, hash source và `source_dirty: false`; comparison
  yêu cầu cả hai phương pháp dùng cùng snapshot.
- Sau khi xem kết quả đánh giá không sửa prompt, task hay cấu hình model.

## Hiệu chỉnh đã giữ lại

| Run | Episode | PASS | Giữ | Lần gọi model |
| --- | ---: | ---: | ---: | ---: |
| `data/calibration-steps` — prompt v1 | 18 | 0 | 0 | 32 |
| `data/calibration-steps-v2` — prompt có action menu | 18 | 2 | 1 | 48 |

Prompt v1 thường nhầm ID với giá trị hoặc chọn thẻ đã dùng. Prompt v2 đưa
`allowed_actions` tại từng trạng thái. Menu liệt kê mọi cặp ID còn sống và
bốn phép toán, bỏ phép chia cho giá trị 0; không dùng target hoặc solver
để chọn/đánh dấu hành động tốt. Model vẫn có thể trả action sai và bị FAIL.
Thứ tự menu xác định theo thứ tự thẻ, cặp ID và `+ - * /`.

Hai calibration này dùng protocol v1, được lưu đầy đủ trong từng run và
`config/study-v1-calibration.json`; protocol v2 thêm ràng buộc phương pháp
cho evaluation. Không có evaluation nào được chạy bằng protocol v1.

## Environment nhiều bước

`StepArithmeticEnv.reset(seed)` trả target, pool có ID/giá trị, số bước đã
thực hiện và số bước còn lại. Model trả đúng một JSON, ví dụ:

```json
{"left": 0, "op": "+", "right": 1}
```

Hai ID phải khác nhau, còn trong pool, có kiểu integer (không chấp nhận
boolean hoặc float). Các ID 0–3 là thẻ gốc; ID 4, 5, 6 là kết quả tạo mới.
Environment tính bằng Fraction, bỏ hai ID cũ rồi thêm ID mới. Không có
khả năng dùng lại thẻ đã tiêu thụ. Không dùng `eval` hay chạy code model.

JSON có trường trùng, trường thừa, thiếu trường, op lạ, ID không tồn tại,
chia cho 0 hoặc output quá 256 ký tự sẽ kết thúc episode với FAIL. Thẻ
không bị đổi khi action sai. Ba action hợp lệ để lại đúng một thẻ; biểu
thức được dựng lại còn phải qua verifier AST/multiset ban đầu. Do đó không
thể đạt target bằng cách bỏ thẻ gốc hoặc cung cấp trường `result` giả.

## Raw, trajectory và SFT

Một dòng `raw.jsonl` là một **episode**, gồm ID, task, attempt, seed và
`turns`. Mỗi turn lưu full `messages` đã gửi model cùng `output` nguyên văn.
Một episode có 1–3 lần gọi model: action sai kết thúc sớm, không bị bỏ qua.

`accepted.jsonl` và `rejected.jsonl` thêm `transitions` và `verdict`.
Mỗi transition có accepted, code, reason, ID/giá trị vừa tạo, state đầy đủ
và verdict nếu đã terminal. Đây là action/feedback thật của environment;
không phải chain-of-thought do model cung cấp.

Audit tự reset, dựng lại prompt/menu, chạy từng raw action và kiểm mọi
state/feedback. Episode thiếu bước terminal, thừa action sau terminal hoặc
sửa history/transition đều không đạt. Accepted chỉ chứa toàn bộ episode
đúng; dedupe theo task và AST cuối như pipeline gốc.

SFT lưu đúng các lượt system/user/assistant của model và phản hồi environment
qua user messages. Một episode PASS có 7 messages (system, 3 user, 3 assistant).
Dữ liệu này dùng được để thử fine-tuning sau khi thiết kế loss mask phù hợp;
chưa train hoặc đánh giá sau train.

## So sánh và giới hạn

`compare` audit hai run trước, rồi ghép theo cùng task/attempt. Báo cáo
`both_pass`, `steps_only`, `expression_only`, `both_fail`, số mẫu giữ,
độ phủ họ task và số lần gọi thực tế. Ba nhóm accepted/rejected/duplicate
được ghép lại đầy đủ; PASS trùng vẫn tính trong pass rate trước dedupe.

Đây là so sánh **hai hệ thống hoàn chỉnh**: prompt, giao diện và hỗ trợ tính
khác nhau. Expression/v3 có tám ứng viên biểu thức; steps/v2 có menu action
và environment tính hộ. Một episode steps được tối đa 3 lần gọi so với 1
lần của expression, và còn có prompt dài hơn. Vì thế không phải so sánh
cùng compute, không thể kết luận riêng calculator gây ra chênh lệch.

Các task chưa dùng để hiệu chỉnh nhưng vẫn là puzzle nhỏ do cùng generator
sinh ra; đây không phải bằng chứng tổng quát sang bài toán thực tế. Split
tách theo nội dung task, không bảo đảm model chưa từng thấy bài tương tự khi
pretrain. Mẫu nhỏ, một model, một cấu hình; không khẳng định ý nghĩa thống kê.
Hash hỗ trợ kiểm tra tái lập, không phải chữ ký xác thực nguồn gốc output.

## Chạy lại

Chấm/replay không cần model hoặc thư viện ngoài Python 3.12:

```bash
python3 -m arithmetic_lab study-check config/study.json
python3 -m arithmetic_lab audit data/evaluation-expression
python3 -m arithmetic_lab audit data/evaluation-steps
python3 -m arithmetic_lab compare data/evaluation-expression data/evaluation-steps --out scratch/comparison.json
python3 -m arithmetic_lab replay data/evaluation-steps --out scratch/steps-replay
python3 -m arithmetic_lab redteam --mode steps
```

Sinh mới tại gốc repo trên Apple Silicon, code/config đã commit:

```bash
.venv/bin/python -m arithmetic_lab generate --config config/evaluation-expression.json --study config/study.json --out scratch/fresh-expression
.venv/bin/python -m arithmetic_lab generate --config config/evaluation-steps.json --study config/study.json --out scratch/fresh-steps
```

Sau một cải tiến mới, cần thiết kế protocol và bộ đánh giá mới trước khi đo;
không dùng tiếp bộ đã thấy để hiệu chỉnh rồi gọi nó là held-out evaluation.

## Số liệu evaluation đã lưu

Chênh lệch PASS của cách từng bước là -4.17 điểm phần trăm trên mẫu này. Cách mới chưa tăng tỉ lệ PASS trong lần chạy này.

| Phương pháp | Episode | PASS | FAIL | Giữ | Gọi model |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expression/v3 | 72 | 6 | 66 | 5 | 72 |
| Steps/v2 | 72 | 3 | 69 | 3 | 186 |

Paired episodes: `{'both_pass': 0, 'steps_only': 3, 'expression_only': 6, 'both_fail': 63}`. Kết quả được tính bằng `compare`, không gộp
calibration hoặc các run ban đầu vào evaluation.
