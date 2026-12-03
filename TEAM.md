# Team

LAB 19 · Dataset từ environment của bạn.

## Thông tin nhóm

- Tên nhóm: `Thur`
- Lớp: `L3B`
- Nơi nộp: https://github.com/haiquanng/K5-L3B-Track3-DAY19-Thur-SyntheticDatasetLab
- Task: ghép bốn thẻ số bằng `+ - * /` và ngoặc để đạt số đích,
  dùng mỗi thẻ đúng một lần; chia theo phân số chính xác.
- Nhóm có một thành viên.

| STT | Họ và tên | MSSV | Vai |
| --: | --------- | ---- | --- |
| 1 | Nguyễn Văn Hải Quân | 2A202603994 | Environment, verifier, dataset và README |

## NguyenVanHaiQuan-2A202603994

### Phần việc phụ trách

Toàn bộ bài nộp: environment/verifier trong `arithmetic_lab/environment.py`,
solver độc lập trong `arithmetic_lab/solver.py`, pipeline sinh/chấm/lọc trong
`arithmetic_lab/generation.py` và `arithmetic_lab/dataset.py`, red team,
dataset, kiểm tra và báo cáo README.

### Đóng góp cụ thể

Environment cung cấp `reset(seed)` và `step(expression)`; mỗi episode là một
lần nộp biểu thức. Verifier giới hạn cú pháp, kiểm đúng multiset bốn thẻ và
tính bằng `Fraction`; không thực thi output. Solver duyệt tổ hợp độc lập để
loại task vô nghiệm, không đưa lời giải vào prompt hoặc dataset model.

Ca thử lừa: trả riêng số đích `10` cho thẻ `[1,2,3,4]`. Bộ chấm ngây thơ
kiểm chuỗi có chứa `10` sẽ PASS; verifier dùng trong bài từ chối vì biểu thức
không dùng đủ thẻ. Kết quả 26 ca gồm 22 ca tấn công và 4 đối chứng hợp lệ
được lưu trong `data/redteam.json`. Đây là demo so sánh với verifier yếu,
không phải một lỗ hổng từng được dùng để gán nhãn dataset.

Bộ chính sinh 72 lượt: 9 PASS, 63 FAIL; loại 3 PASS trùng, giữ 6 mẫu.
62 FAIL sai giá trị, 1 FAIL sai thẻ. Số liệu tính từ output gốc; xem README
và `data/main/summary.json`. Các lần pilot giữ riêng và không gộp vào kết
quả chính. Model chạy local, không cần API key.

Có sử dụng OpenAI Codex để đọc đề, hỗ trợ thiết kế, viết code, kiểm tra,
chạy model và soạn báo cáo; vai trò và bằng chứng được ghi minh bạch.

### Bằng chứng

```bash
python3 -m unittest discover -s tests -v
python3 -m arithmetic_lab audit data/main
python3 -m arithmetic_lab redteam
```

`data/main/raw.jsonl` giữ output model và seed; `accepted.jsonl`,
`rejected.jsonl`, `duplicates.jsonl`, `sft.jsonl` và `summary.json` là kết quả
chấm/lọc có thể tính lại offline. `manifest.json` ghi revision model, phiên
bản thư viện, thời điểm chạy và SHA-256 của input. Các giới hạn và phần
chưa làm được ghi trong README; chưa train hay đánh giá model sau train.

### Cải thiện sau bài nộp ban đầu

Đã bổ sung environment nhiều bước trong `arithmetic_lab/stepped.py`, replay
hội thoại/transition trong `trajectories.py`, protocol tách task theo nội dung
trong `study.py` và so sánh có audit trong `comparison.py`. Protocol v2 pin
cả phương pháp và prompt; đã commit trước khi đánh giá, không tune trên
24 task evaluation. Lưu cả hai calibration mới và các run cũ.

Evaluation biểu thức: 72 episode, 6 PASS, 66 FAIL,
giữ 5 mẫu; 72 lần gọi. Evaluation từng bước: 72 episode,
3 PASS, 69 FAIL, giữ 3 mẫu; 186 lần gọi. Có
0 PASS trùng. Chênh lệch và hạn chế ngân sách đã ghi trong README.
Không bỏ run không cải thiện. Report: `data/comparison.json`.

```bash
python3 -m arithmetic_lab study-check config/study.json
python3 -m arithmetic_lab audit data/evaluation-expression
python3 -m arithmetic_lab audit data/evaluation-steps
python3 -m arithmetic_lab compare data/evaluation-expression data/evaluation-steps
python3 -m arithmetic_lab redteam --mode steps
```

### Bộ mẫu bổ sung

Trên 12 bài hiệu chỉnh riêng, cấu hình 1.5B với gợi ý từ dự đoán số đạt 15/24 PASS, giữ 11 mẫu sau dedupe. Cấu hình 1.5B với prompt cũ đạt 4/24 trên cùng bài. Dữ liệu nộp nằm trong `data/calibration-1p5b-numeric/sft.jsonl`. Chi phí, các biến thể đã thử và giới hạn của phép đo được ghi trong `docs/expression-calibration.md`.
