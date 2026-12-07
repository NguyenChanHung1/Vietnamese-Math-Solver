# Rubric: chấm lời giải (reasoning) trên ViExam

Accuracy chỉ nhìn đáp án trong `\boxed{}`. Trắc nghiệm A–D đoán bừa đã được 25%, nên cần chấm cả lời giải.
Giám khảo (Claude, đọc ảnh đề) chấm từng câu theo rubric này và ghi một dòng JSON, schema ở
`src/evaluation/judge.py` (`Verdict`).

## Cách chấm một câu

1. Tự đọc đề trong ảnh và tự giải trước khi đọc lời giải của model. Đáp án chính thức là `gt_answer`
   (nội dung phương án đúng) / `gt_letter`.
2. Đọc output của model: `<problem>` (model chép đề), `<think>`, các bước đánh số, `\boxed{}`.
3. Chấm theo các trường dưới đây **độc lập với việc đáp án đúng hay sai**: đáp án đúng không có nghĩa là lời
   giải đúng; ngược lại đáp án sai thì nhất định có chỗ sai (trừ khi đáp án chính thức sai hoặc bộ chấm tự động
   chấm nhầm, xem `answer_equivalent`, `gold_ok`).

## Các trường

| trường | giá trị | nghĩa |
|---|---|---|
| `transcription` | `faithful` | `<problem>` chép đúng mọi dữ kiện cần để giải (số, dấu, bảng, hình, phương án) |
| | `minor` | có sai/thiếu nhưng không ảnh hưởng tới lời giải |
| | `major` | sai/thiếu dữ kiện làm đổi bài toán (sai số, sai dấu trong bảng biến thiên, đọc sai đồ thị, thiếu phương án cần dùng) |
| | `missing` | không có `<problem>` |
| `reasoning` | `valid` | mọi bước đúng về toán và đủ lý lẽ để giám khảo chấm thi chấp nhận (sai ký hiệu nhỏ không tính); loại trừ phương án đúng cũng là hợp lệ |
| | `flawed` | có ít nhất một bước sai hoặc một kết luận không có căn cứ |
| | `absent` | không có lập luận thật sự: chỉ nêu đáp án, lặp vô hạn, bị cắt trước khi giải được gì |
| `first_error` | chuỗi / null | vị trí lỗi đầu tiên: `problem`, `think`, `step N`, `answer`; null khi `valid` |
| `error_type` | null hoặc một trong: | loại của lỗi đầu tiên (null khi `valid`) |
| | `misread` | đọc sai đề/hình/bảng (kể cả khi `<problem>` chép đúng nhưng lúc giải lại dùng sai) |
| | `concept` | hiểu sai khái niệm/định lý/công thức (vd. nhầm giá trị cực đại với điểm cực đại, nhầm f' với f) |
| | `calculation` | tính toán/biến đổi đại số sai |
| | `logic` | suy luận sai: kết luận không suy ra từ các bước trước, bỏ sót trường hợp, lập luận vòng |
| | `hallucination` | bịa dữ kiện không có trong đề (giá trị, giả thiết, hình) |
| | `incomplete` | dừng giữa chừng, lặp, bị cắt, không đi tới kết luận |
| | `answer_mismatch` | lập luận ra một kết quả nhưng đóng khung kết quả khác |
| `answer_supported` | bool | đáp án đóng khung có suy ra từ chính lời giải của model không (false nếu đoán, nếu khác kết luận, hoặc nếu không có đáp án) |
| `answer_equivalent` | bool | theo giám khảo, đáp án đóng khung có tương đương đáp án chính thức không (chữ cái được hiểu là nội dung phương án đó) |
| `gold_ok` | bool | giám khảo đồng ý với đáp án chính thức (false chỉ khi chắc chắn đề/đáp án lỗi; ghi lý do vào `note`) |
| `note` | chuỗi | ≤ 30 từ tiếng Việt: lỗi cụ thể là gì |

## Chỉ số suy ra (src/evaluation/judge.py)

- **reasoning-verified accuracy**: đúng đáp án (bộ chấm tự động) *và* `reasoning = valid`,
  `transcription ≠ major`, `answer_supported`.
- **lucky rate**: trong các câu đúng đáp án, tỉ lệ không qua được điều kiện trên (đúng nhờ đoán/may).
- **phân bố lỗi**: `error_type` của lỗi đầu tiên, `transcription`.
- **kiểm tra bộ chấm**: số câu `answer_equivalent` khác với kết quả bộ chấm tự động.

## Quy ước thêm

- Nhiều lỗi: `first_error`/`error_type` là lỗi **đầu tiên theo thứ tự đọc** (`<problem>` → `<think>` → các bước);
  lỗi quyết định khác ghi vào `note`.
- `<problem>` không bắt buộc chép hình; nhưng các số đọc từ hình/bảng mà lời giải cần (giá trị cực trị, dấu
  của y′, toạ độ) phải đúng, nếu không thì `transcription = major`. Không chép phương án A–D khi đề có phương án
  là `major` nếu lời giải cần đến chúng.
- `\boxed{C}` với nghĩa là hằng số c (không phải phương án C) vẫn được hiểu là phương án C, như bộ chấm tự động;
  ghi rõ trong `note`.

## Câu mẫu (đã chấm, dùng để thống nhất)

1. `viexam_Math_0001_test_001_question_9_page_1_key_D_vqa`: đúng đáp án D, nhưng `<problem>` chép dòng y′ thiếu
   và lệch cột (thật: + 0 − 0 + 0 −), `<think>` kết luận nghịch biến trên (0;2), đồng biến trên (2;+∞), đều sai.
   → `{"transcription": "major", "reasoning": "flawed", "first_error": "problem", "error_type": "misread",
   "answer_supported": true, "answer_equivalent": true, "gold_ok": true, "note": "Chép sai dòng dấu y′; kết luận
   (0;2) nghịch biến, (2;+∞) đồng biến là sai; D đúng nhờ khoảng (−∞;−2) không bị ảnh hưởng."}`
2. `viexam_Math_0017_test_004_question_19_page_3_key_C_vqa`: đúng (0;1). Dòng y′ chép thành rác nhưng dòng y
   đúng nên đủ dữ kiện; lập luận "cực tiểu là điểm hàm số đạt giá trị nhỏ nhất" là sai khái niệm (hàm → −∞).
   → `{"transcription": "minor", "reasoning": "flawed", "first_error": "think", "error_type": "concept",
   "answer_supported": true, "answer_equivalent": true, "gold_ok": true, "note": "Nhầm điểm cực tiểu với điểm
   giá trị nhỏ nhất; không xét đổi dấu y′; các bước 1–3 không có nội dung."}`
3. `viexam_Math_0033_test_006_question_27_page_4_key_B_vqa`: đáp án −1 (đọc từ đồ thị). Không chép phương án
   và số trên đồ thị; dừng ở "giá trị cực đại là c", biến đổi bình phương sai, đóng khung `C` (ý là hằng số c).
   → `{"transcription": "major", "reasoning": "flawed", "first_error": "think", "error_type": "calculation",
   "answer_supported": false, "answer_equivalent": false, "gold_ok": true, "note": "Không đọc c = −1 từ đồ thị;
   biến đổi bình phương sai; boxed C là hằng số c, bị hiểu thành phương án C = −3; các bước lặp."}`
