# Tập đánh giá ViExam: cách làm sạch nhãn

456 câu Toán trắc nghiệm A–D (HF `anvo25/vmmu`, rev `9e2fce91`). ViExam chỉ cho ảnh và chữ cái đúng
(trong tên file, `key_X`); mọi thứ khác dưới đây do dự án thêm vào và ghi trong `data/eval/labels.jsonl`.

## Đáp án là giá trị

`gt_answer` là nội dung phương án đúng, chữ cái ở `gt_letter`, cùng dạng với dữ liệu train
(src/evaluation/dataset.py). Cần phương án A–D của mọi câu:

| nguồn phương án | số câu | ghi ở `meta.options_from` |
|---|---|---|
| VLM đọc 2 lần (1536px, 2048px), giữ khi khớp nhau (scripts/extract_options.py) | 432 | `vlm_two_readings` |
| đọc tay từ ảnh (hai lần đọc tự động không khớp) | 22 | `manual` |
| phương án là hình vẽ: đáp án vẫn là chữ cái | 2 | `options_are_figures` |

## Kiểm tra lại (2026-12-07)

Khi chấm lời giải (docs/reasoning_rubric.md), giám khảo đọc ảnh từng câu và báo những chỗ nhãn không khớp
đề. Sau đó:

1. **Phương án:** cả 432 câu đọc tự động được đối chiếu lại với ảnh. 6 câu sai (1,4%): 4 câu lệch/xoay chữ
   cái (0003, 0062, 0254, 0352), 1 câu thừa dấu đạo hàm (0263), 1 câu thiếu đơn vị (0113); thêm 0399 (font
   của đề in π thành "p"). Đã sửa theo ảnh, ghi ở `meta.options_fix`. Hai lần đọc "khớp nhau" không đủ để tin:
   lỗi lệch chữ cái lặp lại y hệt ở cả hai lần.
2. **Đáp án chính thức:** 15 câu giám khảo nghi sai được giải lại độc lập (chỉ từ ảnh, có kiểm tra số):
   - 11 câu đáp án chính thức sai, cả hai lần kiểm tra chỉ ra cùng một phương án khác → đã thay
     `gt_letter`, giữ đáp án gốc ở `meta.official_letter`, lời giải ở `meta.key_fix`:
     0005 (B→A), 0080 (C→D), 0144 (C→B), 0165 (A→D), 0166 (D→B), 0168 (D→A), 0170 (A→D), 0295 (C→B),
     0325 (C→B), 0362 (D→B), 0429 (A→B). Nhiều đáp án gốc là "giá trị kề bên": cực đại thay cho cực tiểu
     (0295), lượng nước tràn ra thay cho lượng còn lại (0362).
   - 3 câu không có phương án đúng hoặc không đủ dữ kiện (0114, 0169, 0296) → `meta.excluded`, không chấm.
     Accuracy tính trên 453 câu.
   - 1 câu đáp án gốc đúng (0427).

Số trước và sau khi sửa (base, v7, 1024px): 32.9% / 456 → 34.2% / 453.
