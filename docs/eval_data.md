# ViExam evaluation set: how the labels were cleaned

456 multiple-choice A–D math questions (HF `anvo25/vmmu`, rev `9e2fce91`). ViExam provides only the image and the
correct letter (in the file name, `key_X`); everything below was added by this project and is stored in
`data/eval/labels.jsonl`.

## Answers are values

`gt_answer` is the text of the correct option and the letter is in `gt_letter`, the same form as the training data
(src/evaluation/dataset.py). This needs the A–D options of every question:

| source of the options | questions | `meta.options_from` |
|---|---|---|
| read twice by the VLM (1536px, 2048px), kept when the readings agree (scripts/extract_options.py) | 432 | `vlm_two_readings` |
| read by hand from the image (the two automatic readings disagreed) | 22 | `manual` |
| options are drawings: the answer stays a letter | 2 | `options_are_figures` |

## Re-check (2026-12-07)

A manual review of every question against its image found label errors. Then:

1. **Options:** all 432 automatically read option sets were compared with the image again. 6 were wrong (1.4%):
   4 with shifted or rotated letters (0003, 0062, 0254, 0352), 1 with a stray derivative mark (0263), 1 missing a
   unit (0113); plus 0399, where the exam's font prints π as "p". Fixed from the image and noted in
   `meta.options_fix`. Two agreeing readings are not enough: the letter shift repeated identically in both.
2. **Official keys:** the 15 questions whose key looked wrong were solved again independently (from the image only,
   with numerical checks):
   - 11 official keys are wrong, and both checks name the same other option → `gt_letter` replaced, the original
     kept in `meta.official_letter`, the solution in `meta.key_fix`:
     0005 (B→A), 0080 (C→D), 0144 (C→B), 0165 (A→D), 0166 (D→B), 0168 (D→A), 0170 (A→D), 0295 (C→B),
     0325 (C→B), 0362 (D→B), 0429 (A→B). Many original keys are a "neighbouring" value: the maximum instead of
     the minimum (0295), the water that overflows instead of the water left (0362).
   - 3 questions have no correct option or cannot be decided from the data shown (0114, 0169, 0296) →
     `meta.excluded`, not scored. Accuracy is computed on 453 questions.
   - 1 official key is right (0427).

Before and after the fixes (base, v7, 1024px): 32.9% on 456 → 34.2% on 453.
