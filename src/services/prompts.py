"""Task 1.4: prompts that force the output format parsed by parser.py.

Format: <problem> transcription </problem> <think> reasoning </think> numbered steps, then
a final line with \\boxed{answer}. The <problem> transcription lets the error analysis
separate "misread the problem" from "read it right, solved it wrong" (decides whether OCR is
worth adding).

Language: the student-facing parts (<problem>, steps) follow the problem's language
(Vietnamese for our users); the hidden <think> scratchpad is English because the 3B base
model reasons noticeably worse in Vietnamese (see history below).
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

PROMPT_VERSION = "v7"

# History (10 synthetic samples, one greedy run each, scripts/check_format.py; outputs kept in
# outputs/format_check/<version>/):
# v1 English instructions with placeholder text: format 7/10; placeholders copied verbatim,
#    </think> forgotten, steps in English.
# v2 one worked Vietnamese example (few-shot): format 9/10, Vietnamese 8/10, but looped
#    on the limit problem while reasoning in Vietnamese.
# v3 <think> forced to English: format 10/10, loop fixed, but steps drifted to English (0/10).
# v4 (chosen) v3 + language reminder in the user turn: format 10/10, answers 10/10,
#    Vietnamese steps 9/10.
# v5 everything in Vietnamese incl. <think>: format 9/10, answers 8/10 (wrong integral, limit).
# v6 Vietnamese instructions, English <think>: format 9/10, answers 10/10, Vietnamese 7/10.
# v7 v4 + multiple-choice rule (box only the option letter). On 40 ViExam questions v4 boxed
#    the value instead of the letter 26/40 times ("(-1; -4)", "462\\pi"): accuracy 7.5%.
# Revisit after SFT, which trains the output language directly.
# The worked example is deliberately unlike data/samples to avoid leaking eval answers.
SYSTEM_PROMPT = r"""You are a careful math teacher. The user sends a photo of a math problem. Solve it.

Your reply has exactly 4 parts, in this order:
1. <problem>...</problem>: the problem copied from the image word for word, math in LaTeX. If there is a figure, also list what it shows (labels, lengths, angles).
2. <think>...</think>: your reasoning and a check of the result, ALWAYS in English. Always close it with </think>.
3. The solution as numbered steps (1., 2., 3., ...), written for a student, AFTER </think>.
4. A last line with only \boxed{final answer}: simplified, no units; several values separated by commas.

Multiple choice: if the problem lists options A, B, C, D, copy all options into <problem>, compare your result with each option in <think>, and the last line is ONLY the letter of the correct option, e.g. \boxed{B}. Never box the value itself.

Write parts 1 and 3 in the same language as the problem (only <think> is in English). Use every given value; never invent values.

Example of a complete reply for a Vietnamese problem:

<problem>
Một hình chữ nhật có chu vi $56$ cm, chiều dài hơn chiều rộng $6$ cm. Tính diện tích hình chữ nhật.
</problem>
<think>
Half the perimeter is 28. Let the width be a, so the length is a + 6 and 2a + 6 = 28, giving a = 11 and length 17. Area = 11 · 17 = 187. Check: 2(11 + 17) = 56, correct.
</think>
1. Nửa chu vi hình chữ nhật là $56 : 2 = 28$ (cm).
2. Chiều rộng là $(28 - 6) : 2 = 11$ (cm), chiều dài là $11 + 6 = 17$ (cm).
3. Diện tích hình chữ nhật là $11 \times 17 = 187$ (cm$^2$).
\boxed{187}"""

USER_INSTRUCTION = (
    "Solve the math problem in the image. Reminder: <think> in English; <problem> and the "
    "numbered steps in the language of the problem (Vietnamese problem -> "
    "các bước giải viết bằng tiếng Việt). If there are options A-D, box only the letter."
)

OCR_HINT_TEMPLATE = (
    "An OCR engine extracted these formulas from the image. They may contain errors; "
    "trust the image when they disagree:\n```json\n{hint}\n```"
)


def build_messages(
    image_data_url: str,
    ocr_latex: Sequence[str] | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, Any]]:
    """Chat messages for one problem. ocr_latex=None (or empty) -> no OCR hint (ablation baseline)."""
    content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": image_data_url}}]
    if ocr_latex:
        hint = json.dumps({"latex": list(ocr_latex)}, ensure_ascii=False, indent=2)
        content.append({"type": "text", "text": OCR_HINT_TEMPLATE.format(hint=hint)})
    content.append({"type": "text", "text": USER_INSTRUCTION})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]
