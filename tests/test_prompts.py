from services.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_messages

URL = "data:image/png;base64,AAAA"


def test_without_ocr_image_then_instruction():
    msgs = build_messages(URL)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT
    parts = msgs[1]["content"]
    assert parts[0] == {"type": "image_url", "image_url": {"url": URL}}
    assert len(parts) == 2 and "OCR" not in parts[1]["text"]


def test_empty_ocr_list_same_as_none():
    assert build_messages(URL, ocr_latex=[]) == build_messages(URL)


def test_ocr_hint_inserted_between_image_and_instruction():
    parts = build_messages(URL, ocr_latex=[r"\frac{x^2-4}{x-2}", "đề"])[1]["content"]
    assert len(parts) == 3
    hint = parts[1]["text"]
    assert "may contain errors" in hint
    assert r"\\frac{x^2-4}{x-2}" in hint  # JSON-escaped LaTeX
    assert "đề" in hint  # ensure_ascii=False keeps Vietnamese readable


def test_prompt_mentions_every_parsed_part():
    for tag in ("<problem>", "</problem>", "<think>", "</think>", r"\boxed{"):
        assert tag in SYSTEM_PROMPT
    assert PROMPT_VERSION == "v7"
    assert r"\boxed{B}" in SYSTEM_PROMPT  # multiple choice: letter only
