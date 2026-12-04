import pytest

from mathsolver.services.streaming import SectionSplitter

RAW = "<problem>\nGiải $x < 3$\n</problem>\n<think>\nx<3 so...\n</think>\n1. Vì $x<3$...\n\\boxed{x<3}"


def _run(chunks):
    sp = SectionSplitter()
    out = []
    for c in chunks:
        out += sp.feed(c)
    out += sp.flush()
    merged = {}
    for sec, text in out:
        merged[sec] = merged.get(sec, "") + text
    return out, merged


@pytest.mark.parametrize("size", [1, 2, 3, 5, 8, 1000])
def test_any_chunking_gives_same_sections(size):
    _, merged = _run([RAW[i:i + size] for i in range(0, len(RAW), size)])
    assert merged["problem"] == "\nGiải $x < 3$\n"
    assert merged["think"] == "\nx<3 so...\n"
    assert merged["solution"] == "\n1. Vì $x<3$...\n\\boxed{x<3}"
    assert "between" not in merged  # whitespace between </problem> and <think> dropped
    assert all("<think>" not in t and "</problem>" not in t for t in merged.values())


def test_split_tag_held_back_until_decided():
    sp = SectionSplitter()
    assert sp.feed("<problem>abc</pro") == [("problem", "abc")]  # "</pro" held back
    assert sp.feed("blem><thi") == []
    assert sp.feed("nk>t") == [("think", "t")]


def test_truncated_tag_prefix_flushed_as_text():
    sp = SectionSplitter()
    sp.feed("<think>so x </thi")
    assert sp.flush() == [("think", "</thi")]


def test_no_tags_is_preamble():
    _, merged = _run(["plain answer \\boxed{1}"])
    assert merged == {"preamble": "plain answer \\boxed{1}"}
