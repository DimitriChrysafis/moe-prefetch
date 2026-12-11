import pytest

from moe_prefetch.prompts import Prompt


class FakeTokenizer:
    def apply_chat_template(self, messages, tools=None, tokenize=True, **kwargs):
        return list(range(20))


PROMPT = Prompt("x", "code", ({"role": "user", "content": "hi"},))


def test_encode_truncates_to_last_tokens():
    assert PROMPT.encode(FakeTokenizer()) == list(range(20))
    assert PROMPT.encode(FakeTokenizer(), 5) == list(range(15, 20))
    assert PROMPT.encode(FakeTokenizer(), 99) == list(range(20))


def test_encode_zero_max_tokens():
    assert PROMPT.encode(FakeTokenizer(), 0) == []


def test_encode_negative_max_tokens():
    with pytest.raises(ValueError, match="max_tokens"):
        PROMPT.encode(FakeTokenizer(), -1)
