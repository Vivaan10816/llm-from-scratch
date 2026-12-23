import json

import pytest

from src.tokenizer import (
    BPETokenizer,
    RegexBPETokenizer,
    get_stats,
    merge,
)

CORPUS = (
    "Artificial intelligence is transforming technology. "
    "Machine learning is a part of artificial intelligence. "
    "Deep learning is a part of machine learning. "
    "Language models learn representations of language. "
) * 10

EOT = "<|endoftext|>"


@pytest.fixture
def basic_tokenizer():
    tokenizer = BPETokenizer()
    tokenizer.train(CORPUS, vocab_size=300)
    return tokenizer


@pytest.fixture
def regex_tokenizer():
    tokenizer = RegexBPETokenizer()
    tokenizer.train(CORPUS, vocab_size=300)
    return tokenizer


def test_get_stats():
    assert get_stats([1, 2, 1, 2, 3]) == {
        (1, 2): 2,
        (2, 1): 1,
        (2, 3): 1,
    }


def test_get_stats_empty():
    assert get_stats([]) == {}


def test_get_stats_single_token():
    assert get_stats([1]) == {}


def test_get_stats_overlapping():
    assert get_stats([1, 1, 1]) == {(1, 1): 2}


def test_get_stats_accumulation():
    counts = {}

    get_stats([1, 2], counts)
    get_stats([1, 2, 3], counts)

    assert counts == {
        (1, 2): 2,
        (2, 3): 1,
    }


def test_merge():
    assert merge([1, 2, 3, 1, 2], (1, 2), 256) == [256, 3, 256]


def test_merge_overlapping():
    assert merge([1, 1, 1], (1, 1), 256) == [256, 1]


def test_merge_pair_absent():
    assert merge([1, 2, 3], (4, 5), 256) == [1, 2, 3]


def test_merge_empty():
    assert merge([], (1, 2), 256) == []


@pytest.mark.parametrize(
    "tokenizer_class",
    [BPETokenizer, RegexBPETokenizer],
)
def test_initial_vocabulary(tokenizer_class):
    tokenizer = tokenizer_class()

    assert len(tokenizer.vocab) == 256
    assert tokenizer.merges == {}

    for i in range(256):
        assert tokenizer.vocab[i] == bytes([i])


@pytest.mark.parametrize(
    "tokenizer_class",
    [BPETokenizer, RegexBPETokenizer],
)
def test_invalid_vocab_size(tokenizer_class):
    tokenizer = tokenizer_class()

    with pytest.raises(ValueError):
        tokenizer.train(CORPUS, vocab_size=255)


@pytest.mark.parametrize(
    "tokenizer_class",
    [BPETokenizer, RegexBPETokenizer],
)
def test_training_vocab_size(tokenizer_class):
    tokenizer = tokenizer_class()
    tokenizer.train(CORPUS, vocab_size=300)

    assert len(tokenizer.vocab) == 300
    assert len(tokenizer.merges) == 44


def test_basic_training_known_merges():
    tokenizer = BPETokenizer()
    tokenizer.train("ababab", vocab_size=259)

    assert tokenizer.merges == {
        (97, 98): 256,
        (256, 256): 257,
        (257, 256): 258,
    }

    assert tokenizer.vocab[256] == b"ab"
    assert tokenizer.vocab[257] == b"abab"
    assert tokenizer.vocab[258] == b"ababab"


@pytest.mark.parametrize(
    "tokenizer_class",
    [BPETokenizer, RegexBPETokenizer],
)
def test_training_empty_corpus(tokenizer_class):
    tokenizer = tokenizer_class()
    tokenizer.train("", vocab_size=300)

    assert len(tokenizer.vocab) == 256
    assert tokenizer.merges == {}


@pytest.mark.parametrize(
    "tokenizer_class",
    [BPETokenizer, RegexBPETokenizer],
)
def test_deterministic_training(tokenizer_class):
    first = tokenizer_class()
    second = tokenizer_class()

    first.train(CORPUS, vocab_size=300)
    second.train(CORPUS, vocab_size=300)

    assert first.merges == second.merges
    assert first.vocab == second.vocab


def test_encoding_merge_priority():
    tokenizer = BPETokenizer()

    tokenizer.merges = {
        (97, 98): 256,
        (256, 99): 257,
        (98, 99): 258,
    }

    assert tokenizer.encode("abc") == [257]


@pytest.mark.parametrize(
    "fixture_name",
    ["basic_tokenizer", "regex_tokenizer"],
)
@pytest.mark.parametrize(
    "text",
    [
        "Hello World!",
        "Machine learning",
        "नमस्ते दुनिया",
        "こんにちは世界",
        "你好世界",
        "Hello 😀",
        "Café",
        "Multiple   spaces",
        "Line one\nLine two",
        "\tHello\tWorld\n",
        "",
    ],
)
def test_round_trip(request, fixture_name, text):
    tokenizer = request.getfixturevalue(fixture_name)

    assert tokenizer.decode(tokenizer.encode(text)) == text


@pytest.mark.parametrize(
    "fixture_name",
    ["basic_tokenizer", "regex_tokenizer"],
)
def test_encoding_does_not_modify_state(request, fixture_name):
    tokenizer = request.getfixturevalue(fixture_name)

    original_merges = tokenizer.merges.copy()
    original_vocab = tokenizer.vocab.copy()

    tokenizer.encode("Previously unseen text.")

    assert tokenizer.merges == original_merges
    assert tokenizer.vocab == original_vocab


@pytest.mark.parametrize(
    "tokenizer_class",
    [BPETokenizer, RegexBPETokenizer],
)
def test_invalid_utf8(tokenizer_class):
    tokenizer = tokenizer_class()

    assert tokenizer.decode([255]) == "\ufffd"


def test_regex_pre_tokenization():
    tokenizer = RegexBPETokenizer()

    assert tokenizer.pre_tokenize("I'm studying AI in 2026!") == [
        "I",
        "'m",
        " studying",
        " AI",
        " in",
        " 2026",
        "!",
    ]


def test_regex_preserves_whitespace():
    tokenizer = RegexBPETokenizer()

    text = "Hello   world!\n\tAI  "

    chunks = tokenizer.pre_tokenize(text)

    assert "".join(chunks) == text


def test_regex_chunk_boundaries():
    tokenizer = RegexBPETokenizer()

    tokenizer.train("abc123", vocab_size=300)

    assert (99, 49) not in tokenizer.merges


def test_regex_encoding_respects_boundaries():
    tokenizer = RegexBPETokenizer()

    tokenizer.merges = {(97, 49): 256}

    assert tokenizer.encode("a1") == [97, 49]


def test_special_token_registration(regex_tokenizer):
    original_size = regex_tokenizer.vocab_size

    token_id = regex_tokenizer.register_special_token(EOT)

    assert token_id == original_size
    assert regex_tokenizer.vocab_size == original_size + 1


def test_duplicate_special_token(regex_tokenizer):
    first = regex_tokenizer.register_special_token(EOT)
    second = regex_tokenizer.register_special_token(EOT)

    assert first == second
    assert len(regex_tokenizer.special_tokens) == 1


def test_empty_special_token(regex_tokenizer):
    with pytest.raises(ValueError):
        regex_tokenizer.register_special_token("")


def test_multiple_special_tokens(regex_tokenizer):
    first = regex_tokenizer.register_special_token(EOT)

    second = regex_tokenizer.register_special_token("<|pad|>")

    assert second == first + 1


def test_special_token_encoding(regex_tokenizer):
    token_id = regex_tokenizer.register_special_token(EOT)

    assert regex_tokenizer.encode(EOT, allowed_special=True) == [token_id]


def test_special_token_disabled(regex_tokenizer):
    token_id = regex_tokenizer.register_special_token(EOT)

    ids = regex_tokenizer.encode(EOT, allowed_special=False)

    assert token_id not in ids
    assert regex_tokenizer.decode(ids) == EOT


def test_special_token_decoding(regex_tokenizer):
    token_id = regex_tokenizer.register_special_token(EOT)

    assert regex_tokenizer.decode([token_id]) == EOT


def test_mixed_special_tokens(regex_tokenizer):
    token_id = regex_tokenizer.register_special_token(EOT)

    text = f"Hello{EOT}World{EOT}"

    ids = regex_tokenizer.encode(text, allowed_special=True)

    assert ids.count(token_id) == 2
    assert regex_tokenizer.decode(ids) == text


def test_adjacent_special_tokens(regex_tokenizer):
    token_id = regex_tokenizer.register_special_token(EOT)

    assert regex_tokenizer.encode(
        EOT + EOT,
        allowed_special=True,
    ) == [token_id, token_id]


def test_overlapping_special_tokens(regex_tokenizer):
    regex_tokenizer.register_special_token("<end>")

    longer_id = regex_tokenizer.register_special_token("<end><end>")

    assert regex_tokenizer.encode(
        "<end><end>",
        allowed_special=True,
    ) == [longer_id]


def test_invalid_token_id(regex_tokenizer):
    with pytest.raises(ValueError):
        regex_tokenizer.decode([1000000])


@pytest.mark.parametrize(
    "fixture_name",
    ["basic_tokenizer", "regex_tokenizer"],
)
def test_save_load(request, fixture_name, tmp_path):
    tokenizer = request.getfixturevalue(fixture_name)

    path = tmp_path / "tokenizer.json"

    tokenizer.save(path)

    restored = type(tokenizer)()
    restored.load(path)

    assert restored.merges == tokenizer.merges
    assert restored.vocab == tokenizer.vocab

    text = "Machine learning and physics."

    assert restored.encode(text) == tokenizer.encode(text)


def test_save_load_regex_pattern(regex_tokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"

    regex_tokenizer.save(path)

    restored = RegexBPETokenizer()
    restored.load(path)

    assert restored.pattern == regex_tokenizer.pattern


def test_save_load_special_tokens(regex_tokenizer, tmp_path):
    regex_tokenizer.register_special_token(EOT)
    regex_tokenizer.register_special_token("<|pad|>")

    path = tmp_path / "tokenizer.json"

    regex_tokenizer.save(path)

    restored = RegexBPETokenizer()
    restored.load(path)

    assert restored.special_tokens == regex_tokenizer.special_tokens

    assert restored.vocab_size == regex_tokenizer.vocab_size

    text = f"Hello{EOT}"

    assert restored.encode(text, allowed_special=True) == regex_tokenizer.encode(
        text, allowed_special=True
    )


def test_backward_compatibility(regex_tokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"

    regex_tokenizer.save(path)

    data = json.loads(path.read_text())
    data.pop("special_tokens", None)

    path.write_text(json.dumps(data))

    restored = RegexBPETokenizer()
    restored.load(path)

    assert restored.special_tokens == {}
    assert restored.vocab == regex_tokenizer.vocab


def test_invalid_serialisation_version(regex_tokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"

    regex_tokenizer.save(path)

    data = json.loads(path.read_text())
    data["version"] = 999

    path.write_text(json.dumps(data))

    restored = RegexBPETokenizer()

    with pytest.raises(ValueError):
        restored.load(path)


def test_invalid_special_token_ids(regex_tokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"

    regex_tokenizer.save(path)

    data = json.loads(path.read_text())
    data["special_tokens"] = {EOT: 0}

    path.write_text(json.dumps(data))

    restored = RegexBPETokenizer()

    with pytest.raises(ValueError):
        restored.load(path)


@pytest.mark.parametrize(
    "tokenizer_class",
    [BPETokenizer, RegexBPETokenizer],
)
def test_retraining_resets_vocabulary(tokenizer_class):
    tokenizer = tokenizer_class()

    tokenizer.train(CORPUS, vocab_size=300)
    tokenizer.train("ab", vocab_size=257)

    assert len(tokenizer.vocab) == 257
    assert tokenizer.merges == {(97, 98): 256}


def test_retraining_resets_special_tokens(regex_tokenizer):
    regex_tokenizer.register_special_token(EOT)

    regex_tokenizer.train("ab", vocab_size=257)

    assert regex_tokenizer.special_tokens == {}
    assert regex_tokenizer.vocab_size == 257
