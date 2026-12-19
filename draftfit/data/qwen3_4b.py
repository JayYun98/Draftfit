"""Pinned teacher and tokenizer identity for Qwen3-4B DSpark replay."""

TARGET = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
NATIVE_LIMIT = 4096


def target_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TARGET, revision=REVISION)
