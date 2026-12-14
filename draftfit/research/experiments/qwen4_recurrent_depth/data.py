"""Freeze the public pilot cohorts before training or generation."""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

SOURCES = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main"),
    "mbpp": (
        "google-research-datasets/mbpp",
        "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        "sanitized",
    ),
}


def save_json(path, rows):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _raw(source, name, split):
    _, revision, subset = SOURCES[name]
    path = source / name
    if (path / ".upstream-revision").read_text().strip() != revision:
        raise ValueError(f"Unexpected dataset revision: {name}")
    path = path / subset / f"{split}-00000-of-00001.parquet"
    for i, item in enumerate(pq.read_table(path).to_pylist()):
        if name == "gsm8k":
            reasoning, answer = item["answer"].rsplit("####", 1)
            answer = answer.strip().replace(",", "")
            prompt = item["question"] + "\nPut the final number in \\boxed{...}."
            completion = reasoning.strip() + "</think>\n\\boxed{" + answer + "}"
            yield dict(
                id=f"gsm8k/{split}/{i}",
                mode="think",
                prompt=prompt,
                completion=completion,
                answer=answer,
            )
        else:
            prompt = item["prompt"] + "\nReturn only the Python implementation."
            # A public example specifies the function signature. Grade on the other assertions.
            prompt += "\nExample: " + item["test_list"][0]
            yield dict(
                id=f"mbpp/{item['task_id']}",
                mode="direct",
                prompt=prompt,
                completion=item["code"].strip(),
                setup=item.get("test_setup_code") or "",
                tests=item["test_list"][1:],
            )


def _order(rows, purpose):
    return sorted(
        rows,
        key=lambda row: hashlib.sha256(
            f"qwen4-rd1/{purpose}/{row['id']}".encode()
        ).digest(),
    )


def encode(tokenizer, row):
    effort = "low" if row["mode"] == "think" else "off"
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=effort,
        enable_thinking=row["mode"] == "think",
    )
    tok = lambda text: tokenizer.encode(text, add_special_tokens=False)
    prefix = tok(rendered)
    suffix = tok(row["completion"] + "<|im_end|>")
    return dict(**row, prefix=prefix, seq=prefix + suffix)


def freeze(source, tokenizer):
    source = Path(source)
    think = [
        encode(tokenizer, row)
        for row in _order(_raw(source, "gsm8k", "train"), "training")
        if len(row["completion"]) <= 430
    ]
    direct = [
        encode(tokenizer, row)
        for row in _order(_raw(source, "mbpp", "train"), "training")
        if row["tests"]
    ]
    eligible = (
        lambda row: len(row["seq"]) <= 128
        and len(row["seq"]) - len(row["prefix"]) >= 12
    )
    think = list(filter(eligible, think))
    direct = list(filter(eligible, direct))
    gsm_test = _order(_raw(source, "gsm8k", "test"), "generation")[:16]
    code_test = [
        row
        for row in _order(_raw(source, "mbpp", "test"), "generation")
        if row["tests"]
    ][:16]
    splits = {
        "scaffold": think[:24],
        "retain_train": think[24:40],
        "direct_train": direct[:16],
        "think_eval": [encode(tokenizer, row) for row in gsm_test],
        "direct_eval": [encode(tokenizer, row) for row in code_test],
    }
    rows = [row for split in splits.values() for row in split]
    prompts = [" ".join(row["prompt"].split()) for row in rows]
    if [len(split) for split in splits.values()] != [24, 16, 16, 16, 16]:
        raise ValueError("Insufficient training or evaluation rows")
    if len({row["id"] for row in rows}) != len(rows) or len(set(prompts)) != len(rows):
        raise ValueError("Overlapping cohort IDs or prompts")
    return dict(sources=SOURCES, **splits)
