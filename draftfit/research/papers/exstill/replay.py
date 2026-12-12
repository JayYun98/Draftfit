"""Run the paired SmolLM2 CPU control with local snapshots and validation data."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .method import committed_lengths


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("draft", "target", "validation", "rows"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)

    p = args.draft
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)

    def load(x):
        if (
            AutoTokenizer.from_pretrained(x, local_files_only=True).get_vocab()
            != tok.get_vocab()
        ):
            raise ValueError("vocabulary mismatch")
        return AutoModelForCausalLM.from_pretrained(
            x, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
        ).eval()

    draft = load(p)
    target = load(args.target)
    eos = tok.eos_token_id
    if eos is None or any(
        m.generation_config.eos_token_id != eos for m in (draft, target)
    ):
        raise ValueError("expected the same single EOS token in both models")
    docs = pq.read_table(args.validation, columns=["text"], use_threads=False)[
        "text"
    ].to_pylist()
    rows = json.loads(args.rows.read_text())["draft_validation"][:32]
    if (
        len(rows) != 32
        or any(type(i) is not int or not 0 <= i < len(docs) for i in rows)
        or len(set(rows)) != 32
    ):
        raise ValueError("expected 32 distinct validation row indices")
    prefixes = torch.tensor(
        [tok.encode(docs[i].strip(), add_special_tokens=False)[:16] for i in rows]
    )
    if prefixes.shape != (32, 16) or prefixes.unique(dim=0).size(0) != 32:
        raise ValueError("expected 32 distinct 16-token prefixes")

    def roll(m, ids, n):
        return m.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            do_sample=False,
            max_new_tokens=n,
            pad_token_id=eos,
            use_cache=True,
        )[:, ids.size(1) :]

    def serial(prefix, answer):
        pos = 0
        lengths = []
        emitted = []
        while pos < len(answer):
            guesses = roll(
                draft,
                torch.cat((prefix, torch.tensor(answer[:pos], dtype=torch.long)))[None],
                6,
            )[0].tolist()
            old = pos
            for guess in guesses:
                if pos >= len(answer) or guess != answer[pos]:
                    break
                emitted.append(guess)
                pos += 1
            if pos < len(answer):
                emitted.append(answer[pos])
                pos += 1
            lengths.append(pos - old)
        if emitted != answer:
            raise ValueError("serial replay changed the answer")
        return lengths

    stats = {name: {k: [] for k in [1, 3, 6, 12, 15]} for name in ["draft", "repeat"]}
    for start in range(0, 32, 4):
        xs = prefixes[start : start + 4]
        ans = roll(target, xs, 32)
        full = torch.cat([xs, ans], 1)
        pred = draft(full[:, :-1], use_cache=False).logits[:, 15:].argmax(-1)
        for j, row in enumerate(ans.tolist()):
            y = row[: row.index(eos) + 1] if eos in row else row
            for mode, z in [
                ("draft", pred[j].tolist()),
                ("repeat", full[j, 15:-1].tolist()),
            ]:
                for k in stats[mode]:
                    lens = committed_lengths(y, z[: len(y)], k, eos_id=eos)
                    if sum(lens) != len(y) or min(lens) < 1 or max(lens) > k + 1:
                        raise ValueError("invalid pass lengths")
                    if start == 0 and mode == "draft" and k == 6:
                        if serial(xs[j], y) != lens:
                            raise ValueError("serial and cached passes differ")
                    stats[mode][k].append(lens)
        print("checked", start + 4)
    for name, by in stats.items():
        for k, ls in by.items():
            n = sum(map(sum, ls))
            attempts = sum(map(len, ls))
            print(name, k, n, attempts, n / attempts)


if __name__ == "__main__":
    main()
