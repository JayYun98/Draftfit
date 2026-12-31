"""Score numeric answers and run MBPP assertions in an offline container."""

import argparse
import hashlib
import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path

ARMS = ("stock", "cold", "scaffold", "merge")
IMAGE = "loopedminicpm-lcb-judge:py312-np226"


def _json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _answer(text):
    return text.rsplit("</think>", 1)[-1].strip()


def math_pass(text, expected):
    boxes = re.findall(r"\\boxed\s*\{\s*([+-]?[\d,.]+(?:/\d+)?)\s*\}", _answer(text))
    try:
        return bool(boxes) and Fraction(boxes[-1].replace(",", "")) == Fraction(
            expected
        )
    except (ValueError, ZeroDivisionError):
        return False


def code_pass(source, row):
    if not row["tests"]:
        raise ValueError(f"No assertion withheld from the prompt for {row['id']}")
    marker = hashlib.sha256(row["id"].encode()).hexdigest()
    code = "import math\nsolution = {}\n"
    code += "\n".join(
        f"exec(compile({part!r}, '<mbpp>', 'exec'), solution)"
        for part in (row["setup"], source)
    )
    tests = "\n".join(row["tests"])
    code += f"\nexec(compile({tests!r}, '<mbpp assertions>', 'exec'), dict(solution, math=math))"
    code += f"\nprint({marker!r})\n"
    cmd = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "-i",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--pids-limit=32",
        "--cpus=1",
        "--memory=384m",
        "--tmpfs=/tmp:size=16m,mode=1777",
        IMAGE,
        "timeout",
        "-k",
        "1s",
        "4s",
        "python",
        "-I",
        "-B",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=code,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=15,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            "Judge container failed to return inside its outer deadline"
        ) from exc
    if proc.returncode == 125:
        raise RuntimeError(
            f"Docker could not start the judge: {proc.stderr.strip()[:300]}"
        )
    return proc.returncode == 0 and marker in proc.stdout.splitlines()


def _source(text):
    text = _answer(text)
    fences = re.findall(
        r"```(?:python|py)?[ \t]*\r?\n(.*?)(?:```|\Z)", text, re.DOTALL | re.IGNORECASE
    )
    return (fences[0] if fences else text).strip()


def score(out, references=False):
    data = json.loads((out / "cohort.json").read_text())
    if references:
        failed = [
            row["id"]
            for row in data["direct_eval"]
            if not code_pass(row["completion"], row)
        ]
        if failed:
            raise ValueError(f"Reference solutions failed: {failed}")
        print(f"All {len(data['direct_eval'])} reference solutions passed in Docker.")
        return
    by_arm, paired = {}, {}
    for mode in ("direct", "think"):
        rows = {row["id"]: row for row in data[f"{mode}_eval"]}
        for arm in ARMS:
            path = out / f"{arm}-{mode}.jsonl"
            if not path.exists():
                continue
            scores = {}
            for line in path.read_text().splitlines():
                trace = json.loads(line)
                key = trace["id"]
                if key not in rows or key in scores:
                    raise ValueError(f"Unexpected trace ID: {key}")
                row = rows[key]
                correct = (
                    code_pass(_source(trace["text"]), row)
                    if mode == "direct"
                    else math_pass(trace["text"], row["answer"])
                )
                scores[key] = dict(
                    correct=correct,
                    **{k: trace[k] for k in trace if k not in {"id", "text", "tokens"}},
                    tokens=len(trace["tokens"]),
                )
            if not scores:
                continue
            n = len(scores)
            count = sum(r["nll_tokens"] for r in scores.values())
            totals = {
                "scored": n,
                "expected": len(rows),
                "pass": sum(r["correct"] for r in scores.values()),
                "capped": sum(r["capped"] for r in scores.values()),
                "mean_tokens": sum(r["tokens"] for r in scores.values()) / n,
                "mean_seconds": sum(r["seconds"] for r in scores.values()) / n,
                "nll": sum(r["nll"] * r["nll_tokens"] for r in scores.values()) / count,
            }
            if mode == "think":
                for key in ("kl", "stop_kl"):
                    totals[key] = (
                        sum(r[key] * r["nll_tokens"] for r in scores.values()) / count
                    )
            by_arm.setdefault(mode, {})[arm] = totals
            _json(out / f"scores-{arm}-{mode}.json", scores)
            paired.setdefault(mode, {})[arm] = scores
    comparisons = {}
    for mode, arms in paired.items():
        for lhs, rhs in (
            ("merge", "stock"),
            ("merge", "scaffold"),
            ("scaffold", "cold"),
        ):
            if lhs not in arms or rhs not in arms:
                continue
            ids = arms[lhs].keys() & arms[rhs].keys()
            wins = sum(
                arms[lhs][key]["correct"] and not arms[rhs][key]["correct"]
                for key in ids
            )
            losses = sum(
                arms[rhs][key]["correct"] and not arms[lhs][key]["correct"]
                for key in ids
            )
            disc = wins + losses
            p = min(
                1.0,
                2
                * sum(math.comb(disc, i) for i in range(min(wins, losses) + 1))
                / 2**disc,
            )
            comparisons.setdefault(mode, {})[f"{lhs}_vs_{rhs}"] = dict(
                pairs=len(ids), wins=wins, losses=losses, exact_p=p
            )
    result = dict(metrics=by_arm, comparisons=comparisons)
    _json(out / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--references", action="store_true")
    args = parser.parse_args()
    score(args.out, args.references)
