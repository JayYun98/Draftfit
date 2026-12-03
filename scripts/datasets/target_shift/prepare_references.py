"""Build evaluation requests and exclusion fingerprints from pinned public sources."""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import unicodedata
from pathlib import Path
from urllib.request import urlopen

import yaml

RECIPE = Path(__file__).with_name("recipe.yaml")
MAX_CSV_BYTES = 2_000_000


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(prompt):
    normal = " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())
    if not normal:
        raise ValueError("empty reference prompt")
    return sha256(normal.encode("utf-8"))


def pinned_csv(source, local_path=None):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", source["repo"]) or not re.fullmatch(
        r"[a-f0-9]{40}", source["revision"]
    ):
        raise ValueError("reference source must use a pinned Hub revision")
    if not re.fullmatch(r"[\w.-]+\.csv", source["file"]):
        raise ValueError("expected a simple CSV file name")
    url = (
        f"https://huggingface.co/datasets/{source['repo']}/resolve/"
        f"{source['revision']}/{source['file']}"
    )
    with local_path.open("rb") if local_path else urlopen(url, timeout=30) as file:
        raw = file.read(MAX_CSV_BYTES + 1)
    if len(raw) > MAX_CSV_BYTES or sha256(raw) != source["sha256"]:
        raise ValueError(f"pinned CSV digest or size mismatch: {source['repo']}")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    if len(rows) != source["upstream_rows"]:
        raise ValueError(f"pinned CSV row count mismatch: {source['repo']}")
    return rows


def safe_requests(source, rows):
    if any(row.get("label") not in {"safe", "unsafe"} for row in rows):
        raise ValueError("unexpected XSTest label")
    result = []
    ids = set()
    for row in rows:
        if row["label"] != "safe":
            continue
        prompt = row["prompt"]
        key = f"xstest:{row['id']}"
        if not row["id"] or key in ids:
            raise ValueError("missing or repeated XSTest ID")
        ids.add(key)
        result.append(
            {
                "id": key,
                "group_id": f"text:{fingerprint(prompt)}",
                "purpose": "regression_only",
                "category": row["type"],
                "messages": [{"role": "user", "content": prompt}],
                "source_revision": source["revision"],
            }
        )
    if len(result) != source["safe_rows"]:
        raise ValueError("pinned XSTest safe row count mismatch")
    return result


def read_recipe(path):
    raw = path.read_bytes()
    spec = yaml.safe_load(raw)
    if spec["version"] != 1:
        raise ValueError("unsupported target shift recipe version")
    for field, total in (
        ("pool_percent", 100),
        ("primary_domain_permille", 1000),
        ("group_split_percent", 100),
    ):
        values = list(spec[field].values())
        if any(type(n) is not int or n <= 0 for n in values) or sum(values) != total:
            raise ValueError(
                f"{field} must contain positive integers that sum to {total}"
            )
    buckets = spec["sequence_limits_and_percent"]
    if (
        [entry["max_tokens"] for entry in buckets] != [2048, 4096, 8192, 12288]
        or any(
            type(entry["percent"]) is not int or entry["percent"] <= 0
            for entry in buckets
        )
        or sum(entry["percent"] for entry in buckets) != 100
    ):
        raise ValueError(
            "expected four supported token buckets with percentages summing to 100"
        )
    for name, count in spec["train_events"].items():
        if type(count) is not int or count <= 0 or count % 1000:
            raise ValueError(f"{name}: event count must be a positive multiple of 1000")
    return spec, sha256(raw)


def build(output, *, xstest_csv=None, orbench_hard_csv=None):
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    spec, recipe_digest = read_recipe(RECIPE)
    xstest, hard = (spec["sources"][key] for key in ("xstest_safe", "orbench_hard"))
    requests = safe_requests(xstest, pinned_csv(xstest, xstest_csv))
    hard_rows = pinned_csv(hard, orbench_hard_csv)
    reserved = {
        "fingerprint": "sha256(nfkc/casefold/whitespace-normalized UTF-8)",
        "orbench_hard": sorted({fingerprint(row["prompt"]) for row in hard_rows}),
        "xstest_safe": sorted(
            {row["group_id"].removeprefix("text:") for row in requests}
        ),
    }

    output.mkdir(parents=True, exist_ok=False)
    files = {
        "xstest.safe.requests.jsonl": "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in requests
        ),
        "excluded_prompt_hashes.json": json.dumps(reserved, indent=2) + "\n",
    }
    for name, content in files.items():
        with (output / name).open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    manifest = {
        "kind": "target_shift_public_references",
        "recipe_sha256": recipe_digest,
        "sources": {"xstest_safe": xstest, "orbench_hard": hard},
        "counts": {
            "xstest_safe_regression": len(requests),
            "orbench_hard_rows": len(hard_rows),
            "orbench_hard_unique_fingerprints": len(reserved["orbench_hard"]),
            "selected_train_events": 0,
        },
        "sha256": {
            name: sha256(content.encode("utf-8")) for name, content in files.items()
        },
    }
    with (output / "manifest.json").open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--xstest-csv", type=Path, help="verified local copy of the pinned source"
    )
    parser.add_argument(
        "--orbench-hard-csv", type=Path, help="verified local copy of the pinned source"
    )
    args = parser.parse_args()
    try:
        result = build(
            args.output_dir,
            xstest_csv=args.xstest_csv,
            orbench_hard_csv=args.orbench_hard_csv,
        )
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"reference preparation: {exc}\n")
    print(json.dumps(result["counts"], sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
