"""Exercise cached text decoding in a running single-GPU loop server."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import ProxyHandler, Request, build_opener


def client(port, path, data=None, timeout=20):
    url = f"http://127.0.0.1:{port}/v1/{path}"
    body = json.dumps(data).encode() if data is not None else None
    request = Request(url, data=body, headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
        return json.load(response)


def smoke(port, name):
    model_ids = {item["id"] for item in client(port, "models")["data"]}
    if name not in model_ids:
        raise RuntimeError(f"Expected {name}, got {sorted(model_ids)}")
    prompts = (
        "Complete the sentence: There are seven days in a",
        (
            " blue red green yellow violet" * 45
            + "\nAnswer in one short sentence. What is twelve times seven?\nAnswer:"
        ),
    )

    def run(prompt):
        response = client(
            port,
            "completions",
            dict(model=name, prompt=prompt, temperature=0, max_tokens=16),
            timeout=75,
        )
        text = response["choices"][0]["text"]
        count = response["usage"]["completion_tokens"]
        if count < 1 or not text.strip():
            raise RuntimeError("The server returned no usable generated tokens")
        return {
            "text": text,
            "tokens": count,
            "prompt_tokens": response["usage"]["prompt_tokens"],
        }

    sequential = list(map(run, prompts))
    with ThreadPoolExecutor(max_workers=2) as pool:
        concurrent = list(pool.map(run, prompts))
    if (
        max(x["tokens"] for x in sequential) < 2
        or max(x["prompt_tokens"] for x in sequential) < 128
    ):
        raise RuntimeError(
            "The smoke did not exercise both decode and a multi-block prefill"
        )
    return {
        "served_model": name,
        "sequential": sequential,
        "concurrent": concurrent,
        "same_between_schedules": sequential == concurrent,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--passes", required=True, choices=(1, 2), type=int)
    args = parser.parse_args(argv)
    result = smoke(args.port, f"Looped-Qwen4-35B-A3B-FP8-T{args.passes}")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["same_between_schedules"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
