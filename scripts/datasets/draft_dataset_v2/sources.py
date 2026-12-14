"""Read pinned source rows and normalize the input for one generation event."""

import hashlib
import json
import random
import re
import unicodedata
from dataclasses import dataclass
from urllib.request import urlopen


def json_text(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(value):
    return hashlib.sha256(json_text(value).encode()).hexdigest()


def text_key(text):
    return digest(" ".join(unicodedata.normalize("NFKC", text).casefold().split()))


def source_group_key(row_id):
    pool, _, ident = row_id.partition(":")
    if not pool or not ident:
        raise ValueError("expected a source row ID with pool and original ID")
    family = "nemotron" if pool.startswith("nemotron_") else pool
    return f"source:{family}:{ident}"


def string(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing_text")
    return value


def array(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list):
        raise ValueError("expected_array")
    return value


def lines(handle):
    for offset, line in enumerate(handle):
        if line.strip():
            yield offset, json.loads(line)


def read_source(pool, spec, *, raw_dir, limit, shards, seed):
    if raw_dir is not None:
        with (raw_dir / f"{pool}.jsonl").open(encoding="utf-8") as handle:
            for count, (offset, row) in enumerate(lines(handle), 1):
                yield f"{pool}.jsonl:{offset + 1}", row
                if count == limit:
                    break
        return
    base = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/"
    if path := spec.get("jsonl"):
        with urlopen(base + path, timeout=60) as handle:
            for count, (offset, row) in enumerate(lines(handle), 1):
                yield f"{path}:{offset + 1}", row
                if count == limit:
                    break
        return
    import aiohttp
    import fsspec
    import pyarrow.parquet as pq

    total = spec["parquet_shards"]
    width = min(shards, total, limit)
    rng = random.Random(digest([seed, pool]))
    indices = [
        rng.randrange(i * total // width, (i + 1) * total // width)
        for i in range(width)
    ]
    for i, index in enumerate(indices):
        path = f"{spec['split']}-{index:05d}-of-{total:05d}.parquet"
        path = "data/" + path
        timeout = aiohttp.ClientTimeout(total=60)
        with fsspec.open(
            base + path, "rb", block_size=2**20, client_kwargs={"timeout": timeout}
        ) as handle:
            parquet = pq.ParquetFile(handle)
            quota = limit // width + (i < limit % width)
            groups = list(range(parquet.num_row_groups))
            rng.shuffle(groups)
            remaining = quota
            for group in groups:
                offset = 0
                for batch in parquet.iter_batches(
                    batch_size=min(remaining, 64),
                    columns=spec["columns"],
                    row_groups=[group],
                ):
                    for row in batch.to_pylist()[:remaining]:
                        yield f"{path}:group-{group}:row-{offset}", row
                        offset += 1
                        remaining -= 1
                    if not remaining:
                        break
                if not remaining:
                    break


_ROLES = {"human": "user", "gpt": "assistant", "function": "tool"}


def content_value(value, role, allow_empty):
    if isinstance(value, list) and role in {"user", "tool"}:
        if any(
            not isinstance(item, dict) or item.get("type") != "text" for item in value
        ):
            raise ValueError("non_text_content")
        value = "\n".join(string(item["text"]) for item in value)
    if isinstance(value, dict) and role == "tool":
        return json_text(value)
    if allow_empty or role in {"system", "developer", "tool"}:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
    return string(value)


def function_calls(value):
    calls = []
    for call in array(value):
        if call.get("type", "function") != "function":
            raise ValueError("non_function_call")
        name = string(call["function"]["name"])
        arguments = call["function"]["arguments"]
        if isinstance(arguments, dict):
            arguments = json_text(arguments)
        if not isinstance(json.loads(string(arguments)), dict):
            raise ValueError("invalid_call_arguments")
        calls.append(
            {
                "type": "function",
                "id": string(call["id"]),
                "function": {"name": name, "arguments": arguments},
            }
        )
    return calls


def tools_by_name(tools):
    result = {}
    for tool in tools:
        if tool.get("type") != "function":
            raise ValueError("non_function_tool")
        function = tool["function"]
        name = string(function["name"])
        if name in result:
            raise ValueError("duplicate_tool_schema")
        if not isinstance(function.get("parameters"), dict):
            raise ValueError("missing_tool_parameters")
        result[name] = tool
    return result


def trajectory(value):
    output = []
    seen = set()
    pending = set()
    for raw in array(value):
        role = raw.get("role", raw.get("from"))
        role = _ROLES.get(role, role)
        previous = output[-1]["role"] if output else None
        calls = function_calls(raw["tool_calls"]) if raw.get("tool_calls") else []
        reason = raw.get("reasoning_content")
        if role == "assistant" and not reason:
            reason = raw.get("thought")
        message = {
            "role": role,
            "content": content_value(
                raw.get("content", raw.get("value")),
                role,
                role == "assistant" and bool(calls or reason),
            ),
        }
        if role in {"system", "developer"}:
            valid = previous in {None, "system", "developer"} and not calls
        elif role == "user":
            valid = (
                previous in {None, "system", "developer", "assistant", "tool"}
                and not pending
                and not calls
            )
        elif role == "assistant":
            valid = previous in {"user", "tool"} and not pending
            if calls:
                pending = {call["id"] for call in calls}
                if len(pending) != len(calls) or seen & pending:
                    raise ValueError("duplicate_call_id")
                seen.update(pending)
                message["tool_calls"] = calls
            if reason:
                message["reasoning_content"] = string(reason)
        elif role == "tool":
            valid = previous in {"assistant", "tool"} and not calls
            call_id = raw.get("tool_call_id")
            if ids := raw.get("tool_call_ids"):
                if len(ids) != 1 or call_id not in (None, ids[0]):
                    raise ValueError("ambiguous_tool_result")
                call_id = ids[0]
            if not call_id and len(pending) == 1:
                call_id = next(iter(pending))
            if call_id not in pending:
                raise ValueError("unmatched_tool_result")
            pending.remove(call_id)
            message["tool_call_id"] = call_id
        else:
            raise ValueError("unsupported_role")
        if not valid:
            raise ValueError("invalid_role_order")
        if raw.get("name"):
            message["name"] = string(raw["name"])
        output.append(message)
    if not output or not any(m["role"] == "user" for m in output):
        raise ValueError("missing_user")
    return output


@dataclass
class Task:
    row_id: str
    pool: str
    locator: str
    domain: str | None
    label: str
    aliases: tuple[str, ...]
    messages: list[dict]
    tools: list[dict]
    single_event: bool = False
    clue_docs: tuple[tuple[str, str], ...] = ()
    extra_docs: tuple[tuple[str, str], ...] = ()
    source_tag: str | None = None
    observation_user_positions: tuple[int, ...] = ()


_CODE = re.compile(
    r"(?i)\b(?:write python code|implement (?:a |the )?function|javascript|pandas|code snippet|SQL query|source code)\b"
)
_MATH = re.compile(
    r"(?i)\b(?:solve (?:the following |this )?(?:math|equation)|calculate the probability|polynomial|factorial)\b|\\(?:boxed|frac)\b"
)


def perfectblend_domain(source, prompt):
    code, math = bool(_CODE.search(prompt)), bool(_MATH.search(prompt))
    if code and math:
        return None
    if code or math:
        return "code_repo" if code else "math_science"
    if source in {"meta-math/metamathqa", "huggingfaceh4/orca-math-word-problems-200k"}:
        return "math_science"
    if source == "theblackcat102/evol-codealpaca-v1":
        return "code_repo"
    if any(
        hint in source for hint in ("ultrachat", "ultrafeedback", "autoif", "lmsys")
    ):
        return "general"
    return None


def user_text(question):
    return [{"role": "user", "content": string(question)}]


def document(entry):
    return string(entry["id"]), string(entry["content"])


def doc_keys(entry):
    return ("document:id:" + entry[0], "document:text:" + text_key(entry[1]))


def document_prompt(question, docs):
    body = "\n\n".join(f"[Source {i}]\n{doc}" for i, doc in enumerate(docs, 1))
    return (
        "Answer the question using the supplied sources.\n\n"
        + body
        + "\n\nQuestion: "
        + question
    )


def adapt(pool, locator, row, labels, swe_tools, char_budget):
    tools, aliases = [], []
    clue_docs, extra_docs = (), ()
    observation_user_positions = ()
    source_tag = row.get("source")
    label, single_event = "source_domain", False
    if pool == "opencode":
        messages, ident, domain = (
            user_text(row["input"]),
            string(row["id"]),
            "code_repo",
        )
        single_event = True
    elif pool == "openthoughts":
        if row["domain"].casefold() not in {"math", "science"}:
            raise ValueError("outside_reasoning_domain")
        question = next(
            m.get("content", m.get("value"))
            for m in array(row["conversations"])
            if m.get("role", m.get("from")) in {"human", "user"}
        )
        messages, ident, domain = (
            user_text(question),
            text_key(question),
            "math_science",
        )
        single_event = True
    elif pool == "perfectblend":
        messages = trajectory(row["conversations"])
        question = next(m["content"] for m in messages if m["role"] == "user")
        ident = digest([source_tag, messages])
        domain = perfectblend_domain(string(source_tag).casefold(), question)
        label = "provisional"
    elif pool.startswith("nemotron_"):
        ident = string(row["uuid"])
        messages = trajectory(row["messages"])
        tools = array(row["tools"])
        domain = "tool_agent"
    elif pool == "swe_smith":
        ident = string(row["traj_id"])
        aliases.append("swe_smith:instance:" + string(row["instance_id"]))
        raw_messages = array(row["messages"])
        messages = trajectory(raw_messages)
        first_user = next(
            i for i, message in enumerate(messages) if message["role"] == "user"
        )
        # The first observation contains the issue. Later user observations can be
        # repeated environment output. Older exports only retain the rendered text.
        observation_user_positions = tuple(
            i
            for i, raw in enumerate(raw_messages)
            if i > first_user
            and messages[i]["role"] == "user"
            and (
                raw.get("message_type") == "observation"
                or messages[i]["content"]
                .lstrip()
                .casefold()
                .startswith(
                    (
                        "observation:",
                        "your command ran successfully and did not produce any output.",
                    )
                )
            )
        )
        tools, domain = swe_tools, "code_repo"
    elif pool == "longmit":
        question = string(row["question"])
        messages = user_text(question)
        clue_docs = tuple(document(entry) for entry in array(row["clue_docs"]))
        if not clue_docs:
            raise ValueError("missing_evidence")
        clues = set(clue_docs)
        docs = sorted(
            {document(entry) for entry in array(row["all_docs"])} - clues,
            key=lambda x: digest(x[0]),
        )
        extra_docs_list = []
        retained_chars = 0
        for entry in docs:
            if len(entry[1]) > char_budget:
                continue
            extra_docs_list.append(entry)
            retained_chars += len(entry[1])
            if retained_chars >= 3 * char_budget:
                break
        extra_docs = tuple(extra_docs_list)
        aliases.extend(key for entry in clue_docs for key in doc_keys(entry))
        ident = digest([question, [entry[0] for entry in clue_docs]])
        domain, single_event = "document", True
        source_tag = row.get("language")
    elif pool == "longcite":
        prompt = string(row["prompt"])
        if prompt.count("[Document Start]") != 1 or prompt.count("[Document End]") != 1:
            raise ValueError("missing_document_boundary")
        _, _, body = prompt.partition("[Document Start]")
        body, _, question = body.partition("[Document End]")
        body = string(re.sub(r"<C[0-9]+>", "\n", body)).strip()
        question = string(question).strip()
        messages = user_text(document_prompt(question, [body]))
        aliases += ["document:text:" + text_key(body), "prompt:" + text_key(question)]
        ident, domain, single_event = digest([body, question]), "document", True
    else:
        raise ValueError("unknown_pool")
    row_id = f"{pool}:{ident}"
    if row_id in labels:
        domain, label = labels[row_id], "reviewed"
    aliases.append(source_group_key(row_id))
    aliases.extend(
        "prompt:" + text_key(message["content"])
        for i, message in enumerate(messages)
        if message["role"] == "user" and i not in observation_user_positions
    )
    if tools:
        tools_by_name(tools)
    return Task(
        row_id,
        pool,
        locator,
        domain,
        label,
        tuple(sorted(set(aliases))),
        messages,
        tools,
        single_event,
        clue_docs,
        extra_docs,
        source_tag,
        observation_user_positions,
    )
