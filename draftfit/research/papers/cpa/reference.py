"""Direct FP64 prefix scoring, independent of the author's tables and walk."""

import math

import torch


def direct(state, hidden, logits, anchor, embedding, *, forced=None, swap=None):
    # There are no ties at the cutoff or inside the retained set in this capture.
    order = logits[0].argsort(dim=-1, descending=True, stable=True)
    ids = order[:, :3]
    top = logits[0].gather(1, order[:, :4])
    if not (top[:, :-1] > top[:, 1:]).all():
        raise ValueError("Tied shortlist: this experiment requires unique ranks")
    weights = {k: v.double() for k, v in state.items()}

    def rms(x):
        return x / (x.square().mean() + 1e-6).sqrt()

    def project(name, x):
        return weights[name + ".weight"] @ x

    def token(idx):
        if swap is not None:
            idx = swap.get(int(idx), int(idx))
        return rms(embedding[idx].double())

    prefix = [int(anchor.item())]
    scores = []
    heads = weights["head_weights"]
    for i, candidates in enumerate(ids):
        context = rms(project("hidden_projection", rms(hidden[0, i].double())))
        previous = rms(project("predecessor_projection", token(prefix[-1])))
        row = []
        for idx in candidates:
            emb = token(idx)
            successor = project("successor_projection", emb)
            local = (context * previous).dot(successor) / math.sqrt(context.numel())
            query = rms(context + project("candidate_projection", emb))
            q, r = (
                project(n, query).reshape(len(heads), -1)
                for n in ("history_query", "history_readout")
            )
            num = torch.zeros_like(heads)
            den = torch.ones_like(heads)  # Null source.
            for pos, source in enumerate(prefix[:-1]):
                memory = rms(project("memory_projection", token(source)))
                key, value = (
                    project(n, memory).reshape_as(q)
                    for n in ("history_key", "history_value")
                )
                energy = (q * key).sum(1) / math.sqrt(q.shape[1])
                energy += weights["distance_bias"][:, i + 1 - pos]
                mass = (8 * (energy / 8).tanh()).exp()
                num += mass * (r * value).sum(1) / math.sqrt(q.shape[1])
                den += mass
            row.append(logits[0, i, idx].double() + local + heads.dot(num / den))
        scores.append(torch.stack(row))
        choice = scores[-1].argmax() if forced is None else forced[i]
        prefix.append(int(candidates[choice]))
    return ids[None], torch.tensor([prefix[1:]]), torch.stack(scores)[None]
