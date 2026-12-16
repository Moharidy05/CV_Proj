# author: ahmed | stage: part_d_b | model: resnet18_arcface_proto
import numpy as np
import torch
import torch.nn.functional as f

default_thr_grid = np.round(np.arange(-0.2, 0.995, 0.005), 3)


def _normalize(emb):
    return f.normalize(emb.float(), p=2, dim=1)


def episodic_accuracy(emb, labels, n_way=5, k_shot=5, q_query=10, n_episodes=600, seed=42):
    emb = _normalize(emb)
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)

    by_class = {
        c: np.flatnonzero(labels == c)
        for c in np.unique(labels)
        if np.sum(labels == c) >= k_shot + q_query
    }
    classes = np.array(sorted(by_class.keys()))
    if len(classes) < n_way:
        raise ValueError(f"need at least {n_way} classes with >= {k_shot + q_query} samples, got {len(classes)}")

    accs = np.empty(n_episodes, dtype=np.float64)
    for ep in range(n_episodes):
        chosen = rng.choice(classes, n_way, replace=False)
        sup_idx = []
        qry_idx = []
        for c in chosen:
            picks = rng.choice(by_class[c], k_shot + q_query, replace=False)
            sup_idx.append(picks[:k_shot])
            qry_idx.append(picks[k_shot:])

        protos = f.normalize(torch.stack([emb[s].mean(dim=0) for s in sup_idx]), p=2, dim=1)
        queries = emb[np.concatenate(qry_idx)]
        preds = (queries @ protos.t()).argmax(dim=1).numpy()
        truth = np.repeat(np.arange(n_way), q_query)
        accs[ep] = (preds == truth).mean()

    ci95 = float(1.96 * accs.std(ddof=1) / np.sqrt(n_episodes)) if n_episodes > 1 else 0.0
    return {
        "acc": float(accs.mean()),
        "ci95": ci95,
        "n_way": n_way,
        "k_shot": k_shot,
        "q_query": q_query,
        "episodes": n_episodes,
    }


def sample_open_set_episodes(emb, labels, n_candidates=5, n_episodes=2000, seed=42):
    emb = _normalize(emb)
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)

    by_class = {c: np.flatnonzero(labels == c) for c in np.unique(labels) if np.sum(labels == c) >= 2}
    classes = np.array(sorted(by_class.keys()))
    if len(classes) <= n_candidates:
        raise ValueError(f"need > {n_candidates} classes with >= 2 samples for open-set episodes")

    best_sim = np.empty(n_episodes, dtype=np.float64)
    best_idx = np.empty(n_episodes, dtype=np.int64)
    true_idx = np.empty(n_episodes, dtype=np.int64)

    for ep in range(n_episodes):
        is_match = (ep % 2) == 0
        anchor_cls = rng.choice(classes)
        other_pool = classes[classes != anchor_cls]
        other_cls = rng.choice(other_pool, n_candidates - 1 if is_match else n_candidates, replace=False)
        anchor_i, same_i = rng.choice(by_class[anchor_cls], 2, replace=False)
        cand_idx = [int(rng.choice(by_class[c])) for c in other_cls]

        if is_match:
            pos = int(rng.integers(n_candidates))
            cand_idx.insert(pos, int(same_i))
            true_idx[ep] = pos
        else:
            true_idx[ep] = -1

        sims = (emb[cand_idx] @ emb[anchor_i]).numpy()
        best_idx[ep] = int(sims.argmax())
        best_sim[ep] = float(sims.max())

    return {
        "best_sim": best_sim,
        "best_idx": best_idx,
        "true_idx": true_idx,
        "n_candidates": n_candidates,
        "episodes": n_episodes,
    }


def score_open_set(episodes, threshold):
    answer = episodes["best_sim"] >= threshold
    is_match = episodes["true_idx"] >= 0
    right = episodes["best_idx"] == episodes["true_idx"]

    tp = int((answer & is_match & right).sum())
    fp = int((answer & ~(is_match & right)).sum())
    tn = int((~answer & ~is_match).sum())
    n_match = int(is_match.sum())
    fn = n_match - tp

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / n_match if n_match else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / len(answer)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "closed_set_top1": float(right[is_match].mean()) if n_match else 0.0,
        "no_match_rate": float((~answer).mean()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def calibrate_no_match_threshold(episodes, grid=default_thr_grid):
    scored = [score_open_set(episodes, float(t)) for t in grid]
    best_acc = max(row["accuracy"] for row in scored)
    tied = np.array([row["threshold"] for row in scored if row["accuracy"] == best_acc])
    # center of the optimal accuracy plateau is least sensitive to unseen distribution shift
    best_thr = float(tied[np.argmin(np.abs(tied - np.median(tied)))])
    best_row = score_open_set(episodes, best_thr)
    return round(best_thr, 3), best_row


def build_val_prototype_predictions(emb, labels, idx_to_class, k_shot=5, seed=42):
    emb = _normalize(emb)
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)

    unique_classes = sorted(np.unique(labels).tolist())
    protos = []
    proto_classes = []
    query_indices = []

    for c in unique_classes:
        idxs = np.flatnonzero(labels == c)
        perm = rng.permutation(idxs)
        k = min(k_shot, max(1, len(perm) - 1))
        sup = perm[:k]
        qry = perm[k:] if len(perm) > k else perm
        protos.append(f.normalize(emb[sup].mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0))
        proto_classes.append(int(c))
        query_indices.extend(qry.tolist())

    proto_mat = torch.stack(protos)
    rows = []
    for idx in sorted(query_indices):
        sims = (proto_mat @ emb[idx]).numpy()
        best_pos = int(sims.argmax())
        pred_cls = proto_classes[best_pos]
        true_cls = int(labels[idx])
        rows.append({
            "val_index": int(idx),
            "true_label": idx_to_class[true_cls],
            "pred_label": idx_to_class[pred_cls],
            "confidence": round(float(sims[best_pos]), 6),
        })
    return rows
