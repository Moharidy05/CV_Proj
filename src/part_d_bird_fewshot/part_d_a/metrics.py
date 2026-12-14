"""Few-shot and open-set ("no match") metrics, computed on precomputed unit-length embeddings.

Episodic accuracy (N-way K-shot): pick N species, K support + Q query images each; the
prototype of a species is the re-normalised mean of its support embeddings; a query is
assigned to the prototype with the highest cosine similarity. Reported: mean accuracy over
episodes and its 95% confidence interval (1.96 * std / sqrt(episodes)).

Open-set anchor episodes (mirrors the Individual Test Script): one anchor image and
N candidate images of N different species, one image each.
  * match episode      the anchor's species is among the candidates (a different image)
  * non-match episode  it is not
Decision for threshold t: answer the most similar candidate if its cosine similarity >= t,
otherwise "no match". A match answer counts as correct only if it names the right candidate.
  TP = correct match answer, FP = any wrong match answer, FN = match episode not answered
  correctly, TN = non-match episode answered "no match".
  precision = TP / (TP + FP), recall = TP / match episodes, accuracy = (TP + TN) / episodes.
Episodes are balanced (half match, half non-match), so accuracy is also balanced accuracy.
"""
import numpy as np
import torch
import torch.nn.functional as F

THR_GRID = np.round(np.arange(0.0, 1.0001, 0.005), 3)  # ReLU features -> cosine in [0, 1]


def _norm(emb):
    return F.normalize(emb.float(), dim=1)


def episodic_accuracy(emb, labels, n_way, k_shot, q_query=15, n_episodes=600, seed=0):
    emb, labels = _norm(emb), np.asarray(labels)
    rng = np.random.default_rng(seed)
    by_class = {c: np.flatnonzero(labels == c) for c in np.unique(labels)}
    classes = np.array(sorted(by_class))
    accs = np.empty(n_episodes)
    for e in range(n_episodes):
        cls = rng.choice(classes, n_way, replace=False)
        sup, qry = [], []
        for c in cls:
            p = rng.choice(by_class[c], k_shot + q_query, replace=False)
            sup.append(p[:k_shot])
            qry.append(p[k_shot:])
        protos = F.normalize(torch.stack([emb[s].mean(0) for s in sup]), dim=1)
        q = emb[np.concatenate(qry)]
        pred = (q @ protos.t()).argmax(1).numpy()
        truth = np.repeat(np.arange(n_way), q_query)
        accs[e] = (pred == truth).mean()
    return {"acc": float(accs.mean()), "ci95": float(1.96 * accs.std(ddof=1) / np.sqrt(n_episodes)),
            "n_way": n_way, "k_shot": k_shot, "q_query": q_query, "episodes": n_episodes, "seed": seed}


def anchor_episodes(emb, labels, n_candidates=5, n_episodes=2000, seed=0):
    """Balanced open-set episodes. Returns arrays: best_sim, best_idx, true_idx (-1 = no match)."""
    emb, labels = _norm(emb), np.asarray(labels)
    rng = np.random.default_rng(seed)
    by_class = {c: np.flatnonzero(labels == c) for c in np.unique(labels)}
    classes = np.array(sorted(by_class))
    best_sim, best_idx, true_idx = np.empty(n_episodes), np.empty(n_episodes, int), np.empty(n_episodes, int)
    for e in range(n_episodes):
        match = e % 2 == 0
        anchor_cls = rng.choice(classes)
        others = rng.choice(classes[classes != anchor_cls], n_candidates - 1 if match else n_candidates, replace=False)
        a_img, same_img = rng.choice(by_class[anchor_cls], 2, replace=False)
        cand = [rng.choice(by_class[c]) for c in others]
        if match:
            pos = int(rng.integers(n_candidates))
            cand.insert(pos, same_img)
        sims = (emb[cand] @ emb[a_img]).numpy()
        best_idx[e] = int(sims.argmax())
        best_sim[e] = float(sims.max())
        true_idx[e] = pos if match else -1
    return {"best_sim": best_sim, "best_idx": best_idx, "true_idx": true_idx,
            "n_candidates": n_candidates, "episodes": n_episodes, "seed": seed}


def open_set_scores(ep, thr):
    answer = ep["best_sim"] >= thr
    is_match = ep["true_idx"] >= 0
    right = ep["best_idx"] == ep["true_idx"]
    tp = int((answer & is_match & right).sum())
    fp = int((answer & ~(is_match & right)).sum())
    tn = int((~answer & ~is_match).sum())
    n_match = int(is_match.sum())
    fn = n_match - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n_match if n_match else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"thr": float(thr), "accuracy": (tp + tn) / len(answer), "precision": precision, "recall": recall,
            "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "closed_set_top1": float(right[is_match].mean()) if n_match else 0.0,
            "no_match_rate": float((~answer).mean())}


def calibrate_threshold(ep, grid=THR_GRID):
    """Threshold with the highest accuracy on balanced episodes. Ties -> the tied value closest
    to the median of all tied values (the middle of the best plateau, least sensitive to drift)."""
    rows = [open_set_scores(ep, t) for t in grid]
    best = max(r["accuracy"] for r in rows)
    tied = np.array([r["thr"] for r in rows if r["accuracy"] == best])
    thr = tied[np.argmin(np.abs(tied - np.median(tied)))]
    return round(float(thr), 3), rows
