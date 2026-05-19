import string
import numpy as np
from collections import defaultdict
import torch
from transformers import pipeline
import bert_score as bs


def _normalize(text: str) -> str:
    """Lowercase, strip punctuation and extra whitespace."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())

def exact_match(predictions: list[str], references: list[str]) -> float:
    """Fraction of predictions that exactly match the reference after normalization."""
    assert len(predictions) == len(references)
    hits = sum(_normalize(p) == _normalize(r) for p, r in zip(predictions, references))
    return round(hits / max(len(predictions), 1), 4)

def _token_f1_single(pred: str, gold: str) -> float:
    pred_toks = _normalize(pred).split()
    gold_toks = _normalize(gold).split()
    common    = set(pred_toks) & set(gold_toks)
    if not common:
        return 0.0
    p = len(common) / len(pred_toks) if pred_toks else 0.0
    r = len(common) / len(gold_toks) if gold_toks else 0.0
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def token_f1(predictions: list[str], references: list[str]) -> float:
    """Mean token-level F1 across all examples"""
    assert len(predictions) == len(references)
    scores = [_token_f1_single(p, r) for p, r in zip(predictions, references)]
    return round(float(np.mean(scores)), 4)

def subspan_match(predictions: list[str], references: list[str]) -> float:
    """Fraction where gold is a substring of prediction or vice versa"""
    assert len(predictions) == len(references)
    hits = sum(
        _normalize(r) in _normalize(p) or _normalize(p) in _normalize(r)
        for p, r in zip(predictions, references)
    )
    return round(hits / max(len(predictions), 1), 4)

def rouge_l(predictions: list[str], references: list[str]) -> float:
    try:
        from rouge_score import rouge_scorer as rs
        scorer = rs.RougeScorer(["rougeL"], use_stemmer=True)
        scores = [scorer.score(r, p)["rougeL"].fmeasure
                  for p, r in zip(predictions, references)]
        return round(float(np.mean(scores)), 4)
    except ImportError:
        print("rouge_score not installed")
        return -1.0

def bert_score(predictions: list[str], references: list[str]) -> float:
    try:
        batch_size = 64
        all_f = []
        for i in range(0, len(predictions), batch_size):
            pred_batch = predictions[i:i + batch_size]
            ref_batch = references[i:i + batch_size]
            _, _, F = bs.score(pred_batch, ref_batch, lang="en",
                               model_type="bert-base-uncased",
                               verbose=False, rescale_with_baseline=False)
            all_f.extend(F.tolist())
        return round(float(sum(all_f) / len(all_f)), 4)
    except Exception as e:
        print(f"BERTScore failed: {e}")
        return -1.0

_nli_pipe = None

def faithfulness_nli(predictions: list[str], contexts: list[str]) -> float:
    """Fraction of predictions that are entailed by their source context."""
    global _nli_pipe
    try:
        if _nli_pipe is None:
            device = 0 if torch.cuda.is_available() else -1
            _nli_pipe = pipeline(
                "text-classification",
                model="typeform/distilbert-base-uncased-mnli",
                device=device,
                truncation=True,
            )

        entailed = 0
        for pred, ctx in zip(predictions, contexts):
            if not pred.strip() or not ctx.strip():
                continue
            premise    = ctx[:400]
            hypothesis = pred[:200]
            result     = _nli_pipe(f"{premise} [SEP] {hypothesis}",
                                   top_k=1, truncation=True)[0]
            if "entail" in result["label"].lower():
                entailed += 1

        return round(entailed / max(len(predictions), 1), 4)

    except ImportError:
        print("transformers not installed")
        return -1.0
    except Exception as e:
        print({e})
        return -1.0

def bias_check(predictions: list[str], references: list[str],
               groups: list[str]) -> dict[str, float]:
    """Compute token-F1 per demographic group"""
    assert len(predictions) == len(references) == len(groups)
    group_scores: dict[str, list[float]] = defaultdict(list)
    for p, r, g in zip(predictions, references, groups):
        group_scores[g].append(_token_f1_single(p, r))
    return {k: round(float(np.mean(v)), 4) for k, v in sorted(group_scores.items())}

def evaluate_all(
    predictions: list[str],
    references:  list[str],
    contexts:    list[str] | None = None,
    groups:      list[str] | None = None,
    label:       str = "",
) -> dict:
    """
    Run all metrics and return a flat results dict.

    Args:
        predictions: model outputs
        references:  gold answers
        contexts:    source passages (required for faithfulness NLI)
        groups:      demographic/type labels per example (required for bias check)
        label:       descriptive label for logging
    """
    assert len(predictions) == len(references), \
        f"Length mismatch: {len(predictions)} predictions vs {len(references)} references"

    print(f"\nEvaluating '{label}' — {len(predictions)} examples …")

    results = {
        "n":             len(predictions),
        "exact_match":   exact_match(predictions, references),
        "token_f1":      token_f1(predictions, references),
        "subspan_match": subspan_match(predictions, references),
        "rouge_l":       rouge_l(predictions, references),
    }


    results["bert_score"] = bert_score(predictions, references)

    if contexts and len(contexts) == len(predictions):
        results["faithfulness_nli"] = faithfulness_nli(predictions, contexts)
    else:
        print("No contexts provided.")

    if groups and len(groups) == len(predictions):
        results["bias_by_group"] = bias_check(predictions, references, groups)
    else:
        print("No group labels provided.")
        print(f"  {'metric':<22} {'score'}")
        print(f"  {'-' * 32}")

    for k, v in results.items():
        if k not in ("n", "bias_by_group"):
            status = "N/A" if v == -1.0 else f"{v:.3f}"
    if "bias_by_group" in results:
        for grp, score in results["bias_by_group"].items():
            print(f"{grp:<18} {score:.3f}")

    return results

if __name__ == "__main__":
    preds  = ["mitochondria play a role", "yes they do", "no evidence found"]
    refs   = ["mitochondria play a critical role", "yes", "no"]
    ctxs   = ["mitochondria are involved in PCD in lace plants",
               "the answer is yes based on the evidence",
               "no studies found supporting this"]
    groups = ["yes", "yes", "no"]

    results = evaluate_all(preds, refs, contexts=ctxs, groups=groups,
                           label="smoke test")
    print("\nResults dict:", results)