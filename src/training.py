"""Training of the learned components on the ``fit`` split with model selection on ``val``.

* ``tfidf``     TF-IDF + logistic-regression verifier (baseline); ``C`` chosen on val.
* ``rationale`` cross-encoder rationale selector fine-tuned from MS MARCO MiniLM.
* ``verifier``  NLI cross-encoder fine-tuned from an MNLI checkpoint. With ``--tune`` the
                backbone and learning rate are chosen on val by grid search; the chosen
                setting is then trained once per seed in ``training.verifier.seeds``.

Usage::

    python train.py --config configs/baseline.yaml
    python train.py --config configs/config.yaml --tune
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import get_linear_schedule_with_warmup

from models.advanced import PairScorer, label_order
from models.baseline import TfidfVerifier
from models.utils import get_logger, resolve_device, set_seed, sigmoid
from src.components import TFIDF_VERIFIER_FILE, ComponentFactory, factory_from_config
from src.config import ExperimentConfig, FineTuneConfig, load_config
from src.preprocessing import LABELS, SciFactData, load_processed
from src.training_data import PairExample, rationale_examples, verifier_examples

LOGGER = get_logger(__name__)
PAD_MULTIPLE = 32  # bounds the number of distinct tensor shapes per epoch


def evaluate_examples(
    scorer: PairScorer, examples: Sequence[PairExample], task: str
) -> dict[str, float]:
    """Validation score of a pair classifier: positive-class F1 (binary) or macro-F1 (NLI)."""
    logits = scorer.logits([(e.text_a, e.text_b) for e in examples])
    gold = np.array([e.label for e in examples])
    if task == "binary":
        pred = (sigmoid(logits[:, 0]) >= 0.5).astype(int)
        return {
            "f1": float(f1_score(gold, pred, zero_division=0)),
            "score": float(f1_score(gold, pred, zero_division=0)),
        }
    pred = logits[:, label_order(scorer.id2label)].argmax(axis=1)
    macro = float(f1_score(gold, pred, average="macro", labels=[0, 1, 2], zero_division=0))
    return {"macro_f1": macro, "accuracy": float((gold == pred).mean()), "score": macro}


def length_grouped_batches(
    lengths: Sequence[int], batch_size: int, rng: np.random.Generator, chunk_batches: int = 50
) -> list[list[int]]:
    """Random batches of similar-length examples (less padding, fewer tensor shapes).

    Indices are shuffled, sorted by length within chunks of ``chunk_batches``
    batches, cut into batches, and the batches are shuffled again.
    """
    order = rng.permutation(len(lengths))
    batches: list[list[int]] = []
    span = batch_size * chunk_batches
    for start in range(0, len(order), span):
        chunk = sorted(order[start : start + span].tolist(), key=lambda i: lengths[i])
        batches.extend(chunk[j : j + batch_size] for j in range(0, len(chunk), batch_size))
    return [batches[i] for i in rng.permutation(len(batches))]


def fine_tune(
    scorer: PairScorer,
    train: Sequence[PairExample],
    val: Sequence[PairExample],
    hp: FineTuneConfig,
    task: str,
    seed: int,
    learning_rate: float | None = None,
) -> dict:
    """Fine-tune ``scorer.model`` in place and restore the epoch with the best validation score.

    Args:
        task: ``binary`` (single logit, BCE loss) or ``nli`` (three classes, cross-entropy).
    """
    set_seed(seed)
    model, device = scorer.model, scorer.device
    lr = learning_rate or hp.learning_rate
    to_model = label_order(scorer.id2label) if task == "nli" else None
    if hp.freeze_embeddings:
        for param in model.get_input_embeddings().parameters():
            param.requires_grad_(False)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    no_decay = ("bias", "LayerNorm.weight", "layernorm", "norm.weight")
    groups = [
        {
            "params": [p for n, p in trainable if not any(k in n for k in no_decay)],
            "weight_decay": hp.weight_decay,
        },
        {
            "params": [p for n, p in trainable if any(k in n for k in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(groups, lr=lr)
    total = hp.epochs * math.ceil(len(train) / hp.batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(hp.warmup_ratio * total), total)
    rng = np.random.default_rng(seed)
    lengths = [len(e.text_a) + len(e.text_b) for e in train]
    pad_multiple = PAD_MULTIPLE if hp.max_length % PAD_MULTIPLE == 0 else None
    best_score, best_state, history = -1.0, None, []
    start = time.perf_counter()
    for epoch in range(1, hp.epochs + 1):
        model.train()
        losses = []
        for step, indices in enumerate(length_grouped_batches(lengths, hp.batch_size, rng)):
            batch = [train[i] for i in indices]
            enc = scorer.tokenizer(
                [e.text_a for e in batch],
                [e.text_b for e in batch],
                truncation=True,
                max_length=hp.max_length,
                padding=True,
                pad_to_multiple_of=pad_multiple,
                return_tensors="pt",
            ).to(device)
            if hp.checkpoint_above_tokens is not None:  # bound activation memory of long batches
                if enc["input_ids"].numel() > hp.checkpoint_above_tokens:
                    model.activation_checkpointing_enable({"use_reentrant": False})
                else:
                    model.activation_checkpointing_disable()
            logits = model(**enc).logits
            if task == "binary":
                target = torch.tensor([float(e.label) for e in batch], device=device)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0], target)
            else:
                target = torch.tensor([to_model[e.label] for e in batch], device=device)
                loss = torch.nn.functional.cross_entropy(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss.item())
            if device == "mps" and step % 50 == 49:
                torch.mps.empty_cache()  # bound the allocator cache on unified memory
        model.eval()
        scorer.clear_cache()  # weights changed: memoised logits are stale
        metrics = evaluate_examples(scorer, val, task)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **metrics})
        LOGGER.info(
            "%s epoch %d loss %.4f val %.4f", task, epoch, np.mean(losses), metrics["score"]
        )
        if metrics["score"] > best_score:
            best_score = metrics["score"]
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    if hp.checkpoint_above_tokens is not None:
        model.activation_checkpointing_disable()
    model.load_state_dict(best_state)
    scorer.clear_cache()
    best = max(history, key=lambda h: h["score"])
    return {
        "learning_rate": lr,
        "seed": seed,
        "best_epoch": best["epoch"],
        "val_score": best_score,
        "history": history,
        "train_seconds": round(time.perf_counter() - start, 1),
        "trainable_parameters": sum(p.numel() for _, p in trainable),
        "n_train": len(train),
        "n_val": len(val),
    }


def _save(scorer: PairScorer, out_dir: Path, log: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    scorer.model.save_pretrained(out_dir)
    scorer.tokenizer.save_pretrained(out_dir)
    (out_dir / "training_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")


def _unpack(examples: Sequence[PairExample]) -> tuple[list[str], list[str], list[str]]:
    """Split verifier examples into (claims, evidences, label names)."""
    return (
        [e.text_b for e in examples],
        [e.text_a for e in examples],
        [LABELS[e.label] for e in examples],
    )


def _write_log(cfg: ExperimentConfig, name: str, payload: dict) -> None:
    out = cfg.paths.artifacts_dir / "training" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class Trainer:
    """Builds training examples once and trains each requested component."""

    def __init__(self, cfg: ExperimentConfig, data: SciFactData, factory: ComponentFactory) -> None:
        self.cfg, self.data, self.factory = cfg, data, factory
        bm25 = factory.bm25(cfg.retrieval.bm25)
        claims = data.fit + data.val
        scores = bm25.score_batch([c.claim for c in claims])["bm25"]
        docs = factory.documents
        retrieved = {
            c.id: [docs[i].doc_id for i in np.argsort(-row)[:5]]
            for c, row in zip(claims, scores, strict=True)
        }
        neg, scorer = cfg.training.nei_negatives_per_claim, factory.sentence_scorer()
        self.verifier_fit = verifier_examples(
            data.fit, data.corpus, scorer, retrieved, neg, cfg.seed
        )
        self.verifier_val = verifier_examples(
            data.val, data.corpus, scorer, retrieved, neg, cfg.seed + 1
        )

    def tfidf(self) -> dict:
        """Grid-search ``C`` on val, then save the best TF-IDF verifier."""
        tc = self.cfg.training.tfidf
        fit_c, fit_e, fit_y = _unpack(self.verifier_fit)
        val_c, val_e, val_y = _unpack(self.verifier_val)
        grid = []
        for c in tc.C_grid:
            model = TfidfVerifier(c, tc.max_features, self.cfg.seed).fit(fit_c, fit_e, fit_y)
            pred = [LABELS[i] for i in model.predict_proba(val_c, val_e).argmax(axis=1)]
            grid.append({"C": c, "val_macro_f1": float(f1_score(val_y, pred, average="macro"))})
        best = max(grid, key=lambda g: g["val_macro_f1"])
        TfidfVerifier(best["C"], tc.max_features, self.cfg.seed).fit(fit_c, fit_e, fit_y).save(
            self.cfg.paths.models_dir / TFIDF_VERIFIER_FILE
        )
        log = {"grid": grid, "best": best, "n_train": len(fit_y), "n_val": len(val_y)}
        _write_log(self.cfg, "tfidf_verifier", log)
        return log

    def rationale(self) -> dict:
        """Fine-tune the rationale selector and save it."""
        rc, hp = self.cfg.rationale, self.cfg.training.rationale
        train = rationale_examples(self.data.fit, self.data.corpus)
        val = rationale_examples(self.data.val, self.data.corpus)
        scorer = PairScorer.from_pretrained(
            rc.model_name, self.factory.device, hp.max_length, rc.batch_size
        )
        log = {"init": rc.model_name, **fine_tune(scorer, train, val, hp, "binary", hp.seeds[0])}
        _save(scorer, self.cfg.paths.models_dir / rc.finetuned_dir, log)
        _write_log(self.cfg, "rationale_selector", log)
        return log

    def _verifier_run(self, model_name: str, lr: float, seed: int) -> tuple[PairScorer, dict]:
        hp, vc = self.cfg.training.verifier, self.cfg.verifier
        scorer = PairScorer.from_pretrained(
            model_name, self.factory.device, hp.max_length, vc.batch_size
        )
        log = fine_tune(scorer, self.verifier_fit, self.verifier_val, hp, "nli", seed, lr)
        return scorer, {"init": model_name, "parameters": scorer.num_parameters, **log}

    def verifier(self, tune: bool) -> dict:
        """Optionally select backbone and learning rate on val, then train one model per seed.

        The search is staged: every backbone in ``model_grid`` is trained at the
        default learning rate, then the remaining rates of ``lr_grid`` are tried
        for the best backbone only. Each run is saved, so the selected run is
        reused as the first seed instead of being retrained.
        """
        hp, vc = self.cfg.training.verifier, self.cfg.verifier
        target = self.cfg.paths.models_dir / vc.finetuned_dir
        sweep_dir = self.cfg.paths.models_dir / f"{vc.finetuned_dir}_sweep"
        runs: list[dict] = []

        def run(name: str, rate: float) -> dict:
            path = sweep_dir / f"{name.split('/')[-1]}_lr{rate:g}"
            if (path / "training_log.json").exists():  # resume a finished run
                log = json.loads((path / "training_log.json").read_text(encoding="utf-8"))
                runs.append(log)
                return log
            scorer, log = self._verifier_run(name, rate, hp.seeds[0])
            log["path"] = str(path)
            _save(scorer, path, log)
            del scorer
            if self.factory.device == "mps":
                torch.mps.empty_cache()
            runs.append(log)
            return log

        if tune:
            for name in hp.model_grid or (vc.model_name,):
                run(name, hp.learning_rate)
            backbone = max(runs, key=lambda r: r["val_score"])["init"]
            for rate in hp.lr_grid:
                if rate != hp.learning_rate:
                    run(backbone, rate)
        else:
            run(vc.model_name, hp.learning_rate)
        best = max(runs, key=lambda r: r["val_score"])
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(best["path"], target)
        _write_log(
            self.cfg,
            "verifier_sweep",
            {"runs": runs, "best": {"model": best["init"], "learning_rate": best["learning_rate"]}},
        )
        seeds = [best]
        for seed in hp.seeds[1:]:
            path = self.cfg.paths.models_dir / f"{vc.finetuned_dir}_seed{seed}"
            if (path / "training_log.json").exists():
                seeds.append(json.loads((path / "training_log.json").read_text(encoding="utf-8")))
                continue
            scorer, log = self._verifier_run(best["init"], best["learning_rate"], seed)
            _save(scorer, path, log)
            del scorer
            seeds.append(log)
        payload = {
            "model": best["init"],
            "learning_rate": best["learning_rate"],
            "seeds": seeds,
            "val_score_mean": float(np.mean([s["val_score"] for s in seeds])),
            "val_score_std": float(np.std([s["val_score"] for s in seeds])),
        }
        _write_log(self.cfg, "verifier", payload)
        return payload


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Train SciFact verification components")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--component", choices=["all", "tfidf", "rationale", "verifier"], default="all"
    )
    parser.add_argument(
        "--tune", action="store_true", help="grid-search verifier backbone and LR on val"
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    data = load_processed(cfg.paths.processed_dir)
    trainer = Trainer(
        cfg, data, factory_from_config(cfg, data.documents, resolve_device(cfg.device))
    )
    wanted = (
        {args.component}
        if args.component != "all"
        else {"tfidf"}
        | ({"rationale"} if cfg.rationale.method == "trained" else set())
        | ({"verifier"} if cfg.verifier.method == "nli" and cfg.verifier.finetuned_dir else set())
    )
    results = {}
    for name in ("tfidf", "rationale", "verifier"):
        if name in wanted:
            LOGGER.info("training %s", name)
            results[name] = (
                trainer.verifier(args.tune) if name == "verifier" else getattr(trainer, name)()
            )
    print(
        json.dumps(
            {
                k: {kk: vv for kk, vv in v.items() if kk not in {"history", "runs", "seeds"}}
                for k, v in results.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
