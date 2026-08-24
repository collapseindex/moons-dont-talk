"""Data checks: the training set has to be what you think it is.

All readers stream. Hash sets are the only thing held in memory, one
SHA-256 per distinct row, which is fine to the tens of millions of rows
on a small laptop. Token counts are whitespace-word approximations unless
a tokenizer is wired in; the finding says so.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Optional

from ..config import DEFAULT_TOKENS_PER_WORD, JobConfig
from ..findings import FAIL, NA, PASS, PHASE_PLAN, WARN, Finding

CHUNK_ROWS = 10_000
SUPPORTED_SUFFIXES = (".jsonl", ".json", ".csv", ".tsv")


def _row_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def iter_rows(path: Path, text_field: str, label_field: Optional[str]) -> Iterator[dict[str, Any]]:
    """Yield {"ok": bool, "text": str|None, "label": Any, "reason": str|None}."""
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".json"):
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    yield {"ok": False, "text": None, "label": None, "reason": "blank line"}
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    yield {"ok": False, "text": None, "label": None, "reason": "invalid json"}
                    continue
                yield _validate(obj, text_field, label_field)
    elif suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            for obj in reader:
                yield _validate(obj, text_field, label_field)
    else:
        raise ValueError(f"unsupported data format {suffix!r}; expected one of {SUPPORTED_SUFFIXES}")


def _validate(obj: Any, text_field: str, label_field: Optional[str]) -> dict[str, Any]:
    if not isinstance(obj, dict):
        return {"ok": False, "text": None, "label": None, "reason": "row is not an object"}
    text = obj.get(text_field)
    if text is None:
        return {"ok": False, "text": None, "label": None, "reason": f"missing field {text_field!r}"}
    if not isinstance(text, str):
        text = str(text)
    if not text.strip():
        return {"ok": False, "text": None, "label": None, "reason": "empty text"}
    label = None
    if label_field is not None:
        label = obj.get(label_field)
        if label is None or (isinstance(label, str) and not label.strip()):
            return {"ok": False, "text": text, "label": None, "reason": f"missing label {label_field!r}"}
    return {"ok": True, "text": text, "label": label, "reason": None}


class SplitStats:
    def __init__(self) -> None:
        self.rows = 0
        self.malformed = 0
        self.reasons: Counter[str] = Counter()
        self.hashes: set[str] = set()
        self.duplicates = 0
        self.labels: Counter[str] = Counter()
        self.word_counts: list[int] = []

    def add(self, row: dict[str, Any]) -> None:
        self.rows += 1
        if not row["ok"]:
            self.malformed += 1
            self.reasons[row["reason"]] += 1
            return
        h = _row_hash(row["text"])
        if h in self.hashes:
            self.duplicates += 1
        else:
            self.hashes.add(h)
        if row["label"] is not None:
            self.labels[str(row["label"])] += 1
        self.word_counts.append(len(row["text"].split()))

    @property
    def valid(self) -> int:
        return self.rows - self.malformed


def scan_split(path: Path, text_field: str, label_field: Optional[str]) -> SplitStats:
    stats = SplitStats()
    for row in iter_rows(path, text_field, label_field):
        stats.add(row)
    return stats


def _pct(num: int, den: int) -> float:
    return (100.0 * num / den) if den else 0.0


def _quantile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def run_data_checks(cfg: JobConfig) -> list[Finding]:
    req = cfg.requirements
    findings: list[Finding] = []
    train_path = cfg.resolve(cfg.data.train)
    val_path = cfg.resolve(cfg.data.val)
    text_field, label_field = cfg.data.text_field, cfg.data.label_field

    if train_path is None:
        findings.append(Finding("data-train-present", NA, "no data.train configured", PHASE_PLAN))
        return findings
    if not train_path.exists():
        findings.append(
            Finding("data-train-present", FAIL, f"train split not found: {train_path}", PHASE_PLAN)
        )
        return findings

    try:
        train = scan_split(train_path, text_field, label_field)
    except ValueError as exc:
        findings.append(Finding("data-train-present", FAIL, str(exc), PHASE_PLAN))
        return findings

    if train.valid == 0:
        findings.append(
            Finding("data-train-present", FAIL, f"train split has no valid rows ({train.rows} read)", PHASE_PLAN)
        )
        return findings
    findings.append(
        Finding(
            "data-train-present",
            PASS,
            f"train split: {train.valid:,} valid rows",
            PHASE_PLAN,
            {"rows": train.rows, "valid": train.valid, "path": str(train_path)},
        )
    )

    val: Optional[SplitStats] = None
    if val_path is None:
        findings.append(Finding("data-val-present", NA, "no data.val configured", PHASE_PLAN))
    elif not val_path.exists():
        findings.append(Finding("data-val-present", FAIL, f"val split not found: {val_path}", PHASE_PLAN))
    else:
        val = scan_split(val_path, text_field, label_field)
        if val.valid == 0:
            findings.append(
                Finding("data-val-present", FAIL, f"val split has no valid rows ({val.rows} read)", PHASE_PLAN)
            )
            val = None
        else:
            findings.append(
                Finding(
                    "data-val-present",
                    PASS,
                    f"val split: {val.valid:,} valid rows",
                    PHASE_PLAN,
                    {"rows": val.rows, "valid": val.valid, "path": str(val_path)},
                )
            )

    # Malformed rows across both splits.
    total_rows = train.rows + (val.rows if val else 0)
    total_bad = train.malformed + (val.malformed if val else 0)
    bad_pct = _pct(total_bad, total_rows)
    reasons = dict((train.reasons + (val.reasons if val else Counter())).most_common(5))
    findings.append(
        Finding(
            "data-malformed-rows",
            FAIL if bad_pct > req.max_malformed_pct else PASS,
            f"malformed rows: {bad_pct:.2f}% ({total_bad:,} of {total_rows:,}; limit {req.max_malformed_pct}%)"
            + (f"; top reasons {reasons}" if reasons else ""),
            PHASE_PLAN,
            {"malformed": total_bad, "rows": total_rows, "pct": bad_pct, "reasons": reasons},
        )
    )

    dup_pct = _pct(train.duplicates, train.valid)
    findings.append(
        Finding(
            "data-duplicates",
            FAIL if dup_pct > req.max_duplicate_pct else PASS,
            f"exact duplicates in train: {dup_pct:.2f}% ({train.duplicates:,} rows; limit {req.max_duplicate_pct}%)",
            PHASE_PLAN,
            {"duplicates": train.duplicates, "valid": train.valid, "pct": dup_pct},
        )
    )

    if val is None:
        findings.append(Finding("data-train-val-overlap", NA, "no usable val split", PHASE_PLAN))
    else:
        overlap = len(train.hashes & val.hashes)
        overlap_pct = _pct(overlap, len(val.hashes))
        findings.append(
            Finding(
                "data-train-val-overlap",
                FAIL if overlap_pct > req.max_train_val_overlap_pct else PASS,
                f"train/val overlap: {overlap_pct:.2f}% ({overlap:,} of {len(val.hashes):,} distinct val rows; limit {req.max_train_val_overlap_pct}%)",
                PHASE_PLAN,
                {"overlap": overlap, "val_distinct": len(val.hashes), "pct": overlap_pct},
            )
        )

    if label_field is None:
        findings.append(Finding("data-label-balance", NA, "no data.label_field configured", PHASE_PLAN))
    else:
        total_labeled = sum(train.labels.values())
        shares = {k: _pct(v, total_labeled) for k, v in train.labels.items()}
        min_label, min_share = (min(shares.items(), key=lambda kv: kv[1]) if shares else (None, 0.0))
        status = WARN if (shares and min_share < req.min_class_share_pct) else PASS
        top = dict(sorted(shares.items(), key=lambda kv: -kv[1])[:8])
        findings.append(
            Finding(
                "data-label-balance",
                status,
                f"{len(shares)} classes; smallest {min_label!r} at {min_share:.1f}% (warn below {req.min_class_share_pct}%)",
                PHASE_PLAN,
                {"classes": len(shares), "shares_pct": top, "min_class": min_label, "min_share_pct": min_share},
            )
        )

    if cfg.train.max_seq_len is None:
        findings.append(Finding("data-seq-length", NA, "no train.max_seq_len configured", PHASE_PLAN))
    else:
        limit = cfg.train.max_seq_len
        approx = sorted(int(w * DEFAULT_TOKENS_PER_WORD) for w in train.word_counts)
        over = sum(1 for t in approx if t > limit)
        over_pct = _pct(over, len(approx))
        if over_pct > req.max_overlength_fail_pct:
            status = FAIL
        elif over_pct > req.max_overlength_warn_pct:
            status = WARN
        else:
            status = PASS
        findings.append(
            Finding(
                "data-seq-length",
                status,
                f"~{over_pct:.1f}% of train rows exceed max_seq_len={limit} (approx tokens = words x {DEFAULT_TOKENS_PER_WORD}); "
                f"p50 {_quantile(approx, 0.5)}, p95 {_quantile(approx, 0.95)}, max {approx[-1] if approx else 0}",
                PHASE_PLAN,
                {
                    "over": over,
                    "pct": over_pct,
                    "p50": _quantile(approx, 0.5),
                    "p95": _quantile(approx, 0.95),
                    "max": approx[-1] if approx else 0,
                    "approximation": f"words x {DEFAULT_TOKENS_PER_WORD}",
                },
            )
        )
    return findings
