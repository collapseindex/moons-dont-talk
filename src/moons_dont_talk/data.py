"""Getting a dataset, checking it properly, and changing it honestly.

Three things the dataset stage needs and the server should not be doing itself:

- **Fetching from Hugging Face.** The one outbound request this tool makes, and
  only when a person asks for it by name. It writes a local JSONL and everything
  afterwards treats it as a local file, because that is what it is.
- **The real check battery.** `dinostomp` runs a hundred checks that mdt has no
  business reimplementing. It is an optional import: present, mdt uses it;
  absent, mdt says the battery did not run rather than implying it passed.
- **Editing rows.** An edit writes a new file and leaves the original alone.
  A receipt fingerprints the data that produced a run, so silently rewriting a
  file underneath a finished run would make its receipt describe something that
  no longer exists.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

HF_ROWS = "https://datasets-server.huggingface.co/rows"
HF_SPLITS = "https://datasets-server.huggingface.co/splits"
HF_PAGE = 100                    # the rows API caps a page at 100
HF_MAX = 5000                    # a sane ceiling for "have a look at this dataset"
USER_AGENT = "moons-dont-talk"


# ---------------------------------------------------------------- hugging face
def _get(url: str, params: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
    full = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(full, headers={"user-agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def hf_splits(dataset: str) -> dict[str, Any]:
    """What configs and splits this dataset has, before downloading any of it."""
    try:
        body = _get(HF_SPLITS, {"dataset": dataset})
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = json.loads(exc.read()).get("error", "")
        except Exception:
            pass
        return {"ok": False, "error": f"Hugging Face said {exc.code}"
                                      + (f": {detail}" if detail else ""),
                "gated": exc.code in (401, 403)}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"ok": False, "error": f"could not reach Hugging Face: {exc}"}
    except json.JSONDecodeError:
        return {"ok": False, "error": "Hugging Face returned something that is not JSON"}

    splits = [{"config": s.get("config"), "split": s.get("split")}
              for s in body.get("splits", [])]
    return {"ok": True, "dataset": dataset, "splits": splits}


def hf_fetch(dataset: str, config: str, split: str, n: int, dest: Path,
             on_progress: Optional[Any] = None) -> dict[str, Any]:
    """Download up to `n` rows into a local JSONL.

    Paged, because the rows API caps a page at 100. Writes as it goes, so a
    fetch that dies halfway leaves a shorter file rather than a corrupt one, and
    the caller can see how far it got."""
    n = max(1, min(int(n), HF_MAX))
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    started = time.perf_counter()
    try:
        with dest.open("w", encoding="utf-8") as fh:
            while written < n:
                want = min(HF_PAGE, n - written)
                body = _get(HF_ROWS, {"dataset": dataset, "config": config,
                                      "split": split, "offset": written, "length": want})
                rows = body.get("rows") or []
                if not rows:
                    break
                for item in rows:
                    row = item.get("row", item)
                    fh.write(json.dumps(row, default=str) + "\n")
                    written += 1
                if on_progress:
                    on_progress(written, n)
                if len(rows) < want:
                    break                       # the split ran out before we did
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = json.loads(exc.read()).get("error", "")
        except Exception:
            pass
        return {"ok": False, "error": f"Hugging Face said {exc.code}"
                                      + (f": {detail}" if detail else ""),
                "written": written, "path": str(dest)}
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": f"fetch failed after {written} rows: {exc}",
                "written": written, "path": str(dest)}

    return {
        "ok": True, "path": str(dest), "rows": written,
        "asked_for": n, "short": written < n,
        "seconds": round(time.perf_counter() - started, 1),
        "source": f"{dataset} · {config} · {split}",
    }


# ---------------------------------------------------------------- dinostomp
def dinostomp_available() -> tuple[bool, str]:
    """Whether the real battery can run here, and what to say if not.

    Note the version is read from the module rather than from installed
    metadata: an editable install keeps reporting whatever version it was
    installed at, which on this machine was five minor versions stale."""
    try:
        import dinostomp  # noqa: F401
        from dinostomp.lint import lint_dataset  # noqa: F401
    except ImportError as exc:
        return False, (f"dinostomp is not importable here ({exc}). It is not on PyPI, so "
                       "install it from a checkout: pip install -e path/to/dinostomp")
    version = ""
    try:
        import tomllib

        for parent in Path(dinostomp.__file__).resolve().parents:
            pyproject = parent / "pyproject.toml"
            if pyproject.exists():
                version = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
                break
    except Exception:
        version = ""
    return True, f"dinostomp {version}".strip()


def stomp(path: Path, limit: int = 400) -> dict[str, Any]:
    """Run dinostomp's dataset battery over a file.

    mdt does not reimplement any of this. Where dinostomp is missing the answer
    is "the battery did not run", never a quiet pass."""
    ok, note = dinostomp_available()
    if not ok:
        return {"ok": False, "available": False, "error": note}

    from dinostomp.lint import lint_dataset

    try:
        report, issues, _ctx = lint_dataset(str(path))
    except Exception as exc:                     # a broken audit is a finding, not a crash
        return {"ok": False, "available": True, "error": f"{type(exc).__name__}: {exc}"}

    if report is None:
        return {"ok": False, "available": True,
                "error": "dinostomp could not read this file: "
                         + "; ".join(str(getattr(i, "detail", i)) for i in (issues or [])[:3])}

    findings = report.get("findings") or []
    order = {"fail": 0, "warn": 1, "pass": 2, "n/a": 3, "unavailable": 4}
    findings = sorted(findings, key=lambda f: (order.get(str(f.get("level")).lower(), 5),
                                               str(f.get("slug"))))
    counts: dict[str, int] = {}
    for f in findings:
        lvl = str(f.get("level", "")).lower()
        counts[lvl] = counts.get(lvl, 0) + 1
    return {
        "ok": True, "available": True, "note": note,
        "total": len(findings), "counts": counts,
        "verdict": report.get("verdict") or ("FAIL" if counts.get("fail") else
                                             "WARN" if counts.get("warn") else "PASS"),
        "findings": [
            {"level": str(f.get("level", "")).lower(), "slug": str(f.get("slug", "")),
             "check": str(f.get("check", "")), "detail": str(f.get("detail", ""))[:400]}
            for f in findings[:limit]
        ],
        "truncated": len(findings) > limit,
    }


# ---------------------------------------------------------------- editing
