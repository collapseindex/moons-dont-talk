"""mdt command line.

Exit codes: 0 PASS or WARN, 1 FAIL, 2 usage or config error.
`verify`: 0 VALID, 1 STALE, 2 INVALID or TAMPERED.
`run`: 0 the run finished, 1 it did not.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from . import __version__
from .config import DEFAULT_CONFIG_NAMES, INIT_TEMPLATE, ConfigError, find_config, load_config
from .findings import FAIL
from .gate import run_gate, run_plan
from .receipt import INVALID, STALE, TAMPERED, verify_receipt
from .report import render_gate, render_run, render_verify

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_ERROR = 2


def _load(path_arg: Optional[str]):
    try:
        return load_config(find_config(path_arg))
    except ConfigError as exc:
        print(f"mdt: {exc}", file=sys.stderr)
        sys.exit(EXIT_ERROR)


def cmd_init(args: argparse.Namespace) -> int:
    target = Path(args.path or DEFAULT_CONFIG_NAMES[0])
    if target.exists() and not args.force:
        print(f"mdt: {target} exists; use --force to overwrite", file=sys.stderr)
        return EXIT_ERROR
    target.write_text(INIT_TEMPLATE, encoding="utf-8")
    print(f"wrote {target}. Edit it, then run: mdt gate")
    return EXIT_OK


def cmd_plan(args: argparse.Namespace) -> int:
    cfg = _load(args.config)
    findings = run_plan(cfg)
    if args.json:
        print(json.dumps({"checks": [f.to_dict() for f in findings]}, indent=2, default=str))
    else:
        print(render_gate(findings, None, None, None))
    return EXIT_FAIL if any(f.status == FAIL for f in findings) else EXIT_OK


def cmd_gate(args: argparse.Namespace) -> int:
    cfg = _load(args.config)
    result = run_gate(cfg, with_canary=not args.no_canary, write=not args.no_receipt)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, default=str))
    else:
        print(render_gate(result.findings, result.receipt, str(result.receipt_path) if result.receipt_path else None, result.economics))
    return EXIT_FAIL if result.verdict == FAIL else EXIT_OK


def cmd_run(args: argparse.Namespace) -> int:
    from .run import run_training

    cfg = _load(args.config)
    result = run_training(
        cfg,
        with_gate=not args.no_gate,
        dashboard=not args.no_dashboard,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, default=str))
    else:
        print(render_run(result))
    return EXIT_FAIL if any(f.status == FAIL for f in result.findings) else EXIT_OK


def cmd_import(args: argparse.Namespace) -> int:
    """Bring in a config somebody else wrote, and mark it for review."""
    import shutil

    from .approval import record_import
    from .config import ConfigError, load_config

    src = Path(args.config)
    if not src.exists():
        print(f"mdt: no such config: {src}", file=sys.stderr)
        return EXIT_ERROR
    dest_dir = Path(args.dir or ".")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / ("mdt.json" if src.suffix.lower() == ".json" else "mdt.yaml")
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)

    try:
        cfg = load_config(dest)
    except ConfigError as exc:
        print(f"mdt: the imported config does not load: {exc}", file=sys.stderr)
        return EXIT_ERROR

    rec = record_import(dest, by=args.by or "", note=args.note or "")
    print(f"imported {src} -> {dest}")
    print(f"  by {rec['by']}" + (f": {rec['note']}" if rec["note"] else ""))
    print(f"  config sha256 {rec['config_sha256'][:16]}")
    print()
    print("This config was not written by you, so it will not run until you approve it.")
    print(f"  mdt ui --dir {dest_dir}      review it, then approve")
    print("  mdt approve                  approve it from here instead")
    return EXIT_OK


def cmd_approve(args: argparse.Namespace) -> int:
    from .approval import APPROVED, NOT_IMPORTED, approve, status, summarise
    from .config import ConfigError, load_config

    path = Path(args.config) if args.config else find_config(None)
    try:
        cfg = load_config(path)
    except ConfigError as exc:
        print(f"mdt: {exc}", file=sys.stderr)
        return EXIT_ERROR

    st = status(path)
    if st.state == NOT_IMPORTED:
        print("mdt: this config was not imported, so it needs no approval")
        return EXIT_OK
    if st.state == APPROVED and not args.force:
        print(f"already approved: {st.detail}")
        return EXIT_OK

    shown = summarise(cfg)
    print(f"{path}\n")
    for k, v in shown.items():
        print(f"  {k:<22} {v}")
    print()
    if not args.yes:
        try:
            answer = input("Approve this run? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            print("not approved")
            return EXIT_FAIL
    rec = approve(path, by=args.by or "", shown=shown)
    print(f"approved, bound to config sha256 {rec['config_sha256'][:16]}")
    print("Editing any field voids this; mdt will say which one changed.")
    return EXIT_OK


def cmd_data(args: argparse.Namespace) -> int:
    """Rows, columns, class balance, the checks, and the battery if asked.

    This is the half of the old app that was worth keeping when the browser
    stopped setting jobs up: a person or an agent looking at a file before
    committing anything to it. Fetching from Hugging Face lives here too,
    because it is the one outbound request mdt makes and it should be asked for
    by name, out loud, in a command.
    """
    from .data import dinostomp_available, hf_fetch, stomp
    from .ui import quick_checks, read_rows

    path = Path(args.path) if args.path else None

    if args.hf:
        target = Path(args.out) if args.out else Path(f"{args.hf.replace('/', '_')}.jsonl")
        print(f"fetching {args.hf} [{args.hf_config or 'default'}/{args.split}] "
              f"-> {target}  ({args.n} rows)")
        got = hf_fetch(args.hf, args.hf_config, args.split, args.n, target)
        if not got.get("ok"):
            print(f"could not fetch: {got.get('error')}", file=sys.stderr)
            return EXIT_FAIL
        print(f"wrote {got['rows']:,} rows to {got['path']}")
        path = Path(got["path"])

    if path is None:
        print("give a file, or --hf to fetch one", file=sys.stderr)
        return EXIT_ERROR

    info = read_rows(path)
    if not info.get("ok"):
        print(f"{path}: {info.get('error')}", file=sys.stderr)
        return EXIT_ERROR

    # read_rows already worked the distributions out while it was counting.
    info["checks"] = quick_checks(info, path)

    rows = info.get("rows_seen") or 0
    print(f"\n{path}")
    print(f"  {rows:,} row(s){'' if info.get('exact_count') else '+'}"
          f"  {info.get('bytes', 0) / 1e6:.2f} MB")
    print(f"  columns: {', '.join(info.get('columns') or []) or 'none found'}")
    for d in info.get("distributions") or []:
        top = "  ".join(f"{v['value']} {v['pct']:.0f}%" for v in d["values"][:4])
        print(f"  {d['column']}: {d['distinct']} distinct   {top}")

    print()
    worst = 0
    for c in info["checks"]:
        status = c.get("status", "NA")
        worst = max(worst, {"FAIL": 2, "WARN": 1}.get(status, 0))
        print(f"  {status:<12} {c.get('check', ''):<22} {c.get('detail', '')}")

    if args.battery:
        ok, note = dinostomp_available()
        if not ok:
            print(f"\n  UNAVAILABLE  battery                {note}")
        else:
            result = stomp(path)
            if not result.get("ok"):
                print(f"\n  UNAVAILABLE  battery                {result.get('error')}")
            else:
                counts = result.get("counts") or {}
                worst = max(worst, 2 if counts.get("fail") else (1 if counts.get("warn") else 0))
                print(f"\n  battery: {result.get('total', 0)} checks, "
                      f"{counts.get('fail', 0)} fail, {counts.get('warn', 0)} warn, "
                      f"{counts.get('pass', 0)} pass, {counts.get('n/a', 0)} n/a")
                for f in result.get("findings") or []:
                    if f.get("level") in ("fail", "warn"):
                        print(f"  {f['level'].upper():<12} {f.get('slug', ''):<22} {f.get('detail', '')}")

    # a warning is not a failure: the file is usable and something is worth reading
    return EXIT_FAIL if worst == 2 else EXIT_OK


def cmd_ui(args: argparse.Namespace) -> int:
    from .ui import DEFAULT_PORT, serve

    serve(Path(args.dir or "."), port=args.port or DEFAULT_PORT, open_browser=not args.no_open)
    return EXIT_OK


def cmd_dash(args: argparse.Namespace) -> int:
    from .dashboard import dashboard_from_receipt

    try:
        out = dashboard_from_receipt(args.receipt, args.out)
    except (OSError, ValueError) as exc:
        print(f"mdt: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(f"wrote {out}")
    return EXIT_OK


def cmd_verify(args: argparse.Namespace) -> int:
    res = verify_receipt(args.receipt)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, default=str))
    else:
        print(render_verify(res))
    if res.status in (INVALID, TAMPERED):
        return EXIT_ERROR
    if res.status == STALE:
        return EXIT_FAIL
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mdt", description="moons-dont-talk: preflight gate for ML training runs")
    ap.add_argument("--version", action="version", version=f"mdt {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="write a starter mdt.yaml")
    p.add_argument("path", nargs="?")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_init)

    for name, fn, help_text in (
        ("plan", cmd_plan, "static checks only: data, config, environment"),
        ("gate", cmd_gate, "plan + canary + checkpoint proof + economics + receipt"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("-c", "--config", help="config path (default: mdt.yaml)")
        p.add_argument("--json", action="store_true", help="machine-readable output")
        if name == "gate":
            p.add_argument("--no-canary", action="store_true", help="skip the canary and checkpoint proof")
            p.add_argument("--no-receipt", action="store_true", help="do not write a receipt")
        p.set_defaults(func=fn)

    p = sub.add_parser("canary", help="alias for gate (the canary is the gate)")
    p.add_argument("-c", "--config")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_gate, no_canary=False, no_receipt=False)

    p = sub.add_parser("run", help="gate, then run the whole thing: resume on crash, stop on budget, receipt at the end")
    p.add_argument("-c", "--config", help="config path (default: mdt.yaml)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--no-gate", action="store_true", help="launch without the static checks")
    p.add_argument("--no-dashboard", action="store_true", help="do not write the HTML dashboard")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("import", help="bring in a config somebody else wrote; it will need approval")
    p.add_argument("config", help="the mdt.yaml to import")
    p.add_argument("-d", "--dir", help="where to put it (default: here)")
    p.add_argument("--by", help="who or what wrote it, e.g. 'claude, session 4a1'")
    p.add_argument("--note", help="one line on what this job is")
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("approve", help="record that you read an imported config and agree to it")
    p.add_argument("-c", "--config", help="config path (default: mdt.yaml)")
    p.add_argument("--by", help="your name, for the record")
    p.add_argument("--yes", action="store_true", help="do not ask; approve after printing")
    p.add_argument("--force", action="store_true", help="re-approve one that is already approved")
    p.set_defaults(func=cmd_approve)

    p = sub.add_parser("data", help="look at a dataset: rows, columns, checks, the full battery")
    p.add_argument("path", nargs="?", help="a local JSONL, NDJSON, JSON, CSV or TSV file")
    p.add_argument("--battery", action="store_true",
                   help="also run the dinostomp battery, if it is installed")
    p.add_argument("--hf", metavar="DATASET",
                   help="fetch from Hugging Face first; the one outbound request mdt makes")
    p.add_argument("--split", default="train", help="which split to fetch (default: train)")
    p.add_argument("--config", dest="hf_config", default=None, help="which config to fetch")
    p.add_argument("-n", type=int, default=500, help="how many rows to fetch (default: 500)")
    p.add_argument("--out", default=None, help="where to write the fetched rows")
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("ui", help="the five stages in a browser: dataset, setup, preflight, training, after")
    p.add_argument("-d", "--dir", help="working directory holding mdt.yaml (default: here)")
    p.add_argument("--port", type=int, help="port on 127.0.0.1 (default: 8765)")
    p.add_argument("--no-open", action="store_true", help="do not open a browser")
    p.set_defaults(func=cmd_ui)

    p = sub.add_parser("dash", help="rebuild the HTML dashboard from a receipt")
    p.add_argument("receipt", help="path to a receipt JSON written by run or gate")
    p.add_argument("-o", "--out", help="output path (default: beside the receipt)")
    p.set_defaults(func=cmd_dash)

    p = sub.add_parser("verify", help="re-check a receipt against the current data, config, code, and environment")
    p.add_argument("receipt")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_verify)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
