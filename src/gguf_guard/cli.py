"""gguf-guard command line interface."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .checks import GREEN, RED, YELLOW, run_checks
from .parser import GGUFError, parse_gguf
from .readers import HFReader, LocalReader, ReaderError, parse_hf_ref

_ICONS = {GREEN: "🟢", YELLOW: "🟡", RED: "🔴"}
_LABELS = {GREEN: "GREEN — no indicators found",
           YELLOW: "YELLOW — suspicious, review manually",
           RED: "RED — strong malware indicators, do not load"}


def _open_target(target: str):
    if target.startswith("hf:"):
        repo, filename = parse_hf_ref(target)
        return HFReader(repo, filename)
    return LocalReader(target)


def _print_report(report, explain: bool):
    info = report.info
    print(f"Target: {report.target}")
    bits = [f"GGUF v{info.get('gguf_version')}"]
    if info.get("architecture"):
        bits.append(f"arch={info['architecture']}")
    if info.get("model_name"):
        bits.append(f"name={info['model_name']}")
    bits.append(f"tensors={info.get('tensors')}")
    bits.append(f"size={info.get('file_size'):,} bytes")
    print("  " + ", ".join(bits))
    for f in report.findings:
        print(f"{_ICONS[f.severity]} [{f.check}] {f.message}")
        if f.detail and (explain or f.severity != GREEN):
            print(f"     {f.detail}")
    print(f"Verdict: {_ICONS[report.verdict]} {_LABELS[report.verdict]} "
          f"(exit {report.exit_code})")
    if explain:
        print(
            "\nHow to read this: RED = pattern matches known GGUF malware "
            "(appended executable, template telling the model/user to run "
            "commands). YELLOW = unusual but sometimes legitimate; inspect "
            "the detail before loading. GREEN = none of the known "
            "indicators were found; it is not a guarantee of safety."
        )


def cmd_check(args) -> int:
    worst = 0
    reports = []
    for target in args.targets:
        try:
            reader = _open_target(target)
        except (ReaderError, OSError) as e:
            print(f"error: {target}: {e}", file=sys.stderr)
            worst = max(worst, 2)
            continue
        try:
            gguf = parse_gguf(reader)
            report = run_checks(gguf, reader, target)
            if isinstance(reader, HFReader):
                report.info["bytes_fetched"] = reader.bytes_fetched
        except (GGUFError, ReaderError) as e:
            print(f"🔴 [{target}] parse failure: {e}", file=sys.stderr)
            worst = max(worst, 2)
            continue
        finally:
            reader.close()
        reports.append(report)
        worst = max(worst, report.exit_code)
        if not args.json:
            _print_report(report, args.explain)
            if isinstance(reader, HFReader):
                print(f"  (fetched {report.info['bytes_fetched']:,} bytes "
                      f"of {report.info['file_size']:,} via Range requests)")
            print()
    if args.json:
        payload = [r.to_dict() for r in reports]
        print(json.dumps(payload[0] if len(payload) == 1 else payload,
                         indent=2, ensure_ascii=False))
    return worst


def cmd_template(args) -> int:
    try:
        reader = _open_target(args.target)
        gguf = parse_gguf(reader)
    except (ReaderError, GGUFError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        try:
            reader.close()
        except Exception:
            pass
    template = gguf.chat_template
    if template is None:
        print("no tokenizer.chat_template in this file", file=sys.stderr)
        return 1
    print(template)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="gguf-guard",
        description="Scan GGUF model files for malware indicators — "
                    "locally, or on Hugging Face before you download.",
    )
    ap.add_argument("--version", action="version",
                    version=f"gguf-guard {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser(
        "check", help="scan one or more GGUF files (local path or hf:user/repo/file.gguf)")
    p_check.add_argument("targets", nargs="+",
                         help="file.gguf or hf:<user>/<repo>/<file.gguf>")
    p_check.add_argument("--json", action="store_true",
                         help="machine-readable JSON output")
    p_check.add_argument("--explain", action="store_true",
                         help="explain findings and verdicts in plain language")
    p_check.set_defaults(func=cmd_check)

    p_tpl = sub.add_parser("template", help="print the embedded chat template")
    p_tpl.add_argument("target", help="file.gguf or hf:<user>/<repo>/<file.gguf>")
    p_tpl.set_defaults(func=cmd_template)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
