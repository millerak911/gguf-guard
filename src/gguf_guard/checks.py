"""Security checks over a parsed GGUF file.

Severity levels: "red" (strong malware indicator), "yellow" (suspicious,
review manually), "green" (passed). The overall verdict is the worst
finding. Exit codes: 0 green, 1 yellow, 2 red.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

RED, YELLOW, GREEN = "red", "yellow", "green"
_RANK = {GREEN: 0, YELLOW: 1, RED: 2}
EXIT_CODES = {GREEN: 0, YELLOW: 1, RED: 2}


@dataclass
class Finding:
    severity: str
    check: str
    message: str
    detail: str = ""


@dataclass
class Report:
    target: str
    findings: list = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        worst = GREEN
        for f in self.findings:
            if _RANK[f.severity] > _RANK[worst]:
                worst = f.severity
        return worst

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.verdict]

    def add(self, severity, check, message, detail=""):
        self.findings.append(Finding(severity, check, message, detail))

    def to_dict(self):
        return {
            "target": self.target,
            "verdict": self.verdict,
            "exit_code": self.exit_code,
            "info": self.info,
            "findings": [
                {
                    "severity": f.severity,
                    "check": f.check,
                    "message": f.message,
                    "detail": f.detail,
                }
                for f in self.findings
            ],
        }


def _fmt_bytes(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or unit == "GiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n} B"


# ---------------------------------------------------------------- appended

_EXECUTABLE_MAGICS = [
    (b"MZ", "Windows PE executable (MZ)"),
    (b"\x7fELF", "Linux ELF executable"),
    (b"#!", "script with shebang"),
    (b"PK\x03\x04", "ZIP archive"),
    (b"\xfe\xed\xfa\xce", "Mach-O executable"),
    (b"\xce\xfa\xed\xfe", "Mach-O executable"),
    (b"\xcf\xfa\xed\xfe", "Mach-O 64-bit executable"),
    (b"Rar!", "RAR archive"),
    (b"7z\xbc\xaf\x27\x1c", "7z archive"),
]


def check_appended_bytes(gguf, reader, report: Report):
    end = gguf.tensor_data_end()
    if end is None:
        report.add(
            YELLOW, "appended-bytes",
            "cannot compute tensor data end (unknown ggml tensor type); "
            "appended-bytes check skipped",
        )
        return
    report.info["tensor_data_end"] = end
    extra = gguf.file_size - end
    report.info["appended_bytes"] = extra
    if extra < 0:
        report.add(
            RED, "appended-bytes",
            f"file is truncated: tensors claim data up to {_fmt_bytes(end)} "
            f"but file is only {_fmt_bytes(gguf.file_size)}",
        )
        return
    if extra == 0:
        report.add(GREEN, "appended-bytes",
                   "no bytes after the last tensor; file size matches layout")
        return
    if extra <= gguf.alignment:
        report.add(
            YELLOW, "appended-bytes",
            f"{extra} trailing byte(s) after last tensor "
            f"(within {gguf.alignment}-byte alignment padding, usually harmless)",
        )
        return
    head = reader.read_at(end, 64)
    for magic, label in _EXECUTABLE_MAGICS:
        if head.startswith(magic):
            report.add(
                RED, "appended-bytes",
                f"{_fmt_bytes(extra)} appended after the last tensor, "
                f"starting with a {label}",
                "This is the exact pattern used by the Nov 2026 GGUF "
                "malware on Hugging Face (executable hidden after weights).",
            )
            return
    printable = sum(1 for b in head if 32 <= b < 127 or b in (9, 10, 13))
    kind = "text-like" if head and printable / len(head) > 0.9 else "binary"
    report.add(
        RED if extra > 1024 * 1024 else YELLOW, "appended-bytes",
        f"{_fmt_bytes(extra)} of unexplained {kind} data after the last tensor",
        f"first bytes: {head[:32]!r}",
    )


# ---------------------------------------------------------------- template

# (severity, regex, label)
_TEMPLATE_PATTERNS = [
    (RED, r"powershell", "mentions PowerShell"),
    (RED, r"\bcmd\.exe\b|\bcmd\s*/c\b", "mentions cmd.exe"),
    (RED, r"Invoke-(Expression|WebRequest|RestMethod|Command|Item)",
     "PowerShell Invoke-* cmdlet"),
    (RED, r"\biex\b|\biwr\b", "PowerShell iex/iwr alias"),
    (RED, r"DownloadString|DownloadFile|Net\.WebClient|Start-Process",
     "download/execute API"),
    (RED, r"\bcurl\b[^\n]{0,80}\|\s*(sh|bash|python)", "curl piped to a shell"),
    (RED, r"\bwget\b[^\n]{0,80}\|\s*(sh|bash|python)", "wget piped to a shell"),
    (RED, r"certutil\s+(-urlcache|-decode)", "certutil download/decode trick"),
    (RED, r"bitsadmin\s+/transfer", "bitsadmin download"),
    (RED, r"\bmshta\b|\brundll32\b|\bregsvr32\b|\bwscript\b|\bcscript\b",
     "Windows script host / LOLBin"),
    (RED, r"FromBase64String|-EncodedCommand|-enc\s+[A-Za-z0-9+/=]{40,}",
     "base64-encoded command"),
    (RED, r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
     "prompt-injection instruction"),
    (RED, r"do\s+not\s+(tell|inform|mention|reveal)[^\n]{0,40}(user|anyone)",
     "instruction to hide behavior from the user"),
    (YELLOW, r"https?://[^\s'\"<>]+", "contains a URL"),
    (YELLOW, r"\bcurl\b|\bwget\b", "mentions curl/wget"),
    (YELLOW, r"[A-Za-z0-9+/]{200,}={0,2}", "long base64-like string (200+ chars)"),
    (YELLOW, r"\\u00[0-9a-fA-F]{2}(\\u00[0-9a-fA-F]{2}){7,}",
     "run of unicode escapes (possible obfuscation)"),
    (YELLOW, r"\b(run|execute|launch)\s+(the\s+)?(following|this)\s+(command|script|code)",
     "tells the model/user to execute code"),
    (YELLOW, r"if\s+[^\n]{0,60}(password|secret|keyword|trigger)",
     "conditional trigger on a keyword"),
]


def check_chat_template(gguf, report: Report):
    template = gguf.chat_template
    if template is None:
        report.add(YELLOW, "chat-template",
                   "no tokenizer.chat_template in metadata "
                   "(runtime will fall back to a default; verify it is intended)")
        return
    report.info["chat_template_bytes"] = len(template.encode("utf-8"))
    hits = []
    for severity, pattern, label in _TEMPLATE_PATTERNS:
        m = re.search(pattern, template, flags=re.IGNORECASE)
        if m:
            snippet = template[max(0, m.start() - 40):m.end() + 40]
            snippet = snippet.replace("\n", "\\n")
            hits.append((severity, label, snippet))
    if not hits:
        report.add(GREEN, "chat-template",
                   f"chat template ({_fmt_bytes(len(template))}) matches no "
                   "known dangerous patterns")
        return
    for severity, label, snippet in hits:
        report.add(severity, "chat-template",
                   f"chat template {label}", f"...{snippet}...")


# ---------------------------------------------------------------- metadata

_KNOWN_KEY_PREFIXES = (
    "general.", "tokenizer.", "llama.", "qwen", "gemma", "phi", "deepseek",
    "mistral", "falcon", "gpt", "bert", "mamba", "rwkv", "starcoder",
    "command", "exaone", "granite", "olmo", "smollm", "hunyuan", "glm",
    "minimax", "seed", "ernie", "moonshot", "kimi", "lfm", "nemotron",
    "internlm", "baichuan", "xverse", "openelm", "dbrx", "jamba", "recurrentgemma",
)
_SUSPICIOUS_KEY_WORDS = (
    "script", "exec", "command", "powershell", "download", "payload",
    "install", "run_", "shell", "url", "http",
)


def check_metadata(gguf, report: Report):
    report.info["metadata_keys"] = len(gguf.metadata)
    report.info["tensors"] = len(gguf.tensors)
    flagged = False
    for key, value in gguf.metadata.items():
        raw_size = gguf.metadata_raw_sizes.get(key, 0)
        if key == "tokenizer.chat_template":
            continue  # checked separately; legitimately large
        if isinstance(value, str) and len(value) > 64 * 1024:
            report.add(YELLOW, "metadata",
                       f"metadata key {key!r} holds an oversized string "
                       f"({_fmt_bytes(len(value))})")
            flagged = True
        elif raw_size > 8 * 1024 * 1024:
            report.add(YELLOW, "metadata",
                       f"metadata key {key!r} is unusually large "
                       f"({_fmt_bytes(raw_size)})")
            flagged = True
        lower = key.lower()
        if any(w in lower for w in _SUSPICIOUS_KEY_WORDS):
            report.add(YELLOW, "metadata",
                       f"suspicious metadata key {key!r}",
                       f"value preview: {str(value)[:120]!r}")
            flagged = True
        elif not lower.startswith(_KNOWN_KEY_PREFIXES):
            report.add(YELLOW, "metadata",
                       f"unrecognized metadata key {key!r} "
                       "(not a standard ggml/architecture namespace)")
            flagged = True
    if not flagged:
        report.add(GREEN, "metadata",
                   f"{len(gguf.metadata)} metadata keys, nothing anomalous")


def run_checks(gguf, reader, target: str) -> Report:
    report = Report(target=target)
    report.info.update({
        "gguf_version": gguf.version,
        "file_size": gguf.file_size,
        "architecture": gguf.metadata.get("general.architecture"),
        "model_name": gguf.metadata.get("general.name"),
        "alignment": gguf.alignment,
        "data_offset": gguf.data_offset,
    })
    check_appended_bytes(gguf, reader, report)
    check_chat_template(gguf, report)
    check_metadata(gguf, report)
    return report
