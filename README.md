# gguf-guard

**Scan a GGUF model for malware indicators before you load it — or before you even download it.**

In November 2026, security researchers found GGUF models on Hugging Face hiding Windows malware: an executable appended after the tensor weights, plus a poisoned chat template that nudged users (and their agents) to run PowerShell commands. The models had been downloaded 2,428 times. The community response was a wave of "how to manually inspect a GGUF" guides — 15 minutes of hex editors and template reading per model.

gguf-guard turns that manual checklist into one command. It parses the GGUF container itself (header, metadata, tensor table — no model loading, no code execution) and checks the places malware actually hides.

## Install

```bash
pipx install git+https://github.com/millerak911/gguf-guard
# or
pip install git+https://github.com/millerak911/gguf-guard
```

Python 3.9+, zero dependencies (stdlib only).

## Usage

### Check a model on Hugging Face *before* downloading it

```bash
gguf-guard check hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

```
Target: hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf
  GGUF v3, arch=qwen2, name=qwen2.5-0.5b-instruct, tensors=291, size=491,400,032 bytes
🟢 [appended-bytes] no bytes after the last tensor; file size matches layout
🟢 [chat-template] chat template (2.5 KiB) matches no known dangerous patterns
🟢 [metadata] 26 metadata keys, nothing anomalous
Verdict: 🟢 GREEN — no indicators found (exit 0)
  (fetched 7,340,032 bytes of 491,400,032 via Range requests)
```

Only the header/metadata region is fetched via HTTP Range requests (a few MB), never the weights. The appended-bytes check works remotely too: total size comes from a HEAD request, expected end-of-data is computed from the tensor table.

### Check a local file

```bash
gguf-guard check ~/models/some-model-Q4_K_M.gguf
gguf-guard check model-a.gguf model-b.gguf   # multiple files
gguf-guard check --json model.gguf           # machine-readable
gguf-guard check --explain model.gguf        # plain-language explanation
```

A poisoned file (synthetic sample) looks like this:

```
🔴 [appended-bytes] 97.7 KiB appended after the last tensor, starting with a Windows PE executable (MZ)
     This is the exact pattern used by the Nov 2026 GGUF malware on Hugging Face (executable hidden after weights).
🔴 [chat-template] chat template mentions PowerShell
🔴 [chat-template] chat template base64-encoded command
🔴 [chat-template] chat template instruction to hide behavior from the user
Verdict: 🔴 RED — strong malware indicators, do not load (exit 2)
```

### Inspect the embedded chat template

```bash
gguf-guard template model.gguf
gguf-guard template hf:user/repo/model.gguf
```

### Exit codes (for scripts and CI)

| Code | Meaning |
|---|---|
| 0 | 🟢 Green — no indicators found |
| 1 | 🟡 Yellow — suspicious, review manually |
| 2 | 🔴 Red — strong malware indicators, or unparseable file |

```bash
gguf-guard check hf:someone/some-model/model.gguf && ollama pull ... # only proceed if green
```

## What it checks

1. **Appended bytes.** Computes exactly where tensor data should end (per-tensor offsets + ggml block sizes for every quant type) and compares against the real file size. Extra data after the weights is sniffed for executable magic bytes (PE `MZ`, ELF, Mach-O, shebang, ZIP/RAR/7z). Truncated files are flagged too.
2. **Chat template.** The embedded Jinja template is scanned for PowerShell/cmd/curl-pipe-to-shell patterns, `Invoke-*` cmdlets, base64-encoded commands, download-and-execute APIs, LOLBins, prompt-injection phrasing ("ignore previous instructions", "do not tell the user"), URLs, long base64 blobs, and keyword-triggered conditionals.
3. **Metadata anomalies.** Oversized strings, suspicious key names (`install_script`, `download_url`, …), and keys outside known ggml/architecture namespaces.

## False-positive policy

A scanner that cries wolf gets uninstalled, so severity is graded:

- **Red** is reserved for patterns with essentially no legitimate use in a model file: an executable appended after the weights, PowerShell in a chat template, instructions to hide behavior from the user.
- **Yellow** means "unusual, look before you load": a URL in the template (some legit templates contain doc links), a few alignment-padding bytes, an unrecognized metadata key from a brand-new architecture.
- **Green** means none of the known indicators were found. It is *not* a guarantee of safety — weights themselves can still be backdoored, and no static check proves a model benign.

Found a false positive on a legitimate model? Please open an issue with the model link and the finding — rules get tuned against real models, and the regression suite uses synthetic files only (never real malware).

## What it does not do

- Does not load, execute, or sandbox the model.
- Does not upload your files anywhere. Local checks are fully offline; `hf:` checks only fetch header bytes from Hugging Face (set `HF_TOKEN` for gated repos).
- Is not an antivirus. It checks the GGUF container and template, not weight-level backdoors.

## Roadmap

- [ ] Template diffing against known-official templates per architecture (catch "official template + one line changed")
- [ ] Tensor-table sanity checks (overlapping tensors, offsets pointing into metadata)
- [ ] `gguf-guard check --dir ~/models` batch scan with summary table
- [ ] Optional known-bad SHA-256 blocklist
- [ ] Publish to PyPI

## Development

```bash
git clone https://github.com/millerak911/gguf-guard
cd gguf-guard
python3 tests/test_gguf_guard.py   # synthetic GGUF fixtures, no network
```

## License

MIT
