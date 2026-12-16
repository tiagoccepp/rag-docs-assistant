"""Static repository scan to prevent accidental secret or credential commits."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "dist",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
}

EXCLUDED_FILES = {
    "check_secrets.py",
    "package-lock.json",
}

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openai_or_litellm_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{25,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{15,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    (
        "hardcoded_bearer_token",
        re.compile(r"(?i)authorization['\"]?\s*[:=]\s*['\"]Bearer\s+[A-Za-z0-9._-]{24,}['\"]"),
    ),
]


def scan_repository(root: Path = ROOT) -> list[str]:
    findings: list[str] = []
    for path in root.rglob("*"):
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        if not path.is_file() or path.name in EXCLUDED_FILES:
            continue
        if path.suffix in {".png", ".jpg", ".jpeg", ".gif", ".ico", ".db", ".woff2", ".pdf"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        rel = path.relative_to(root).as_posix()
        for line_no, line in enumerate(text.splitlines(), start=1):
            if "secret-scan:allow" in line:
                continue
            for label, pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    findings.append(f"{rel}:{line_no} matched {label}")
    return findings


def main() -> int:
    findings = scan_repository()
    if findings:
        print("Secret scan failed:")
        for item in findings:
            print(f"  - {item}")
        return 1
    print("Secret scan clean: 0 findings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
