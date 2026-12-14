"""Audit exactly the Git index or a committed tree, never local experiment files."""
import argparse
import re
import subprocess
from pathlib import PurePosixPath

ALLOWED = re.compile(
    r"(?:\.gitignore|\.gitattributes|\.env\.example|LICENSE|README\.md|requirements\.txt"
    r"|aero_eval\.py|train_rl\.py|scripts/v5_1_training_source_lock\.json|hooks/pre-commit"
    r"|docs/[\w-]+\.md|scripts/[\w-]+\.ps1|(?:src|scripts|tests|tools)/(?:[\w-]+/)*[\w-]+\.py)"
)
SENSITIVE = re.compile(
    rb"(?<![\w-])(?:sk-[\w-]{20,}|gh[pousr]_\w{25,}|github_pat_[\w]{35,})"
    rb"|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    rb"|(?i:\b[A-Z]:[\\/](?:Users|dyl)[\\/]|/home/[\w.-]+/)"
    rb"|(?im:^[ \t]*(?:DEEPSEEK_API_KEY|OPENAI_API_KEY|GITHUB_TOKEN)[ \t]*=[ \t]*['\"]?[A-Za-z0-9_\-]{16,})"
)
BLOCKED_DIRS = {"outputs", "models", "models_v5", "results", "results_v5",
                "logs", "archive", "data", "tmp", "checkpoints", "artifacts"}


def git(*args):
    return subprocess.check_output(["git", *args])


def audit(revision=None):
    listing = (git("ls-tree", "-rz", revision) if revision else git("ls-files", "-sz"))
    rejected = []
    count = total = 0
    blobs = []
    for entry in listing.rstrip(b"\0").split(b"\0"):
        if not entry:
            continue
        meta, raw_path = entry.split(b"\t", 1)
        path = raw_path.decode("utf-8", errors="replace")
        mode, second, third = meta.split()
        oid = third if revision else second
        count += 1
        if (mode not in {b"100644", b"100755"} or not ALLOWED.fullmatch(path)
                or BLOCKED_DIRS.intersection(part.lower() for part in PurePosixPath(path).parts)
                or (not revision and third != b"0")):
            rejected.append(path)
            continue
        blobs.append((path, oid))

    # Use two Git processes for all files. Reject oversized blobs before reading their content.
    queries = b"".join(oid + b"\n" for _, oid in blobs)
    sizes = subprocess.check_output(
        ["git", "cat-file", "--batch-check=%(objectsize)"], input=queries
    ).splitlines()
    safe = []
    for (path, oid), raw_size in zip(blobs, sizes, strict=True):
        size = int(raw_size)
        total += size
        if size > 1024 * 1024:
            rejected.append(path)
            continue
        safe.append((path, oid, size))
    batch = subprocess.check_output(
        ["git", "cat-file", "--batch"], input=b"".join(oid + b"\n" for _, oid, _ in safe)
    )
    offset = 0
    for path, oid, size in safe:
        header = oid + b" blob " + str(size).encode() + b"\n"
        if not batch.startswith(header, offset):
            raise SystemExit(f"Unexpected Git response for {path}")
        offset += len(header)
        data = batch[offset:offset + size]
        offset += size + 1
        if b"\0" in data or SENSITIVE.search(data):
            rejected.append(path)
    if offset != len(batch):
        raise SystemExit("Incomplete Git blob scan")
    if rejected or not count:
        raise SystemExit("Review rejected paths before publication: " + ", ".join(rejected))
    return count, total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", action="store_true", help="Inspect HEAD instead of the index")
    args = parser.parse_args()
    count, total = audit("HEAD" if args.head else None)
    print(f"Public tree checks passed for {count} files ({total:,} bytes).")
