#!/usr/bin/env python3
"""
repo_context_dump.py

Create a code tree + concatenate code files into a single context file:

# path/to/file.ext

<file contents>

Supports:
- start path (default: current working directory)
- excluding folders
- include/exclude patterns
- include extensions
- max file size
- optional tree header
"""

from __future__ import annotations

import argparse
import fnmatch
import os
from pathlib import Path
from typing import Iterable, List, Optional, Tuple


DEFAULT_TEXT_EXTS = {
    # Common code
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".kt", ".go", ".rs", ".c", ".cpp", ".h", ".hpp",
    ".cs", ".php", ".rb", ".swift", ".m", ".mm",
    # Web
    ".html", ".css", ".scss", ".sass", ".less",
    # Config / infra
    ".json", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".env",
    ".dockerfile",  # not standard ext, but some people use it
    # Docs
    ".md", ".txt", ".rst",
    # Data-ish (sometimes useful for context)
    ".sql", ".graphql", ".gql",
}

DEFAULT_EXCLUDE_DIRS = {
    ".git", ".hg", ".svn",
    "node_modules", "dist", "build", "out", ".next", ".nuxt",
    ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".idea", ".vscode",
    "coverage", ".coverage",
    "target",  # rust/java builds sometimes
}


def is_binary_file(path: Path, sniff_bytes: int = 4096) -> bool:
    """
    Heuristic: if NUL byte appears in first chunk, treat as binary.
    """
    try:
        with path.open("rb") as f:
            chunk = f.read(sniff_bytes)
        return b"\x00" in chunk
    except OSError:
        return True


def should_exclude_path(
    rel_path: str,
    exclude_globs: List[str],
) -> bool:
    """
    Exclude based on glob patterns against posix-style relative path.
    """
    rp = rel_path.replace(os.sep, "/")
    for pat in exclude_globs:
        if fnmatch.fnmatch(rp, pat):
            return True
    return False


def build_tree_lines(root: Path, files: List[Path]) -> List[str]:
    """
    Create a simple tree representation based on the selected files.
    """
    # Build nested dict
    tree = {}
    for f in files:
        parts = f.relative_to(root).parts
        cur = tree
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur.setdefault("__files__", []).append(parts[-1])

    lines: List[str] = [str(root.resolve())]
    def walk(node: dict, prefix: str = ""):
        dirs = sorted([k for k in node.keys() if k not in ("__files__",)])
        file_list = sorted(node.get("__files__", []))

        items: List[Tuple[str, bool]] = [(d, True) for d in dirs] + [(f, False) for f in file_list]
        for i, (name, is_dir) in enumerate(items):
            last = (i == len(items) - 1)
            branch = "└── " if last else "├── "
            lines.append(prefix + branch + name)
            if is_dir:
                ext_prefix = "    " if last else "│   "
                walk(node[name], prefix + ext_prefix)

    walk(tree)
    return lines


def iter_files(
    start: Path,
    exclude_dirs: set[str],
    exclude_globs: List[str],
) -> Iterable[Path]:
    """
    Walk filesystem and yield file paths, excluding directories and glob patterns.
    """
    for dirpath, dirnames, filenames in os.walk(start):
        # prune dirs
        dirnames[:] = [d for d in dirnames if d not in exclude_dirs]
        # sort for stable output
        dirnames.sort()
        filenames.sort()

        for fn in filenames:
            p = Path(dirpath) / fn
            rel = str(p.relative_to(start))
            if should_exclude_path(rel, exclude_globs):
                continue
            yield p


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Dump repository code into a single context file for LLM/code agents."
    )
    ap.add_argument(
        "--start",
        default=".",
        help="Start directory (default: current directory).",
    )
    ap.add_argument(
        "--out",
        default="repo_context.txt",
        help="Output file path (default: repo_context.txt).",
    )
    ap.add_argument(
        "--exclude-dir",
        action="append",
        default=[],
        help="Directory name to exclude (repeatable). Example: --exclude-dir dist",
    )
    ap.add_argument(
        "--exclude",
        action="append",
        default=[],
        help=(
            "Exclude glob pattern(s) against relative paths (repeatable). "
            "Examples: --exclude '**/*.min.js' --exclude 'docs/**'"
        ),
    )
    ap.add_argument(
        "--ext",
        action="append",
        default=[],
        help=(
            "File extensions to include (repeatable). Example: --ext .py --ext .ts "
            "(default: common code+config+docs extensions)."
        ),
    )
    ap.add_argument(
        "--max-bytes",
        type=int,
        default=1_000_000,
        help="Skip files larger than this many bytes (default: 1,000,000).",
    )
    ap.add_argument(
        "--no-tree",
        action="store_true",
        help="Do not include a tree header at the top.",
    )
    ap.add_argument(
        "--absolute-paths",
        action="store_true",
        help="Use absolute file paths in headers instead of paths relative to --start.",
    )
    ap.add_argument(
        "--encoding",
        default="utf-8",
        help="Text encoding to use when reading files (default: utf-8).",
    )

    args = ap.parse_args()

    start = Path(args.start).resolve()
    if not start.exists() or not start.is_dir():
        raise SystemExit(f"--start must be an existing directory: {start}")

    out_path = Path(args.out).resolve()
    include_exts = set(e if e.startswith(".") else f".{e}" for e in (args.ext or []))
    if not include_exts:
        include_exts = set(DEFAULT_TEXT_EXTS)

    exclude_dirs = set(DEFAULT_EXCLUDE_DIRS) | set(args.exclude_dir)

    selected: List[Path] = []
    skipped = {
        "binary": 0,
        "too_large": 0,
        "ext_mismatch": 0,
        "read_error": 0,
    }

    for p in iter_files(start, exclude_dirs, args.exclude):
        # skip output file if it sits inside start
        try:
            if p.resolve() == out_path:
                continue
        except OSError:
            pass

        if p.is_symlink():
            # avoid surprises / loops; you can change this if you prefer following symlinks
            continue

        if p.suffix.lower() not in include_exts:
            skipped["ext_mismatch"] += 1
            continue

        try:
            size = p.stat().st_size
        except OSError:
            skipped["read_error"] += 1
            continue

        if size > args.max_bytes:
            skipped["too_large"] += 1
            continue

        if is_binary_file(p):
            skipped["binary"] += 1
            continue

        selected.append(p)

    selected.sort(key=lambda x: str(x.relative_to(start)).replace(os.sep, "/"))

    # Write output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as out:
        if not args.no_tree:
            tree_lines = build_tree_lines(start, selected)
            out.write("# Repository tree\n\n")
            out.write("```\n")
            out.write("\n".join(tree_lines))
            out.write("\n```\n\n")

        out.write("# Dump summary\n\n")
        out.write(f"- Start: {start}\n")
        out.write(f"- Files included: {len(selected)}\n")
        out.write(f"- Extensions: {', '.join(sorted(include_exts))}\n")
        out.write(f"- Excluded dir names: {', '.join(sorted(exclude_dirs))}\n")
        if args.exclude:
            out.write(f"- Excluded globs: {', '.join(args.exclude)}\n")
        out.write(
            "- Skipped: "
            f"binary={skipped['binary']}, "
            f"too_large={skipped['too_large']}, "
            f"ext_mismatch={skipped['ext_mismatch']}, "
            f"read_error={skipped['read_error']}\n\n"
        )

        for p in selected:
            try:
                content = p.read_text(encoding=args.encoding, errors="replace")
            except OSError:
                skipped["read_error"] += 1
                continue

            header_path = str(p.resolve()) if args.absolute_paths else str(p.relative_to(start))
            header_path = header_path.replace(os.sep, "/")

            out.write(f"# {header_path}\n\n")
            out.write(content)
            if not content.endswith("\n"):
                out.write("\n")
            out.write("\n")  # extra blank line between files

    print(f"Wrote {len(selected)} files into: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
