from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from leaf_femnist_converter import convert_femnist_raw_to_leaf_json


LEAF_REPO_URL = "https://github.com/TalwalkarLab/leaf.git"
LEAF_DATASETS = {"femnist", "sent140", "shakespeare"}

LEAF_PREPROCESS_PARAMS = {
    "femnist": {
        "default": ["-s", "niid", "--sf", "0.2", "-k", "0", "-t", "sample"],
        "full": ["-s", "niid", "--sf", "1.0", "-k", "0", "-t", "sample"],
    },
    "sent140": {
        "default": ["-s", "niid", "--sf", "0.2", "-k", "0", "-t", "sample"],
        "full": ["-s", "niid", "--sf", "1.0", "-k", "0", "-t", "sample"],
    },
    "shakespeare": {
        "default": ["-s", "niid", "--sf", "0.05", "-k", "0", "-t", "sample"],
        "full": ["-s", "niid", "--sf", "1.0", "-k", "0", "-t", "sample"],
    },
}

SAFE_PREPROCESS_PACKAGES = [
    "numpy>=1.26",
    "pillow",
    "pandas",
    "scipy",
    "tqdm",
]

FEMNIST_RESET_DIRS = ("rem_user_data", "sampled_data", "train", "test")


class SetupLeafError(Exception):
    pass


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve_leaf_root(raw_leaf_root: str) -> Path:
    p = Path(raw_leaf_root)
    if p.is_absolute():
        return p.resolve()
    return (_repo_root() / p).resolve()


def _print_header(msg: str) -> None:
    print(f"\n== {msg} ==")


def run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    capture_output: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            check=False,
            text=True,
            capture_output=capture_output,
        )
    except FileNotFoundError as e:
        raise SetupLeafError(
            f"Required executable was not found while running: {' '.join(cmd)}"
        ) from e

    if check and proc.returncode != 0:
        if capture_output:
            raise SetupLeafError(
                f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}\n"
                f"cwd: {cwd}\n"
                f"stdout:\n{proc.stdout}\n"
                f"stderr:\n{proc.stderr}"
            )
        raise SetupLeafError(
            f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}\n"
            f"cwd: {cwd}"
        )
    return proc


def ensure_leaf_repo(leaf_root: Path) -> Path:
    leaf_repo_path = leaf_root / ".leaf_repo"
    if leaf_repo_path.exists():
        print(f"LEAF repository already exists at {leaf_repo_path}")
        return leaf_repo_path

    leaf_root.mkdir(parents=True, exist_ok=True)
    print(f"Cloning LEAF repository to {leaf_repo_path}...")
    run(["git", "clone", LEAF_REPO_URL, str(leaf_repo_path)])
    return leaf_repo_path


def _python_version_tuple() -> tuple[int, int]:
    return sys.version_info.major, sys.version_info.minor


def install_leaf_python_requirements(leaf_repo: Path, *, install_full_leaf: bool = False) -> None:
    _print_header("Installing LEAF Python requirements")

    python_exe = Path(sys.executable).resolve()
    req_file = leaf_repo / "requirements.txt"
    pyver = _python_version_tuple()

    print(f"Using Python: {python_exe}")
    print(f"Detected Python version: {pyver[0]}.{pyver[1]}")

    if install_full_leaf and req_file.exists() and pyver <= (3, 9):
        print(f"Installing full LEAF requirements from: {req_file}")
        run([str(python_exe), "-m", "pip", "install", "-r", str(req_file)])
        return

    if install_full_leaf and pyver > (3, 9):
        print("Full LEAF requirements requested, but skipped because they are incompatible with modern Python.")
        print("Falling back to preprocessing-only dependencies.")

    if req_file.exists():
        print(f"Found LEAF requirements file at: {req_file}")
        print("Skipping old pinned requirements and installing a modern preprocessing subset instead.")

    run([str(python_exe), "-m", "pip", "install", *SAFE_PREPROCESS_PACKAGES])


def _dataset_work_dir(leaf_repo: Path, dataset: str) -> Path:
    work_dir = leaf_repo / "data" / dataset
    if not work_dir.exists():
        raise SetupLeafError(f"Expected LEAF dataset directory was not found: {work_dir}")
    return work_dir


def _find_bash_executable() -> str:
    candidates = [
        shutil.which("bash"),
        shutil.which("git-bash"),
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
        r"C:\Program Files (x86)\Git\usr\bin\bash.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return str(candidate)

    if os.name == "nt":
        raise SetupLeafError(
            "Could not find bash.exe. Install Git for Windows or add bash to PATH."
        )
    raise SetupLeafError("Could not find bash on PATH.")


def _build_bash_env(bash_exe: str) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    bash_path = Path(bash_exe).resolve()
    extra_paths: list[str] = []

    if os.name == "nt":
        git_root = bash_path.parent.parent
        candidates = [
            bash_path.parent,
            git_root / "usr" / "bin",
            git_root / "mingw64" / "bin",
            git_root / "cmd",
        ]
        for p in candidates:
            if p.exists():
                extra_paths.append(str(p))

    if extra_paths:
        env["PATH"] = os.pathsep.join(extra_paths + [env.get("PATH", "")])

    return env


def check_shell_tool(bash_exe: str, env: dict[str, str], tool: str) -> bool:
    proc = run(
        [bash_exe, "-lc", f"command -v {tool} >/dev/null 2>&1 && echo OK || echo MISSING"],
        env=env,
        capture_output=True,
    )
    result = (proc.stdout or "").strip()
    print(f"{tool}: {result}")
    return result == "OK"


def verify_shell_tools(bash_exe: str, env: dict[str, str]) -> None:
    _print_header("Checking shell prerequisites")

    bash_ok = check_shell_tool(bash_exe, env, "bash")
    unzip_ok = check_shell_tool(bash_exe, env, "unzip")
    curl_ok = check_shell_tool(bash_exe, env, "curl")
    wget_ok = check_shell_tool(bash_exe, env, "wget")

    if not bash_ok:
        raise SetupLeafError("bash is not available inside the shell environment.")
    if not unzip_ok:
        raise SetupLeafError(
            "Missing required shell tool 'unzip' inside bash environment.\n"
            "Make sure it is installed and visible to Git Bash / Unix shell."
        )
    if not curl_ok and not wget_ok:
        raise SetupLeafError(
            "Neither 'wget' nor 'curl' is available inside bash environment.\n"
            "Install one of them so LEAF can download dataset archives."
        )


def _count_jsons(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for _ in path.rglob("*.json"))


def _copy_tree_json_only(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    copied = 0
    for src_file in sorted(src.rglob("*.json")):
        rel = src_file.relative_to(src)
        dst_file = dst / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        copied += 1

    if copied == 0:
        raise SetupLeafError(f"No JSON shards found under {src}")


def _debug_dump_leaf_dirs(dataset_dir: Path) -> None:
    data_dir = dataset_dir / "data"
    for p in [
        data_dir,
        data_dir / "raw_data",
        data_dir / "raw_data" / "by_class",
        data_dir / "raw_data" / "by_write",
        data_dir / "intermediate",
        data_dir / "all_data",
        data_dir / "rem_user_data",
        data_dir / "sampled_data",
        data_dir / "train",
        data_dir / "test",
    ]:
        exists = p.exists()
        json_count = _count_jsons(p) if exists else 0
        print(f"  {p} | exists={exists} | json_count={json_count}")


def reset_femnist_rerun_dirs(dataset_dir: Path) -> None:
    _print_header("Resetting FEMNIST rerun directories")
    data_dir = dataset_dir / "data"
    for name in FEMNIST_RESET_DIRS:
        p = data_dir / name
        if p.exists():
            print(f"Removing: {p}")
            shutil.rmtree(p)


SHAKESPEARE_RESET_DIRS = ("rem_user_data", "sampled_data", "train", "test")


def reset_shakespeare_rerun_dirs(dataset_dir: Path) -> None:
    _print_header("Resetting Shakespeare rerun directories")
    data_dir = dataset_dir / "data"
    for name in SHAKESPEARE_RESET_DIRS:
        p = data_dir / name
        if p.exists():
            print(f"Removing: {p}")
            shutil.rmtree(p)


def patch_wget_to_curl(get_data_script: Path) -> None:
    _print_header("Patching LEAF get_data.sh (wget -> curl fallback)")

    original = get_data_script.read_text(encoding="utf-8")

    if "wget" not in original:
        print("No wget usage found. Skipping patch.")
        return

    lines = original.splitlines()
    patched_lines: list[str] = []
    changed = 0

    for line in lines:
        stripped = line.strip()

        if not stripped or stripped.startswith("#") or "wget" not in stripped:
            patched_lines.append(line)
            continue

        indent = line[: len(line) - len(line.lstrip())]

        m = re.search(r"\bwget\b\s+(?P<url>\S+)\s+-O\s+(?P<outfile>\S+)", stripped)
        if m:
            url = m.group("url")
            outfile = m.group("outfile")
            patched_lines.append(f"{indent}curl -L {url} -o {outfile}")
            changed += 1
            continue

        m = re.search(r"\bwget\b\s+(?P<opts>.+?)\s+-O\s+(?P<outfile>\S+)\s+(?P<url>\S+)", stripped)
        if m:
            url = m.group("url")
            outfile = m.group("outfile")
            patched_lines.append(f"{indent}curl -L {url} -o {outfile}")
            changed += 1
            continue

        m = re.search(r"\bwget\b\s+(?P<url>\S+)", stripped)
        if m:
            url = m.group("url")
            patched_lines.append(f"{indent}curl -L {url} -O")
            changed += 1
            continue

        patched_lines.append(line)

    if changed == 0:
        print("wget lines were found but no safe rewrite pattern matched. Leaving file unchanged.")
        return

    backup = get_data_script.with_suffix(get_data_script.suffix + ".bak")
    if not backup.exists():
        backup.write_text(original, encoding="utf-8")
        print(f"Backup written to: {backup}")

    patched = "\n".join(patched_lines) + ("\n" if original.endswith("\n") else "")
    get_data_script.write_text(patched, encoding="utf-8")
    print(f"Patched {changed} wget line(s) to curl.")


def ensure_femnist_raw_data(dataset_dir: Path, bash_exe: str, env: dict[str, str]) -> None:
    raw_by_class = dataset_dir / "data" / "raw_data" / "by_class"
    raw_by_write = dataset_dir / "data" / "raw_data" / "by_write"
    if raw_by_class.exists() and raw_by_write.exists():
        print("FEMNIST raw data already present.")
        return

    _print_header("Fetching FEMNIST raw data")
    get_data_script = dataset_dir / "preprocess" / "get_data.sh"
    if not get_data_script.exists():
        raise SetupLeafError(f"Missing LEAF FEMNIST get_data script: {get_data_script}")

    wget_ok = check_shell_tool(bash_exe, env, "wget")
    curl_ok = check_shell_tool(bash_exe, env, "curl")

    if not wget_ok:
        if not curl_ok:
            raise SetupLeafError(
                "FEMNIST raw data is missing and neither wget nor curl is available in bash."
            )
        patch_wget_to_curl(get_data_script)

    print(f"Running: {get_data_script.name}")
    run([bash_exe, get_data_script.name], cwd=dataset_dir / "preprocess", env=env)

    if not raw_by_class.exists() or not raw_by_write.exists():
        raise SetupLeafError(
            "LEAF FEMNIST raw download/extraction did not complete.\n"
            f"Missing expected directories:\n"
            f"  {raw_by_class}\n"
            f"  {raw_by_write}\n"
            "This means the upstream LEAF fetch step failed even after auto-running get_data.sh."
        )


def ensure_shakespeare_raw_data(dataset_dir: Path, bash_exe: str, env: dict[str, str]) -> None:
    raw_data_dir = dataset_dir / "data" / "raw_data"
    if raw_data_dir.exists() and (raw_data_dir / "raw_data.txt").exists():
        print("Shakespeare raw data already present.")
        return

    _print_header("Fetching Shakespeare raw data")
    get_data_script = dataset_dir / "preprocess" / "get_data.sh"
    if not get_data_script.exists():
        raise SetupLeafError(f"Missing LEAF Shakespeare get_data script: {get_data_script}")

    wget_ok = check_shell_tool(bash_exe, env, "wget")
    curl_ok = check_shell_tool(bash_exe, env, "curl")

    if not wget_ok:
        if not curl_ok:
            raise SetupLeafError(
                "Shakespeare raw data is missing and neither wget nor curl is available in bash."
            )
        patch_wget_to_curl(get_data_script)

    print(f"Running: {get_data_script.name}")
    run([bash_exe, get_data_script.name], cwd=dataset_dir / "preprocess", env=env)

    expected_file = raw_data_dir / "raw_data.txt"
    if not expected_file.exists():
        raise SetupLeafError(
            "LEAF Shakespeare raw download/extraction did not complete.\n"
            f"Missing expected file:\n"
            f"  {expected_file}\n"
            "This means the upstream LEAF fetch step failed even after auto-running get_data.sh."
        )


def ensure_sent140_raw_data(dataset_dir: Path, leaf_root: Path, bash_exe: str, env: dict[str, str]) -> None:
    raw_data_dir = dataset_dir / "data" / "raw_data"
    training_csv = raw_data_dir / "training.csv"
    test_csv = raw_data_dir / "test.csv"

    if raw_data_dir.exists() and training_csv.exists() and test_csv.exists():
        print("sent140 raw data already present.")
        return

    _print_header("Fetching sent140 raw data")
    get_data_script = dataset_dir / "preprocess" / "get_data.sh"
    if not get_data_script.exists():
        raise SetupLeafError(f"Missing LEAF sent140 get_data script: {get_data_script}")

    wget_ok = check_shell_tool(bash_exe, env, "wget")
    curl_ok = check_shell_tool(bash_exe, env, "curl")

    if not wget_ok:
        if not curl_ok:
            raise SetupLeafError(
                "sent140 raw data is missing and neither wget nor curl is available in bash."
            )
        patch_wget_to_curl(get_data_script)

    print(f"Running: {get_data_script.name}")
    run([bash_exe, get_data_script.name], cwd=dataset_dir / "preprocess", env=env)

    if not training_csv.exists() or not test_csv.exists():
        raise SetupLeafError(
            "LEAF sent140 raw download/extraction did not complete.\n"
            f"Missing expected files:\n"
            f"  {training_csv}\n"
            f"  {test_csv}\n"
            "This means the upstream LEAF fetch step failed even after auto-running get_data.sh."
        )

    _print_header("Generating GloVe embeddings for sent140")
    get_embs_script = leaf_root / ".leaf_repo" / "models" / "sent140" / "get_embs.sh"
    if get_embs_script.exists():
        patch_wget_to_curl(get_embs_script)
        print(f"Running: {get_embs_script.name}")
        run(["bash", str(get_embs_script)], cwd=get_embs_script.parent, env=env)

    embs_json = leaf_root / "sent140" / "embs.json"
    if not embs_json.exists():
        embs_json = leaf_root / ".leaf_repo" / "models" / "sent140" / "embs.json"

    if not embs_json.exists():
        print("Warning: GloVe embeddings (embs.json) not found. Model will use random embeddings.")


def _copy_processed_leaf_data(dataset: str, leaf_repo: Path, leaf_root: Path) -> Path:
    src_dataset_dir = leaf_repo / "data" / dataset / "data"
    src_train = src_dataset_dir / "train"
    src_test = src_dataset_dir / "test"

    train_json_count = _count_jsons(src_train)
    test_json_count = _count_jsons(src_test)

    if train_json_count == 0 or test_json_count == 0:
        _debug_dump_leaf_dirs(leaf_repo / "data" / dataset)
        raise SetupLeafError(
            f"LEAF preprocessing finished, but train/test JSON shards were not generated.\n"
            f"train_json_count={train_json_count}, test_json_count={test_json_count}\n"
            f"Expected JSON files under:\n"
            f"  {src_train}\n"
            f"  {src_test}"
        )

    dst_dataset_dir = leaf_root / dataset / "data"
    dst_dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    _copy_tree_json_only(src_train, dst_dataset_dir / "train")
    _copy_tree_json_only(src_test, dst_dataset_dir / "test")
    return dst_dataset_dir


def _fallback_convert_femnist(leaf_repo: Path, leaf_root: Path, *, seed: int, use_class_mode: bool = False, min_samples_per_user: int = 10) -> Path:
    _print_header("Falling back to internal Python FEMNIST converter")

    dataset_dir = leaf_repo / "data" / "femnist"
    raw_root = dataset_dir / "data" / "raw_data"
    output_root = leaf_root / "femnist" / "data"

    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    shard_size = 5 if use_class_mode else 100

    stats = convert_femnist_raw_to_leaf_json(
        raw_root=raw_root,
        output_root=output_root,
        train_frac=0.9,
        seed=seed,
        shard_size=shard_size,
        min_samples_per_user=min_samples_per_user,
        use_class_mode=use_class_mode,
    )

    print("Internal converter finished.")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    if _count_jsons(output_root / "train") == 0 or _count_jsons(output_root / "test") == 0:
        raise SetupLeafError("Internal FEMNIST converter ran, but no train/test JSON shards were produced.")

    return output_root


def run_leaf_preprocess(
    dataset: str,
    leaf_repo: Path,
    leaf_root: Path,
    *,
    seed: int = 0,
    use_class_mode: bool = False,
    min_samples_per_user: int = 10,
    full_dataset: bool = False,
) -> Path:
    mode = "full" if full_dataset else "default"
    params = LEAF_PREPROCESS_PARAMS.get(dataset, {}).get(mode)
    if not params:
        raise SetupLeafError(f"No preprocessing parameters defined for dataset: {dataset}, mode: {mode}")

    data_dir = leaf_root / dataset / "data"
    if _count_jsons(data_dir / "train") > 0 and _count_jsons(data_dir / "test") > 0:
        print(f"Dataset {dataset} already preprocessed at {data_dir}")
        return data_dir

    work_dir = _dataset_work_dir(leaf_repo, dataset)
    preprocess_script = work_dir / "preprocess.sh"
    if not preprocess_script.exists():
        raise SetupLeafError(f"Preprocessing script not found: {preprocess_script}")

    bash_exe = _find_bash_executable()
    env = _build_bash_env(bash_exe)

    verify_shell_tools(bash_exe, env)

    if dataset == "femnist":
        ensure_femnist_raw_data(work_dir, bash_exe, env)
        reset_femnist_rerun_dirs(work_dir)
    elif dataset == "shakespeare":
        ensure_shakespeare_raw_data(work_dir, bash_exe, env)
        if full_dataset:
            reset_shakespeare_rerun_dirs(work_dir)
    elif dataset == "sent140":
        ensure_sent140_raw_data(work_dir, leaf_root, bash_exe, env)

    _print_header(f"Running LEAF preprocessing for {dataset} (mode: {mode})")
    print(f"working directory: {work_dir}")
    print(f"bash executable: {bash_exe}")
    print(f"command: {preprocess_script.name} {' '.join(params)}")

    proc = run([bash_exe, preprocess_script.name, *params], cwd=work_dir, env=env, check=False)

    if proc.returncode == 0:
        try:
            return _copy_processed_leaf_data(dataset, leaf_repo, leaf_root)
        except SetupLeafError as e:
            print(f"Official LEAF preprocessing did not produce usable JSON shards: {e}")
    else:
        print(f"Official LEAF preprocessing exited with code {proc.returncode}.")

    if dataset == "femnist":
        return _fallback_convert_femnist(
            leaf_repo, 
            leaf_root, 
            seed=seed,
            use_class_mode=use_class_mode,
            min_samples_per_user=min_samples_per_user,
        )

    raise SetupLeafError(
        f"Official LEAF preprocessing failed for dataset '{dataset}', and no Python fallback exists for it."
    )


def cleanup_leaf_repo(leaf_repo: Path) -> None:
    if not leaf_repo.exists():
        return
    try:
        shutil.rmtree(leaf_repo)
        print(f"Cleaned up temporary LEAF repo at {leaf_repo}")
    except PermissionError as e:
        raise SetupLeafError(
            f"Could not remove LEAF repo at {leaf_repo} due to a file lock.\n"
            f"Please delete it manually after all git/bash processes are closed.\n"
            f"Original error: {e}"
        ) from e


def setup_leaf_dataset(
    dataset: str,
    leaf_root: str,
    *,
    clean_repo: bool = False,
    install_full_leaf: bool = False,
    seed: int = 0,
    use_class_mode: bool = False,
    min_samples_per_user: int = 10,
    full_dataset: bool = False,
) -> None:
    dataset = dataset.strip().lower()
    leaf_root_path = _resolve_leaf_root(leaf_root)

    if dataset not in LEAF_DATASETS:
        raise SetupLeafError(f"Unknown dataset '{dataset}'. Supported: {sorted(LEAF_DATASETS)}")

    target_data_dir = leaf_root_path / dataset / "data"
    if _count_jsons(target_data_dir / "train") > 0 and _count_jsons(target_data_dir / "test") > 0:
        if full_dataset:
            print(f"Dataset {dataset} already set up at {target_data_dir}")
            print(f"  full_dataset=True: deleting existing data to reprocess...")
            shutil.rmtree(target_data_dir)
        else:
            print(f"Dataset {dataset} already set up at {target_data_dir}")
            print(f"  train JSON shards: {_count_jsons(target_data_dir / 'train')}")
            print(f"  test JSON shards: {_count_jsons(target_data_dir / 'test')}")
            return

    _print_header(f"Setting up LEAF dataset: {dataset}")
    print(f"project root: {_repo_root()}")
    print(f"leaf_root: {leaf_root_path}")
    print(f"full_dataset: {full_dataset}")
    print(f"use_class_mode: {use_class_mode}")
    print(f"min_samples_per_user: {min_samples_per_user}")

    leaf_repo = ensure_leaf_repo(leaf_root_path)
    install_leaf_python_requirements(leaf_repo, install_full_leaf=install_full_leaf)

    try:
        target_data_dir = run_leaf_preprocess(
            dataset,
            leaf_repo,
            leaf_root_path,
            seed=seed,
            use_class_mode=use_class_mode,
            min_samples_per_user=min_samples_per_user,
            full_dataset=full_dataset,
        )
    except Exception:
        print(f"\nLEAF repo preserved at {leaf_repo} for inspection.")
        raise

    if clean_repo:
        cleanup_leaf_repo(leaf_repo)

    _print_header("Setup complete")
    print(f"Data location: {target_data_dir}")
    print(f"Train JSON shards: {_count_jsons(target_data_dir / 'train')}")
    print(f"Test JSON shards: {_count_jsons(target_data_dir / 'test')}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and preprocess a LEAF dataset.")
    parser.add_argument("--dataset", type=str, required=True, choices=sorted(LEAF_DATASETS))
    parser.add_argument(
        "--leaf_root",
        type=str,
        default="data/leaf",
        help="Resolved relative to project root by default.",
    )
    parser.add_argument("--clean_repo", action="store_true")
    parser.add_argument(
        "--install_full_leaf",
        action="store_true",
        help="Attempt to install LEAF's original full requirements file on older Python versions.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed used by the internal FEMNIST fallback converter.",
    )
    parser.add_argument(
        "--use_class_mode",
        action="store_true",
        default=False,
        help="Use class-based splitting (by_class) instead of writer-based (by_write). Default: False",
    )
    parser.add_argument(
        "--min_samples",
        type=int,
        default=10,
        help="Minimum samples per class/user to keep. Default: 10",
    )
    parser.add_argument(
        "--full_dataset",
        action="store_true",
        help="Use full dataset instead of sampled subset (--sf 1.0). Shakespeare: ~1129 users instead of ~56.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    try:
        setup_leaf_dataset(
            args.dataset,
            args.leaf_root,
            clean_repo=bool(args.clean_repo),
            install_full_leaf=bool(args.install_full_leaf),
            seed=int(args.seed),
            use_class_mode=bool(args.use_class_mode),
            min_samples_per_user=int(args.min_samples),
            full_dataset=bool(args.full_dataset),
        )
    except SetupLeafError as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
