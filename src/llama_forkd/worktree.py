from __future__ import annotations

import os
import re
import subprocess


def extract_code(text: str) -> str:
    """Extract the last fenced Python code block, or return raw text."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        return blocks[-1].strip() + "\n"
    return text.strip() + "\n"


def verify_in_worktree(
    repo_dir: str,
    worktree_dir: str,
    rel_file: str,
    code: str,
    test_cmd: list[str],
    *,
    timeout_s: float = 25.0,
) -> tuple[bool, int, str]:
    """Write candidate code into an isolated git worktree and run tests."""
    subprocess.run(
        ["git", "-C", repo_dir, "worktree", "add", "--detach", worktree_dir, "HEAD"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        target = os.path.join(worktree_dir, rel_file)
        with open(target, "w", encoding="utf-8") as f:
            f.write(code)
        r = subprocess.run(
            test_cmd,
            cwd=worktree_dir,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = (r.stdout + "\n" + r.stderr).strip()
        m = re.search(r"(\d+)\s+passed", out)
        n_pass = int(m.group(1)) if m else 0
        return (r.returncode == 0, n_pass, out)
    except subprocess.TimeoutExpired:
        return (False, 0, f"TIMEOUT after {timeout_s}s")
    finally:
        subprocess.run(
            ["git", "-C", repo_dir, "worktree", "remove", "--force", worktree_dir],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
