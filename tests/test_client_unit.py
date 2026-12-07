from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

from llama_forkd.client import ForkdClient
from llama_forkd.worktree import extract_code, verify_in_worktree


def test_extract_code_prefers_last_fence() -> None:
    text = "Thought:\n```python\nx = 1\n```\nFinal:\n```python\ndef f():\n    return 2\n```\n"
    assert extract_code(text) == "def f():\n    return 2\n"


def test_verify_in_worktree_isolates_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "mod.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "test_mod.py").write_text(
        "from mod import add\ndef test_add():\n    assert add(2, 3) == 5\n", encoding="utf-8"
    )
    git_env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null"}
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, env=git_env)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "t@local"], check=True, env=git_env
    )
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True, env=git_env)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, env=git_env)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "-m", "init"],
        check=True,
        env=git_env,
    )

    ok, n_pass, _ = verify_in_worktree(
        str(repo),
        str(tmp_path / "wt1"),
        "mod.py",
        "def add(a, b):\n    return a + b\n",
        [sys.executable, "-m", "pytest", "-q"],
    )
    assert ok is True
    assert n_pass == 1
    # Original repo remains untouched
    assert "a - b" in (repo / "mod.py").read_text(encoding="utf-8")


def test_streaming_early_cancel_protocol(tmp_path: Path) -> None:
    fake = tmp_path / "fake_forkd.py"
    fake.write_text(
        f"""#!{sys.executable}
import json, sys, time
print(json.dumps({{"ready": True}}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    op = req["op"]
    if op == "generate_batch":
        print(json.dumps({{"event": "branch_done", "seq": 2, "text": "PASS", "tokens": 10, "elapsed_s": 0.1}}), flush=True)
        # Wait for cancel_all from client
        cmd = json.loads(sys.stdin.readline())
        canceled = 1 if cmd.get("op") == "cancel_all" else 0
        print(json.dumps({{"event": "batch_done", "ok": True, "dec_s": 0.2, "total_gen": 10, "agg_tps": 50.0, "canceled_count": canceled}}), flush=True)
    elif op == "quit":
        print(json.dumps({{"ok": True}}), flush=True)
        break
    else:
        print(json.dumps({{"ok": True}}), flush=True)
""",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)

    client = ForkdClient(str(fake), "dummy.gguf")
    try:
        out = client.generate_and_verify_early_cancel(
            [2, 3],
            ["a", "b"],
            lambda seq, txt: (txt == "PASS", 1 if txt == "PASS" else 0, ""),
        )
        assert out.winner is not None
        assert out.winner.seq == 2
        assert out.canceled_count == 1
    finally:
        client.close()
