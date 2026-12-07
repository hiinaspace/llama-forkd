from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from llama_forkd.client import ForkdClient
from llama_forkd.worktree import extract_code, verify_in_worktree


def discover_python_exercises(polyglot_dir: Path, limit: int) -> list[dict[str, str]]:
    """Find Exercism Python exercises inside an Aider polyglot-benchmark checkout."""
    py_root = polyglot_dir / "python" / "exercises" / "practice"
    if not py_root.is_dir():
        raise FileNotFoundError(f"Expected {py_root} to exist")

    exercises: list[dict[str, str]] = []
    for ex_dir in sorted(py_root.iterdir()):
        if not ex_dir.is_dir():
            continue
        docs_dir = ex_dir / ".docs"
        inst_file = docs_dir / "instructions.md"
        if not inst_file.is_file():
            continue
        test_files = sorted(ex_dir.glob("*_test.py"))
        src_files = sorted(
            p
            for p in ex_dir.glob("*.py")
            if not p.name.endswith("_test.py") and p.name != "setup.py"
        )
        if len(test_files) != 1 or len(src_files) != 1:
            continue
        exercises.append(
            {
                "name": ex_dir.name,
                "dir": str(ex_dir),
                "src_name": src_files[0].name,
                "test_name": test_files[0].name,
                "instructions": inst_file.read_text(encoding="utf-8", errors="ignore"),
                "starter": src_files[0].read_text(encoding="utf-8", errors="ignore"),
                "tests": test_files[0].read_text(encoding="utf-8", errors="ignore"),
            }
        )
        if len(exercises) >= limit:
            break
    return exercises


def run_eval(
    forkd_bin: str,
    model_path: str,
    polyglot_dir: Path,
    *,
    limit: int = 12,
    n_ctx: int = 24576,
    ubatch: int = 256,
    max_tokens: int = 1200,
    out_json: Path | None = None,
) -> list[dict[str, Any]]:
    exercises = discover_python_exercises(polyglot_dir, limit)
    base_tmp = tempfile.mkdtemp(prefix="polyglot_fork_")
    test_cmd = ["uv", "run", "--with", "pytest", "pytest", "-q", "--tb=short"]
    subprocess.run(
        ["uv", "run", "--with", "pytest", "pytest", "--version"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    client = ForkdClient(forkd_bin, model_path, n_ctx=n_ctx, ubatch=ubatch)
    rows: list[dict[str, Any]] = []

    try:
        for ex in exercises:
            repo_dir = os.path.join(base_tmp, f"repo_{ex['name']}")
            shutil.copytree(ex["dir"], repo_dir)
            subprocess.run(["git", "-C", repo_dir, "init", "-q"], check=True)
            subprocess.run(
                ["git", "-C", repo_dir, "config", "user.email", "eval@local"], check=True
            )
            subprocess.run(["git", "-C", repo_dir, "config", "user.name", "eval"], check=True)
            subprocess.run(["git", "-C", repo_dir, "add", "."], check=True)
            subprocess.run(
                [
                    "git",
                    "-c",
                    "core.hooksPath=/dev/null",
                    "-C",
                    repo_dir,
                    "commit",
                    "-q",
                    "-m",
                    "init",
                ],
                check=True,
            )

            shared_prefix = (
                f"[SYSTEM_PROMPT]You are an expert Python engineer. Briefly outline your approach (3-5 bullets), "
                f"then output the complete implementation of `{ex['src_name']}` inside a single ```python ... ``` code block.[/SYSTEM_PROMPT]"
                f"[INST]Exercise: {ex['name']}\n\n"
                f"Instructions:\n{ex['instructions']}\n\n"
                f"Starter `{ex['src_name']}`:\n```python\n{ex['starter']}```\n\n"
                f"Test suite `{ex['test_name']}`:\n```python\n{ex['tests']}```\n\n"
            )

            client.reset()
            pf = client.prefill(shared_prefix, seq=0)

            # --- Arm A: B=1 sequential (up to 2 rounds) ---
            t_a0 = time.perf_counter()
            client.fork(0, [1])
            g1 = client.generate_batch(
                [1],
                ["Implement the complete solution.[/INST]"],
                max_tokens=max_tokens,
                temperature=0.0,
            )
            code1 = extract_code(g1["outputs"]["1"])
            ok1, pass1, err1 = verify_in_worktree(
                repo_dir,
                os.path.join(base_tmp, f"wt_{ex['name']}_a1"),
                ex["src_name"],
                code1,
                test_cmd,
            )
            a_rounds = 1
            if not ok1:
                a_rounds = 2
                r2_prompt = (
                    f"</s>[INST]Your solution failed pytest ({pass1} passed):\n```\n{err1[:1500]}\n```\n"
                    f"Fix all remaining issues and output the complete `{ex['src_name']}` in a ```python block.[/INST]"
                )
                g1_r2 = client.generate_batch(
                    [1],
                    [r2_prompt],
                    max_tokens=max_tokens,
                    temperature=0.0,
                )
                code1 = extract_code(g1_r2["outputs"]["1"])
                ok1, pass1, _ = verify_in_worktree(
                    repo_dir,
                    os.path.join(base_tmp, f"wt_{ex['name']}_a2"),
                    ex["src_name"],
                    code1,
                    test_cmd,
                )
            wall_a = time.perf_counter() - t_a0
            client.prune([1])

            # --- Arm B: B=4 zero-copy fork + streaming early-cancel + leader-follower R2 ---
            t_b0 = time.perf_counter()
            fk4 = client.fork(0, [2, 3, 4, 5])
            suffixes_r1 = [
                "Focus on clean data structures and edge cases, then output the complete Python file.[/INST]",
                "Trace every requirement in the tests carefully, then output the complete Python file.[/INST]",
                "Double-check boundary conditions and error handling, then output the complete Python file.[/INST]",
                "Write a minimal, rock-solid implementation, then output the complete Python file.[/INST]",
            ]

            def make_verifier(
                round_tag: str,
                ex_name: str = ex["name"],
                src_name: str = ex["src_name"],
                r_dir: str = repo_dir,
            ):
                def _verify(seq: int, text: str) -> tuple[bool, int, str]:
                    code = extract_code(text)
                    wt = os.path.join(base_tmp, f"wt_{ex_name}_{round_tag}_{seq}")
                    return verify_in_worktree(r_dir, wt, src_name, code, test_cmd)

                return _verify

            out_r1 = client.generate_and_verify_early_cancel(
                [2, 3, 4, 5],
                suffixes_r1,
                make_verifier("b1"),
                max_tokens=max_tokens,
                temperature=0.6,
                top_p=0.95,
                seed=202,
            )

            b_rounds = 1
            ok_b = out_r1.winner is not None
            canceled_total = out_r1.canceled_count
            r2_fork_ms = 0.0

            if not ok_b and out_r1.branches:
                b_rounds = 2
                leader = max(out_r1.branches, key=lambda b: b.score)
                losers = [s for s in [2, 3, 4, 5] if s != leader.seq]
                client.prune(losers)
                client.extend(
                    leader.seq,
                    f"</s>[INST]Your solution passed {leader.score} test(s) but failed:\n```\n{leader.verifier_output[:1500]}\n```\n",
                )
                fk_r2 = client.fork(leader.seq, [6, 7, 8, 9])
                r2_fork_ms = float(fk_r2["fork_ms"])
                out_r2 = client.generate_and_verify_early_cancel(
                    [6, 7, 8, 9],
                    [
                        "Fix the exact test failures above and output the complete Python file.[/INST]",
                        "Check every failing assertion and edge case, then output the complete Python file.[/INST]",
                        "Re-examine the algorithm for subtle bugs causing these failures, then output the complete Python file.[/INST]",
                        "Refactor the faulty logic cleanly so all tests pass, then output the complete Python file.[/INST]",
                    ],
                    make_verifier("b2"),
                    max_tokens=max_tokens,
                    temperature=0.65,
                    top_p=0.95,
                    seed=303,
                )
                ok_b = out_r2.winner is not None
                canceled_total += out_r2.canceled_count
                client.prune([leader.seq, 6, 7, 8, 9])
            else:
                client.prune([2, 3, 4, 5])

            wall_b = time.perf_counter() - t_b0
            row: dict[str, Any] = {
                "exercise": ex["name"],
                "prefix_tok": pf["n_tokens"],
                "b1_pass": ok1,
                "b1_rounds": a_rounds,
                "b1_wall_s": round(wall_a, 2),
                "b4_pass": ok_b,
                "b4_rounds": b_rounds,
                "b4_wall_s": round(wall_b, 2),
                "b4_r1_agg_tps": round(out_r1.agg_tps, 1),
                "b4_fork_ms": round(float(fk4["fork_ms"]), 2),
                "b4_r2_fork_ms": round(r2_fork_ms, 2),
                "b4_canceled": canceled_total,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        client.close()
        shutil.rmtree(base_tmp, ignore_errors=True)

    b1_solved = sum(1 for r in rows if r["b1_pass"])
    b4_solved = sum(1 for r in rows if r["b4_pass"])
    w1 = sum(float(r["b1_wall_s"]) for r in rows)
    w4 = sum(float(r["b4_wall_s"]) for r in rows)
    print(
        f"\nPOLYGLOT TOTAL: B=1 solved {b1_solved}/{len(rows)} in {w1:.1f}s | "
        f"B=4 zero-copy fork (early-cancel) solved {b4_solved}/{len(rows)} in {w4:.1f}s",
        flush=True,
    )
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Evaluate B=1 vs B=4 zero-copy fork on Aider Polyglot Python"
    )
    ap.add_argument("--forkd", default=os.environ.get("FORKD_BIN", "./cpp/forkd"))
    ap.add_argument(
        "--model",
        default=os.environ.get("MODEL_PATH", ""),
        required=not os.environ.get("MODEL_PATH"),
    )
    ap.add_argument("--polyglot-dir", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--n-ctx", type=int, default=24576)
    ap.add_argument("--ubatch", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    run_eval(
        args.forkd,
        args.model,
        args.polyglot_dir,
        limit=args.limit,
        n_ctx=args.n_ctx,
        ubatch=args.ubatch,
        max_tokens=args.max_tokens,
        out_json=args.out,
    )


if __name__ == "__main__":
    main()
