from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BranchResult:
    seq: int
    text: str
    tokens: int
    elapsed_s: float
    passed: bool = False
    score: int = 0
    verifier_output: str = ""


@dataclass
class BatchOutcome:
    branches: list[BranchResult]
    dec_s: float
    total_gen: int
    agg_tps: float
    canceled_count: int = 0
    winner: BranchResult | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class ForkdClient:
    """Client for the llama-forkd JSON-lines daemon."""

    def __init__(
        self,
        forkd_bin: str,
        model_path: str,
        *,
        n_ctx: int = 32768,
        ubatch: int = 256,
        kv_type: str = "q8_0",
        env: dict[str, str] | None = None,
    ) -> None:
        proc_env = os.environ.copy()
        if env:
            proc_env.update(env)
        self.proc = subprocess.Popen(
            [forkd_bin, model_path, str(n_ctx), str(ubatch), kv_type],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=proc_env,
        )
        assert self.proc.stdout is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"forkd exited before ready: {stderr}")
        ready = json.loads(ready_line)
        if not ready.get("ready"):
            raise RuntimeError(f"forkd failed to initialize: {ready}")
        self.info: dict[str, Any] = ready

    def _send(self, obj: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def _recv(self) -> dict[str, Any]:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"forkd EOF: {stderr}")
        return json.loads(line)

    def call(self, obj: dict[str, Any]) -> dict[str, Any]:
        self._send(obj)
        return self._recv()

    def reset(self) -> dict[str, Any]:
        return self.call({"op": "reset"})

    def status(self) -> dict[str, Any]:
        return self.call({"op": "status"})

    def prefill(self, text: str, *, seq: int = 0, add_bos: bool = True) -> dict[str, Any]:
        return self.call({"op": "prefill", "seq": seq, "text": text, "add_bos": add_bos})

    def fork(self, src: int, dsts: list[int]) -> dict[str, Any]:
        return self.call({"op": "fork", "src": src, "dsts": dsts})

    def extend(self, seq: int, text: str) -> dict[str, Any]:
        return self.call({"op": "extend", "seq": seq, "text": text})

    def prune(self, seqs: list[int]) -> dict[str, Any]:
        return self.call({"op": "prune", "seqs": seqs})

    def generate_batch(
        self,
        seqs: list[int],
        suffixes: list[str],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.6,
        top_p: float = 0.95,
        seed: int = 42,
        stop: list[str] | None = None,
    ) -> dict[str, Any]:
        return self.call(
            {
                "op": "generate_batch",
                "seqs": seqs,
                "suffixes": suffixes,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
                "stop": stop or [],
                "stream_events": False,
            }
        )

    def generate_and_verify_early_cancel(
        self,
        seqs: list[int],
        suffixes: list[str],
        verifier: Callable[[int, str], tuple[bool, int, str]],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.6,
        top_p: float = 0.95,
        seed: int = 42,
        stop: list[str] | None = None,
    ) -> BatchOutcome:
        """Stream branch completions to CPU verifiers; cancel remaining GPU branches on first pass."""
        self._send(
            {
                "op": "generate_batch",
                "seqs": seqs,
                "suffixes": suffixes,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
                "stop": stop or [],
                "stream_events": True,
            }
        )

        branches: dict[int, BranchResult] = {}
        winner: BranchResult | None = None
        cancel_sent = False
        batch_done: dict[str, Any] = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(seqs))) as pool:
            pending: dict[concurrent.futures.Future[tuple[bool, int, str]], int] = {}

            def harvest_done_verifiers() -> None:
                nonlocal winner, cancel_sent
                done_futs = [f for f in pending if f.done()]
                for fut in done_futs:
                    seq = pending.pop(fut)
                    passed, score, vout = fut.result()
                    br = branches[seq]
                    br.passed = passed
                    br.score = score
                    br.verifier_output = vout
                    if passed and winner is None:
                        winner = br
                        if not cancel_sent:
                            self._send({"op": "cancel_all"})
                            cancel_sent = True

            while True:
                msg = self._recv()
                ev = msg.get("event")
                if ev == "branch_done":
                    seq = int(msg["seq"])
                    br = BranchResult(
                        seq=seq,
                        text=str(msg["text"]),
                        tokens=int(msg["tokens"]),
                        elapsed_s=float(msg["elapsed_s"]),
                    )
                    branches[seq] = br
                    if winner is None:
                        fut = pool.submit(verifier, seq, br.text)
                        pending[fut] = seq
                    harvest_done_verifiers()
                elif ev == "batch_done":
                    batch_done = msg
                    break

            for fut in concurrent.futures.as_completed(list(pending.keys())):
                seq = pending.pop(fut)
                passed, score, vout = fut.result()
                br = branches[seq]
                br.passed = passed
                br.score = score
                br.verifier_output = vout
                if passed and winner is None:
                    winner = br

        ordered = [branches[s] for s in seqs if s in branches]
        return BatchOutcome(
            branches=ordered,
            dec_s=float(batch_done.get("dec_s", 0.0)),
            total_gen=int(batch_done.get("total_gen", 0)),
            agg_tps=float(batch_done.get("agg_tps", 0.0)),
            canceled_count=int(batch_done.get("canceled_count", 0)),
            winner=winner,
            raw=batch_done,
        )

    def close(self) -> None:
        try:
            self.call({"op": "quit"})
        except (OSError, RuntimeError, ValueError):
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
