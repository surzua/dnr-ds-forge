"""Isolated subprocess runner with smart log truncation and Write -> Run -> Self-Heal loop."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from dnr_ds_forge.sandbox.venv_manager import WorkspaceVenvManager

logger = logging.getLogger(__name__)


def truncate_output(text: str, *, max_chars: int = 6000) -> str:
    """Intelligently truncate long logs preserving both opening context and final tracebacks."""
    if not text or len(text) <= max_chars:
        return text
    if max_chars < 120:
        return text[-max_chars:]
    head_len = int(max_chars * 0.30)
    tail_len = max_chars - head_len - 80
    omitted = len(text) - head_len - tail_len
    return (
        f"{text[:head_len]}\n"
        f"... [truncated {omitted} chars to keep traceback end intact] ...\n"
        f"{text[-tail_len:]}"
    )


@dataclass
class CommandResult:
    """Structured result of running a subprocess inside the workspace sandbox."""

    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_seconds: float = 0.0

    @property
    def succeeded(self) -> bool:
        return not self.timed_out and self.returncode == 0

    def combined_output(self, max_chars: int = 6000) -> str:
        parts: list[str] = []
        if self.stdout.strip():
            parts.append(f"=== STDOUT ===\n{self.stdout.strip()}")
        if self.stderr.strip():
            parts.append(f"=== STDERR ===\n{self.stderr.strip()}")
        if self.timed_out:
            parts.append(f"=== TIMEOUT ===\nCommand exceeded timeout after {self.duration_seconds:.1f}s")
        return truncate_output("\n\n".join(parts), max_chars=max_chars)


@dataclass
class SelfHealAttempt:
    """Audit record for a single attempt in Write -> Run -> Self-Heal."""

    attempt_number: int
    files_written: list[str]
    result: CommandResult


@dataclass
class SelfHealResult:
    """Outcome of a Write -> Run -> Self-Heal execution cycle."""

    succeeded: bool
    attempts: int
    last_result: CommandResult
    files: dict[str, str]
    history: list[SelfHealAttempt] = field(default_factory=list)


HealCallback = Callable[[int, dict[str, str], CommandResult], dict[str, str]]
VerifyCallback = Callable[[], CommandResult]


class SandboxCodeRunner:
    """Executes Python scripts, modules, and tests inside a workspace's isolated `.venv`."""

    def __init__(
        self,
        workspace_dir: Path,
        *,
        venv_manager: WorkspaceVenvManager | None = None,
        default_timeout_seconds: int = 180,
        max_log_chars: int = 6000,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.venv_manager = venv_manager or WorkspaceVenvManager(self.workspace_dir)
        self.default_timeout_seconds = default_timeout_seconds
        self.max_log_chars = max_log_chars

    def safe_resolve(self, relative_path: str | Path) -> Path:
        """Resolve a path strictly inside `workspace_dir` to prevent path traversal."""
        raw = Path(relative_path)
        candidate = (self.workspace_dir / raw).resolve() if not raw.is_absolute() else raw.resolve()
        try:
            candidate.relative_to(self.workspace_dir)
        except ValueError as exc:
            raise ValueError(
                f"Refusing path outside workspace ({self.workspace_dir}): {relative_path!r}"
            ) from exc
        return candidate

    def write_files(self, files: dict[str, str]) -> list[Path]:
        """Write a mapping of workspace-relative file paths to UTF-8 text safely."""
        written: list[Path] = []
        for rel_path, content in files.items():
            target = self.safe_resolve(rel_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            written.append(target)
        return written

    def run_command(
        self,
        args: Sequence[str],
        *,
        timeout_seconds: int | None = None,
        extra_env: dict[str, str] | None = None,
        cwd: Path | None = None,
    ) -> CommandResult:
        """Run an arbitrary command in the isolated workspace environment with timeout."""
        self.venv_manager.ensure_venv()
        cmd = [str(a) for a in args]
        effective_timeout = (
            timeout_seconds if timeout_seconds is not None else self.default_timeout_seconds
        )
        run_cwd = self.safe_resolve(cwd) if cwd is not None else self.workspace_dir
        env = self.venv_manager.build_env(extra_env=extra_env)

        start = time.monotonic()
        popen_kwargs: dict[str, object] = {
            "cwd": str(run_cwd),
            "env": env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen(cmd, **popen_kwargs)  # type: ignore[arg-type]
        try:
            stdout, stderr = proc.communicate(timeout=effective_timeout)
            duration = round(time.monotonic() - start, 3)
            return CommandResult(
                command=cmd,
                returncode=proc.returncode,
                stdout=truncate_output(stdout or "", max_chars=self.max_log_chars),
                stderr=truncate_output(stderr or "", max_chars=self.max_log_chars),
                timed_out=False,
                duration_seconds=duration,
            )
        except subprocess.TimeoutExpired:
            # Kill the entire process group so joblib/lightgbm worker children don't linger
            if os.name != "nt":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except OSError:
                    proc.kill()
            else:
                proc.kill()
            try:
                stdout_part, stderr_part = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                stdout_part, stderr_part = "", ""
            duration = round(time.monotonic() - start, 3)
            logger.warning("Sandbox command timed out after %.1fs: %s", duration, " ".join(cmd))
            return CommandResult(
                command=cmd,
                returncode=124,
                stdout=truncate_output(stdout_part or "", max_chars=self.max_log_chars),
                stderr=truncate_output(
                    f"{stderr_part or ''}\nProcess timed out after {effective_timeout}s.".strip(),
                    max_chars=self.max_log_chars,
                ),
                timed_out=True,
                duration_seconds=duration,
            )

    def run_python_script(
        self,
        script_path: str | Path,
        *,
        args: Sequence[str] | None = None,
        timeout_seconds: int | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> CommandResult:
        """Execute a Python script using the workspace's isolated Python interpreter."""
        resolved = self.safe_resolve(script_path)
        python_exe = self.venv_manager.ensure_venv()
        cmd = [str(python_exe), str(resolved), *(args or [])]
        return self.run_command(cmd, timeout_seconds=timeout_seconds, extra_env=extra_env)

    def run_python_module(
        self,
        module: str,
        *,
        args: Sequence[str] | None = None,
        timeout_seconds: int | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> CommandResult:
        """Execute `python -m <module>` inside the workspace's isolated `.venv`."""
        python_exe = self.venv_manager.ensure_venv()
        cmd = [str(python_exe), "-m", module, *(args or [])]
        return self.run_command(cmd, timeout_seconds=timeout_seconds, extra_env=extra_env)

    def run_pytest(
        self,
        test_paths: Sequence[str] | None = None,
        *,
        extra_args: Sequence[str] | None = None,
        timeout_seconds: int | None = None,
    ) -> CommandResult:
        """Run pytest inside the workspace's isolated `.venv`."""
        args = ["-q", *(extra_args or []), *(test_paths or [])]
        return self.run_python_module("pytest", args=args, timeout_seconds=timeout_seconds)

    def write_run_self_heal(
        self,
        *,
        initial_files: dict[str, str],
        verify_fn: VerifyCallback,
        heal_callback: HealCallback | None = None,
        max_attempts: int = 3,
    ) -> SelfHealResult:
        """Execute the Write -> Run -> Self-Heal loop up to `max_attempts` total runs.

        Attempt 1 writes `initial_files` and runs `verify_fn`.
        If it fails and `heal_callback` is provided, each subsequent attempt (up to
        `max_attempts`) passes the current files and failed `CommandResult` to
        `heal_callback`, writes the returned patches, and re-runs `verify_fn`.
        """
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

        current_files = dict(initial_files)
        history: list[SelfHealAttempt] = []
        last_result: CommandResult | None = None

        for attempt in range(1, max_attempts + 1):
            self.write_files(current_files)
            result = verify_fn()
            history.append(
                SelfHealAttempt(
                    attempt_number=attempt,
                    files_written=sorted(current_files.keys()),
                    result=result,
                )
            )
            last_result = result

            if result.succeeded:
                logger.info("Sandbox verification succeeded on attempt %d/%d", attempt, max_attempts)
                return SelfHealResult(
                    succeeded=True,
                    attempts=attempt,
                    last_result=result,
                    files=current_files,
                    history=history,
                )

            err_lines = [
                line.strip()
                for line in (result.stderr or result.stdout).splitlines()
                if line.strip()
            ]
            err_preview = " | ".join(err_lines[-2:])[:240] if err_lines else "no output"
            logger.warning(
                "Sandbox verification failed on attempt %d/%d (rc=%d, timed_out=%s): %s",
                attempt,
                max_attempts,
                result.returncode,
                result.timed_out,
                err_preview,
            )
            if attempt >= max_attempts or heal_callback is None:
                break

            patched = heal_callback(attempt, dict(current_files), result)
            if not patched:
                logger.warning("Heal callback returned no file updates; stopping early.")
                break
            current_files.update(patched)

        assert last_result is not None
        return SelfHealResult(
            succeeded=False,
            attempts=len(history),
            last_result=last_result,
            files=current_files,
            history=history,
        )
