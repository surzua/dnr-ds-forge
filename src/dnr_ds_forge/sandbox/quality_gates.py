"""Deterministic 4-Gate Pre-GitHub Quality Verification (Zero 'AI Slop').

Gate 1: `ruff check` over Python source, app, and test trees.
Gate 2: `pytest -q` with >= 5 non-trivial tests verified via AST (no `assert True`).
Gate 3: Secret scanner (API tokens / private keys / `.env`) + single-file & total repo size limits.
Gate 4: Real UI smoke test (Streamlit `/_stcore/health` HTTP 200 or Vercel static bundle HTTP 200 + JSON validation).
"""

from __future__ import annotations

import ast
import functools
import http.server
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dnr_ds_forge.contracts.pipeline_contracts import QualityGateResult
from dnr_ds_forge.sandbox.code_runner import SandboxCodeRunner

logger = logging.getLogger(__name__)

IGNORED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
        ".vercel",
        "dist",
        "build",
        "htmlcov",
    }
)

ALLOWED_ENV_FILENAMES: frozenset[str] = frozenset(
    {".env.example", ".env.sample", ".env.template"}
)

TEXT_SCAN_CHUNK_BYTES = 512 * 1024  # 512 KB streaming chunks for secret scan
TEXT_SCAN_OVERLAP_BYTES = 256  # Overlap across chunks so secrets spanning boundaries are caught

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Google/Gemini API Key", re.compile(r"AIza[0-9A-Za-z\-_]{20,}")),
    ("NVIDIA NIM API Key", re.compile(r"nvapi-[0-9A-Za-z\-_]{16,}")),
    ("Groq API Key", re.compile(r"gsk_[0-9A-Za-z]{16,}")),
    ("Cerebras API Key", re.compile(r"csk-[0-9A-Za-z]{16,}")),
    ("OpenRouter API Key", re.compile(r"sk-or-(?:v1-)?[0-9A-Za-z]{16,}")),
    ("Hugging Face Token", re.compile(r"hf_[0-9A-Za-z]{16,}")),
    ("GitHub Classic PAT", re.compile(r"ghp_[0-9A-Za-z]{20,}")),
    ("GitHub Fine-Grained PAT", re.compile(r"github_pat_[0-9A-Za-z_]{20,}")),
    ("Telegram Bot Token", re.compile(r"\b\d{8,11}:[A-Za-z0-9_-]{35}\b")),
    ("Vercel API Token", re.compile(r"\b(?:vcp_|vercel_)[A-Za-z0-9_-]{16,}\b")),
    ("OpenAI-style Secret Key", re.compile(r"sk-(?:proj-)?[0-9A-Za-z\-_]{24,}")),
    ("Private Key Block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)

_SENSITIVE_HOST_ENV_NAMES: tuple[str, ...] = (
    "GITHUB_PAT",
    "FORGE_GH_PAT",
    "VERCEL_TOKEN",
    "HF_TOKEN",
    "TELEGRAM_BOT_TOKEN",
    "GEMINI_API_KEYS",
    "NVIDIA_API_KEYS",
    "GROQ_API_KEYS",
    "CEREBRAS_API_KEYS",
    "OPENROUTER_API_KEYS",
)

HOST_PATH_LEAK_RE = re.compile(
    r"(?:/Users/[A-Za-z0-9._-]+/|/home/(?!user/|runner/)[A-Za-z0-9._-]+/|C:\\\\Users\\\\)"
)


def _collect_active_host_secrets() -> list[tuple[str, str]]:
    """Collect active host secret values (len >= 12) for exact-match leak detection."""
    secrets: list[tuple[str, str]] = []
    for var_name in _SENSITIVE_HOST_ENV_NAMES:
        raw = os.environ.get(var_name, "")
        if not raw:
            continue
        for token in raw.split(","):
            cleaned = token.strip().strip('"').strip("'")
            if len(cleaned) >= 12:
                secrets.append((var_name, cleaned))
    return secrets


def _scan_file_streaming(
    path: Path,
    *,
    rel: str,
    check_host_paths: bool,
    host_secrets: list[tuple[str, str]],
) -> list[str]:
    """Stream-scan a text file (up to max_single_file_mb) for secrets and host-path leaks."""
    found: list[str] = []
    secret_hit = False
    path_hit = False
    try:
        with path.open("rb") as handle:
            head = handle.read(2048)
            if not head or b"\x00" in head:
                return []  # binary file (e.g. joblib, png)
            handle.seek(0)
            tail = ""
            while True:
                chunk_bytes = handle.read(TEXT_SCAN_CHUNK_BYTES)
                if not chunk_bytes:
                    break
                chunk_text = tail + chunk_bytes.decode("utf-8", errors="ignore")
                if not secret_hit:
                    for label, pattern in SECRET_PATTERNS:
                        if pattern.search(chunk_text):
                            found.append(f"Potential secret detected ({label}) in `{rel}`.")
                            secret_hit = True
                            break
                if not secret_hit and host_secrets:
                    for env_name, secret_val in host_secrets:
                        if secret_val in chunk_text:
                            found.append(
                                f"Active host secret ({env_name}) leaked in `{rel}`."
                            )
                            secret_hit = True
                            break
                if check_host_paths and not path_hit and HOST_PATH_LEAK_RE.search(chunk_text):
                    found.append(
                        f"Non-portable host absolute path detected in `{rel}` (breaks GitHub Actions CI & leaks host path)."
                    )
                    path_hit = True
                if secret_hit and (not check_host_paths or path_hit):
                    break
                tail = chunk_text[-TEXT_SCAN_OVERLAP_BYTES:]
    except OSError:
        return []
    return found

TRACEBACK_RED_FLAGS: tuple[str, ...] = (
    "Traceback (most recent call last):",
    "ModuleNotFoundError:",
    "ImportError:",
    "SyntaxError:",
)

PYTEST_PASSED_RE = re.compile(r"(\d+)\s+passed")


@dataclass
class QualityGatesReport:
    """Aggregate report of the 4 deterministic pre-GitHub quality gates."""

    workspace_dir: Path
    target_platform: Literal["hf_spaces", "vercel"]
    gates: list[QualityGateResult] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return bool(self.gates) and all(g.passed for g in self.gates)

    @property
    def failed_gates(self) -> list[QualityGateResult]:
        return [g for g in self.gates if not g.passed]

    def summary_text(self) -> str:
        lines = [
            f"[{'PASS' if g.passed else 'FAIL'}] {g.gate_name}: {g.details}" for g in self.gates
        ]
        return "\n".join(lines)


def _iter_tracked_workspace_files(workspace_dir: Path) -> list[Path]:
    """Enumerate files that would be tracked in git, skipping venvs and caches."""
    files: list[Path] = []
    root = workspace_dir.resolve()
    for path in sorted(root.rglob("*")):
        rel_parts = path.relative_to(root).parts
        if any(part in IGNORED_DIR_NAMES or part.endswith(".egg-info") for part in rel_parts):
            continue
        if path.is_file():
            files.append(path)
    return files


def _find_ruff_executable(runner: SandboxCodeRunner) -> str | None:
    if runner.venv_manager.ruff_executable.exists():
        return str(runner.venv_manager.ruff_executable)
    sibling = runner.venv_manager.python_executable.parent / "ruff"
    if sibling.exists():
        return str(sibling)
    return shutil.which("ruff")


def _has_python_files(directory: Path) -> bool:
    return directory.exists() and any(directory.rglob("*.py"))


# =============================================================================
# Gate 1: Ruff Lint
# =============================================================================


def run_gate_ruff(
    workspace_dir: Path,
    *,
    code_runner: SandboxCodeRunner | None = None,
    timeout_seconds: int = 60,
) -> QualityGateResult:
    """Gate 1: `ruff check` over src, app (if Python), and tests must return 0."""
    ws = workspace_dir.resolve()
    runner = code_runner or SandboxCodeRunner(ws)
    ruff_bin = _find_ruff_executable(runner)
    if not ruff_bin:
        return QualityGateResult(
            gate_name="gate_1_ruff_lint",
            passed=False,
            details="ruff executable not found in workspace .venv or PATH.",
        )

    targets: list[str] = []
    for folder in ("src", "app", "tests"):
        if _has_python_files(ws / folder):
            targets.append(folder)

    if not targets:
        return QualityGateResult(
            gate_name="gate_1_ruff_lint",
            passed=False,
            details="No Python files found under src/, app/, or tests/.",
        )

    res = runner.run_command([ruff_bin, "check", *targets], timeout_seconds=timeout_seconds)
    if res.succeeded:
        return QualityGateResult(
            gate_name="gate_1_ruff_lint",
            passed=True,
            details=f"ruff check {' '.join(targets)} passed with 0 errors ({res.duration_seconds:.2f}s).",
        )
    snippet = (res.stdout or res.stderr).strip()[:600]
    return QualityGateResult(
        gate_name="gate_1_ruff_lint",
        passed=False,
        details=f"ruff check {' '.join(targets)} failed (rc={res.returncode}): {snippet}",
    )


# =============================================================================
# Gate 2: Non-trivial Pytest Suite (AST + Execution)
# =============================================================================


def _is_trivial_assert(node: ast.Assert) -> bool:
    """Return True for `assert True`, `assert 1`, or `assert not False`."""
    test = node.test
    if isinstance(test, ast.Constant) and bool(test.value) is True:
        return True
    return (
        isinstance(test, ast.UnaryOp)
        and isinstance(test.op, ast.Not)
        and isinstance(test.operand, ast.Constant)
        and bool(test.operand.value) is False
    )


def _function_has_real_assertion(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Verify a test function performs at least one non-trivial assertion or raises check."""
    for child in ast.walk(func_node):
        if isinstance(child, ast.Assert) and not _is_trivial_assert(child):
            return True
        if isinstance(child, ast.Call):
            if isinstance(child.func, ast.Attribute) and (
                child.func.attr == "raises" or child.func.attr.startswith("assert")
            ):
                return True
            if isinstance(child.func, ast.Name) and child.func.id.startswith("assert"):
                return True
    return False


def audit_test_suite_ast(workspace_dir: Path, *, min_tests: int = 5) -> tuple[bool, int, list[str]]:
    """Static AST audit of `tests/` verifying >= min_tests real, non-trivial tests."""
    tests_dir = workspace_dir.resolve() / "tests"
    if not tests_dir.exists():
        return False, 0, ["Missing `tests/` directory."]

    test_files = sorted(
        p
        for p in tests_dir.rglob("*.py")
        if p.name.startswith("test_") or p.name.endswith("_test.py")
    )
    if not test_files:
        return False, 0, ["No test files matching `test_*.py` or `*_test.py` found in `tests/`."]

    issues: list[str] = []
    real_test_count = 0

    for tf in test_files:
        rel = str(tf.relative_to(workspace_dir.resolve()))
        try:
            tree = ast.parse(tf.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            issues.append(f"{rel}:{exc.lineno or 1}: SyntaxError ({exc.msg})")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Assert) and _is_trivial_assert(node):
                issues.append(f"{rel}:{node.lineno}: trivial assertion (`assert True`) forbidden.")

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
                "test_"
            ):
                if _function_has_real_assertion(node):
                    real_test_count += 1
                else:
                    issues.append(
                        f"{rel}:{node.lineno}: `{node.name}` contains no non-trivial assertions."
                    )

    if real_test_count < min_tests:
        issues.append(
            f"Found only {real_test_count} non-trivial test function(s); minimum required is {min_tests}."
        )

    return len(issues) == 0, real_test_count, issues


def run_gate_pytest(
    workspace_dir: Path,
    *,
    code_runner: SandboxCodeRunner | None = None,
    min_tests: int = 5,
    timeout_seconds: int = 180,
) -> QualityGateResult:
    """Gate 2: AST non-triviality check + `pytest -q` returning 0 with >= min_tests passed."""
    ws = workspace_dir.resolve()
    runner = code_runner or SandboxCodeRunner(ws)

    ast_ok, real_count, ast_issues = audit_test_suite_ast(ws, min_tests=min_tests)
    if not ast_ok:
        return QualityGateResult(
            gate_name="gate_2_pytest_non_trivial",
            passed=False,
            details="Test AST audit failed: " + "; ".join(ast_issues[:5]),
        )

    res = runner.run_pytest(timeout_seconds=timeout_seconds)
    combined = f"{res.stdout}\n{res.stderr}"
    if not res.succeeded:
        return QualityGateResult(
            gate_name="gate_2_pytest_non_trivial",
            passed=False,
            details=f"pytest -q failed (rc={res.returncode}): {combined.strip()[-600:]}",
        )

    match = PYTEST_PASSED_RE.search(combined)
    passed_count = int(match.group(1)) if match else real_count
    if passed_count < min_tests:
        return QualityGateResult(
            gate_name="gate_2_pytest_non_trivial",
            passed=False,
            details=f"pytest passed only {passed_count} test(s); minimum required is {min_tests}.",
        )

    return QualityGateResult(
        gate_name="gate_2_pytest_non_trivial",
        passed=True,
        details=(
            f"pytest -q passed {passed_count} non-trivial test(s) "
            f"(AST verified={real_count}, {res.duration_seconds:.2f}s)."
        ),
    )


# =============================================================================
# Gate 3: Security (Secrets / .env) and Git Weight Limits
# =============================================================================


def run_gate_security_and_size(
    workspace_dir: Path,
    *,
    max_single_file_mb: float = 25.0,
    max_repo_size_mb: float = 45.0,
) -> QualityGateResult:
    """Gate 3: Scan for leaked secrets, tracked `.env`, and single/total file size limits."""
    ws = workspace_dir.resolve()
    tracked_files = _iter_tracked_workspace_files(ws)
    if not tracked_files:
        return QualityGateResult(
            gate_name="gate_3_security_and_size",
            passed=False,
            details="Workspace contains no tracked files.",
        )

    violations: list[str] = []
    total_bytes = 0
    max_single_bytes = int(max_single_file_mb * 1024 * 1024)
    max_repo_bytes = int(max_repo_size_mb * 1024 * 1024)
    host_secrets = _collect_active_host_secrets()

    for path in tracked_files:
        rel = str(path.relative_to(ws))
        name_lower = path.name.lower()

        # 1. Tracked .env check
        if (
            name_lower == ".env" or name_lower.startswith(".env.")
        ) and name_lower not in ALLOWED_ENV_FILENAMES:
            violations.append(f"Forbidden environment file present: `{rel}`.")

        # 2. File size check
        size = path.stat().st_size
        total_bytes += size
        if size > max_single_bytes:
            violations.append(
                f"File `{rel}` is {size / (1024 * 1024):.2f} MB (limit {max_single_file_mb:.0f} MB)."
            )

        # 3 & 4. Streaming secret scan + non-portable host absolute path check up to max_single_bytes
        if size <= max_single_bytes:
            check_host_paths = rel == "data/02_data_manifest.json" or (
                rel.startswith(("src/", "tests/", "app/")) and path.name != "Dockerfile"
            )
            violations.extend(
                _scan_file_streaming(
                    path,
                    rel=rel,
                    check_host_paths=check_host_paths,
                    host_secrets=host_secrets,
                )
            )

    if total_bytes >= max_repo_bytes:
        violations.append(
            f"Total tracked workspace size is {total_bytes / (1024 * 1024):.2f} MB "
            f"(limit < {max_repo_size_mb:.0f} MB)."
        )

    if violations:
        return QualityGateResult(
            gate_name="gate_3_security_and_size",
            passed=False,
            details="; ".join(violations[:6]),
        )

    return QualityGateResult(
        gate_name="gate_3_security_and_size",
        passed=True,
        details=(
            f"Scanned {len(tracked_files)} file(s): 0 secrets, no .env, "
            f"total size {total_bytes / (1024 * 1024):.2f} MB (< {max_repo_size_mb:.0f} MB)."
        ),
    )


# =============================================================================
# Gate 4: Real UI Smoke Test (Streamlit or Vercel)
# =============================================================================


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _smoke_test_streamlit(
    workspace_dir: Path,
    *,
    code_runner: SandboxCodeRunner,
    startup_timeout_seconds: int = 30,
) -> QualityGateResult:
    """Start Streamlit headlessly and verify HTTP 200 on `/_stcore/health` with clean logs."""
    ws = workspace_dir.resolve()
    app_entry = ws / "app" / "main.py"
    if not app_entry.exists():
        return QualityGateResult(
            gate_name="gate_4_ui_smoke_test",
            passed=False,
            details="Missing Streamlit entrypoint `app/main.py`.",
        )

    # Syntax check first
    try:
        ast.parse(app_entry.read_text(encoding="utf-8"), filename="app/main.py")
    except SyntaxError as exc:
        return QualityGateResult(
            gate_name="gate_4_ui_smoke_test",
            passed=False,
            details=f"SyntaxError in app/main.py:{exc.lineno or 1}: {exc.msg}",
        )

    python_exe = code_runner.venv_manager.ensure_venv()
    port = _find_free_port()
    env = code_runner.venv_manager.build_env(
        extra_env={"STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"}
    )
    cmd = [
        str(python_exe),
        "-m",
        "streamlit",
        "run",
        str(app_entry),
        "--server.headless",
        "true",
        "--server.port",
        str(port),
        "--server.address",
        "127.0.0.1",
        "--browser.gatherUsageStats",
        "false",
    ]

    proc = subprocess.Popen(
        cmd,
        cwd=str(ws),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    health_url = f"http://127.0.0.1:{port}/_stcore/health"
    root_url = f"http://127.0.0.1:{port}/"
    health_ok = False
    root_ok = False
    early_exit = False
    deadline = time.monotonic() + startup_timeout_seconds

    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                early_exit = True
                break
            try:
                with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                    if resp.status == 200:
                        health_ok = True
                        with urllib.request.urlopen(root_url, timeout=2.0) as root_resp:
                            root_ok = root_resp.status == 200
                        break
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(0.5)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout, stderr = proc.communicate(timeout=5)
        else:
            stdout, stderr = proc.communicate(timeout=5)

    combined_logs = f"{stdout}\n{stderr}"
    for flag in TRACEBACK_RED_FLAGS:
        if flag in combined_logs:
            return QualityGateResult(
                gate_name="gate_4_ui_smoke_test",
                passed=False,
                details=f"Streamlit logs contain `{flag}`: {combined_logs.strip()[-500:]}",
            )

    if early_exit or not health_ok:
        return QualityGateResult(
            gate_name="gate_4_ui_smoke_test",
            passed=False,
            details=(
                f"Streamlit failed to pass /_stcore/health within {startup_timeout_seconds}s "
                f"(early_exit={early_exit}, rc={proc.returncode}): {combined_logs.strip()[-500:]}"
            ),
        )

    if not root_ok:
        return QualityGateResult(
            gate_name="gate_4_ui_smoke_test",
            passed=False,
            details="Streamlit /_stcore/health returned 200 but root `/` did not return HTTP 200.",
        )

    return QualityGateResult(
        gate_name="gate_4_ui_smoke_test",
        passed=True,
        details=f"Streamlit smoke test passed (HTTP 200 on /_stcore/health and /, port={port}, clean logs).",
    )


def _smoke_test_vercel(workspace_dir: Path) -> QualityGateResult:
    """Validate Vercel static web bundle: required files, valid JSON data, local asset refs, HTTP 200."""
    ws = workspace_dir.resolve()
    app_dir = ws / "app"
    if not app_dir.exists():
        return QualityGateResult(
            gate_name="gate_4_ui_smoke_test",
            passed=False,
            details="Missing `app/` directory for Vercel static deployment.",
        )

    required = ["index.html", "app.js", "vercel.json"]
    missing = [name for name in required if not (app_dir / name).is_file()]
    if missing:
        return QualityGateResult(
            gate_name="gate_4_ui_smoke_test",
            passed=False,
            details=f"Missing required Vercel app file(s): {', '.join(missing)}.",
        )

    # Validate vercel.json
    try:
        vercel_cfg = json.loads((app_dir / "vercel.json").read_text(encoding="utf-8"))
        if not isinstance(vercel_cfg, dict):
            raise ValueError("vercel.json must contain a JSON object.")
    except Exception as exc:
        return QualityGateResult(
            gate_name="gate_4_ui_smoke_test",
            passed=False,
            details=f"Invalid app/vercel.json: {exc}",
        )

    # Validate app/app.js syntax with `node --check` when Node.js is available
    node_bin = shutil.which("node")
    if node_bin:
        js_check = subprocess.run(
            [node_bin, "--check", str(app_dir / "app.js")],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if js_check.returncode != 0:
            err_msg = (js_check.stderr or js_check.stdout).strip()[:400]
            return QualityGateResult(
                gate_name="gate_4_ui_smoke_test",
                passed=False,
                details=f"JavaScript syntax error in app/app.js (`node --check`): {err_msg}",
            )

    # Validate exported JSON files under app/data/
    data_dir = app_dir / "data"
    json_files = sorted(data_dir.glob("*.json")) if data_dir.exists() else []
    if not json_files:
        return QualityGateResult(
            gate_name="gate_4_ui_smoke_test",
            passed=False,
            details="No precomputed JSON files found under `app/data/`.",
        )

    for jf in json_files:
        try:
            parsed = json.loads(jf.read_text(encoding="utf-8"))
            if not parsed:
                return QualityGateResult(
                    gate_name="gate_4_ui_smoke_test",
                    passed=False,
                    details=f"Precomputed JSON file `app/data/{jf.name}` is empty.",
                )
        except Exception as exc:
            return QualityGateResult(
                gate_name="gate_4_ui_smoke_test",
                passed=False,
                details=f"Invalid JSON in `app/data/{jf.name}`: {exc}",
            )

    # Verify local asset references in index.html and app.js
    index_html = (app_dir / "index.html").read_text(encoding="utf-8")
    app_js = (app_dir / "app.js").read_text(encoding="utf-8")
    local_ref_re = re.compile(r"""(?:src|href)\s*=\s*["'](\./[^"']+)["']""")
    js_ref_re = re.compile(r"""["'](\./data/[^"']+\.json)["']""")

    referenced = set(local_ref_re.findall(index_html)) | set(js_ref_re.findall(app_js))
    missing_refs: list[str] = []
    for ref in sorted(referenced):
        target = (app_dir / ref.removeprefix("./")).resolve()
        if not target.is_file():
            missing_refs.append(ref)

    if missing_refs:
        return QualityGateResult(
            gate_name="gate_4_ui_smoke_test",
            passed=False,
            details=f"Broken local asset/data reference(s): {', '.join(missing_refs)}.",
        )

    # Local ephemeral HTTP smoke test serving app/
    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

    handler_cls = functools.partial(_QuietHandler, directory=str(app_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        urls_to_check = [
            f"http://127.0.0.1:{port}/",
            f"http://127.0.0.1:{port}/app.js",
            *(f"http://127.0.0.1:{port}/data/{jf.name}" for jf in json_files),
        ]
        for url in urls_to_check:
            try:
                with urllib.request.urlopen(url, timeout=5.0) as resp:
                    if resp.status != 200:
                        return QualityGateResult(
                            gate_name="gate_4_ui_smoke_test",
                            passed=False,
                            details=f"Vercel static smoke test got HTTP {resp.status} on {url}.",
                        )
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                return QualityGateResult(
                    gate_name="gate_4_ui_smoke_test",
                    passed=False,
                    details=f"Vercel static smoke test request failed on {url}: {exc}",
                )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    return QualityGateResult(
        gate_name="gate_4_ui_smoke_test",
        passed=True,
        details=(
            f"Vercel static bundle verified: vercel.json valid, {len(json_files)} JSON dataset(s) valid, "
            "all local asset refs resolved, HTTP 200 confirmed."
        ),
    )


def run_gate_ui_smoke_test(
    workspace_dir: Path,
    *,
    target_platform: Literal["hf_spaces", "vercel"],
    code_runner: SandboxCodeRunner | None = None,
    startup_timeout_seconds: int = 30,
) -> QualityGateResult:
    """Gate 4: Run platform-appropriate real UI smoke test."""
    if target_platform == "vercel":
        return _smoke_test_vercel(workspace_dir)
    runner = code_runner or SandboxCodeRunner(workspace_dir.resolve())
    return _smoke_test_streamlit(
        workspace_dir,
        code_runner=runner,
        startup_timeout_seconds=startup_timeout_seconds,
    )


# =============================================================================
# Unified 4-Gate Runner
# =============================================================================


def run_all_quality_gates(
    workspace_dir: Path,
    *,
    target_platform: Literal["hf_spaces", "vercel"],
    code_runner: SandboxCodeRunner | None = None,
    min_tests: int = 5,
    max_single_file_mb: float = 25.0,
    max_repo_size_mb: float = 45.0,
    streamlit_startup_timeout_seconds: int = 30,
) -> QualityGatesReport:
    """Execute all 4 deterministic pre-GitHub quality gates and return structured results."""
    ws = workspace_dir.resolve()
    runner = code_runner or SandboxCodeRunner(ws)
    gates = [
        run_gate_ruff(ws, code_runner=runner),
        run_gate_pytest(ws, code_runner=runner, min_tests=min_tests),
        run_gate_security_and_size(
            ws,
            max_single_file_mb=max_single_file_mb,
            max_repo_size_mb=max_repo_size_mb,
        ),
        run_gate_ui_smoke_test(
            ws,
            target_platform=target_platform,
            code_runner=runner,
            startup_timeout_seconds=streamlit_startup_timeout_seconds,
        ),
    ]
    report = QualityGatesReport(
        workspace_dir=ws,
        target_platform=target_platform,
        gates=gates,
    )
    logger.info(
        "Quality Gates (%s, %s): all_passed=%s",
        ws.name,
        target_platform,
        report.all_passed,
    )
    return report
