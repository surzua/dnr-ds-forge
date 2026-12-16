"""Isolated per-project `.venv` lifecycle manager for generated DS workspaces."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

# Strict allowlist of host environment variables passed into workspace subprocesses.
# Prevents `.env` secrets (GITHUB_PAT, VERCEL_TOKEN, HF_TOKEN, TELEGRAM_BOT_TOKEN,
# *_API_KEYS) from leaking to LLM-generated scripts.
SANDBOX_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "HOME",
    "TMPDIR",
    "TMP",
    "TEMP",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "USER",
    "LOGNAME",
    "MPLCONFIGDIR",
    "PYTHONIOENCODING",
    "UV_CACHE_DIR",
    "XDG_CACHE_HOME",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
)

# Curated allowlist of safe PyPI DS package names accepted from LLM `extra_packages`.
ALLOWED_EXTRA_DS_PACKAGES: frozenset[str] = frozenset(
    {
        "altair",
        "beautifulsoup4",
        "catboost",
        "chardet",
        "charset-normalizer",
        "duckdb",
        "fastparquet",
        "geopandas",
        "holidays",
        "httpx",
        "joblib",
        "lightgbm",
        "lxml",
        "matplotlib",
        "networkx",
        "numpy",
        "openpyxl",
        "optuna",
        "pandas",
        "plotly",
        "pmdarima",
        "polars",
        "prophet",
        "pyarrow",
        "pycountry",
        "pydantic",
        "python-dateutil",
        "pytz",
        "pyyaml",
        "requests",
        "scikit-learn",
        "scikit-optimize",
        "scipy",
        "seaborn",
        "shap",
        "shapely",
        "statsmodels",
        "streamlit",
        "tabulate",
        "tqdm",
        "unidecode",
        "xgboost",
        "xlrd",
    }
)

_SAFE_PKG_SPEC_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?P<spec>(?:[<>=!~]=?)[0-9][A-Za-z0-9.*,-]*)?$"
)


def sanitize_extra_packages(packages: Sequence[str] | None) -> list[str]:
    """Filter LLM-requested pip specs against `ALLOWED_EXTRA_DS_PACKAGES` (blocks URLs/flags)."""
    if not packages:
        return []
    safe: list[str] = []
    seen: set[str] = set()
    for raw in packages:
        item = (raw or "").strip()
        if not item or item.startswith("-") or "@" in item or "://" in item or "/" in item:
            logger.warning("Rejected unsafe extra_package spec from LLM: %r", raw)
            continue
        match = _SAFE_PKG_SPEC_RE.match(item)
        if not match:
            logger.warning("Rejected malformed extra_package spec from LLM: %r", raw)
            continue
        normalized_name = match.group("name").lower().replace("_", "-")
        if normalized_name not in ALLOWED_EXTRA_DS_PACKAGES:
            logger.warning("Rejected non-allowlisted extra_package from LLM: %r", raw)
            continue
        if normalized_name not in seen:
            seen.add(normalized_name)
            safe.append(item)
    return safe

DEFAULT_BASE_DS_PACKAGES: tuple[str, ...] = (
    "pandas>=2.2.0",
    "numpy>=1.26.0",
    "openpyxl>=3.1.0",
    "httpx>=0.27.0",
    "pytest>=8.3.0",
    "ruff>=0.7.0",
)

DEFAULT_MODELING_PACKAGES: tuple[str, ...] = (
    "scikit-learn>=1.5.0",
    "scipy>=1.13.0",
    "statsmodels>=0.14.0",
    "joblib>=1.4.0",
)

OPTIONAL_MODELING_PACKAGES: tuple[tuple[str, str], ...] = (
    ("lightgbm>=4.5.0", "lightgbm"),
    ("shap>=0.46.0", "shap"),
)

DEFAULT_STREAMLIT_APP_PACKAGES: tuple[str, ...] = (
    "streamlit>=1.39.0",
)


class VenvCreationError(RuntimeError):
    """Raised when creating or provisioning a workspace `.venv` fails."""


class WorkspaceVenvManager:
    """Creates and manages an isolated `.venv` inside a weekly project workspace."""

    def __init__(
        self,
        workspace_dir: Path,
        *,
        venv_name: str = ".venv",
        prefer_uv: bool = True,
        base_python: str | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.venv_dir = self.workspace_dir / venv_name
        self.prefer_uv = prefer_uv
        self.base_python = base_python or sys.executable
        self._uv_bin = shutil.which("uv") if prefer_uv else None

    @property
    def bin_dir(self) -> Path:
        scripts = self.venv_dir / "Scripts"
        if os.name == "nt" or (scripts.exists() and not (self.venv_dir / "bin").exists()):
            return scripts
        return self.venv_dir / "bin"

    @property
    def python_executable(self) -> Path:
        exe = "python.exe" if os.name == "nt" else "python"
        return self.bin_dir / exe

    @property
    def pytest_executable(self) -> Path:
        exe = "pytest.exe" if os.name == "nt" else "pytest"
        return self.bin_dir / exe

    @property
    def ruff_executable(self) -> Path:
        exe = "ruff.exe" if os.name == "nt" else "ruff"
        return self.bin_dir / exe

    def exists(self) -> bool:
        return self.python_executable.exists()

    def ensure_venv(self, timeout_seconds: int = 180) -> Path:
        """Create the isolated `.venv` if missing and return its python executable path."""
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        if self.exists():
            return self.python_executable

        start = time.monotonic()
        if self._uv_bin:
            cmd = [
                self._uv_bin,
                "venv",
                "--python",
                self.base_python,
                str(self.venv_dir),
            ]
            logger.info("Creating isolated workspace venv with uv at %s", self.venv_dir)
            proc = subprocess.run(
                cmd,
                cwd=str(self.workspace_dir),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            if proc.returncode == 0 and self.exists():
                logger.info(
                    "Created uv venv at %s in %.2fs",
                    self.venv_dir,
                    time.monotonic() - start,
                )
                return self.python_executable
            logger.warning(
                "uv venv failed (rc=%d), falling back to stdlib venv: %s",
                proc.returncode,
                (proc.stderr or proc.stdout).strip()[:400],
            )

        cmd = [self.base_python, "-m", "venv", str(self.venv_dir)]
        logger.info("Creating isolated workspace venv with stdlib venv at %s", self.venv_dir)
        proc = subprocess.run(
            cmd,
            cwd=str(self.workspace_dir),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if proc.returncode != 0 or not self.exists():
            raise VenvCreationError(
                f"Failed to create workspace venv at {self.venv_dir} (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout).strip()[:800]}"
            )
        logger.info(
            "Created stdlib venv at %s in %.2fs",
            self.venv_dir,
            time.monotonic() - start,
        )
        return self.python_executable

    def install_packages(
        self,
        packages: Sequence[str],
        *,
        timeout_seconds: int = 300,
    ) -> tuple[int, str, str]:
        """Install Python packages into the workspace `.venv`."""
        cleaned = [pkg.strip() for pkg in packages if pkg and pkg.strip()]
        if not cleaned:
            return 0, "", ""

        python_exe = self.ensure_venv()
        start = time.monotonic()

        if self._uv_bin:
            cmd = [
                self._uv_bin,
                "pip",
                "install",
                "--python",
                str(python_exe),
                *cleaned,
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(self.workspace_dir),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            if proc.returncode == 0:
                logger.info(
                    "Installed %d packages with uv in %.2fs: %s",
                    len(cleaned),
                    time.monotonic() - start,
                    ", ".join(cleaned),
                )
                return proc.returncode, proc.stdout, proc.stderr
            logger.warning(
                "uv pip install failed (rc=%d), trying pip fallback: %s",
                proc.returncode,
                (proc.stderr or proc.stdout).strip()[:400],
            )

        cmd = [str(python_exe), "-m", "pip", "install", "--quiet", *cleaned]
        proc = subprocess.run(
            cmd,
            cwd=str(self.workspace_dir),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if proc.returncode != 0:
            raise VenvCreationError(
                f"Failed to install packages {cleaned} into {self.venv_dir} (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout).strip()[:1000]}"
            )
        return proc.returncode, proc.stdout, proc.stderr

    def ensure_base_ds_packages(
        self,
        extra_packages: Sequence[str] | None = None,
        *,
        timeout_seconds: int = 300,
    ) -> Path:
        """Ensure `.venv` exists and has the baseline DS + test + lint stack installed."""
        python_exe = self.ensure_venv()
        requested = list(DEFAULT_BASE_DS_PACKAGES)
        if extra_packages:
            for pkg in extra_packages:
                if pkg not in requested:
                    requested.append(pkg)

        if not self._imports_available(["pandas", "numpy", "openpyxl", "httpx", "pytest", "ruff"]):
            self.install_packages(requested, timeout_seconds=timeout_seconds)
        elif extra_packages:
            self.install_packages(list(extra_packages), timeout_seconds=timeout_seconds)
        return python_exe

    def ensure_modeling_packages(
        self,
        extra_packages: Sequence[str] | None = None,
        *,
        install_optional: bool = True,
        timeout_seconds: int = 360,
    ) -> list[str]:
        """Ensure core ML/stats packages are installed and probe optional ones (lightgbm, shap).

        Returns the list of verified importable modeling modules in this workspace `.venv`.
        """
        self.ensure_base_ds_packages(timeout_seconds=timeout_seconds)
        core_imports = ["sklearn", "scipy", "statsmodels", "joblib"]
        if not self._imports_available(core_imports):
            self.install_packages(list(DEFAULT_MODELING_PACKAGES), timeout_seconds=timeout_seconds)

        if extra_packages:
            self.install_packages(list(extra_packages), timeout_seconds=timeout_seconds)

        available = [mod for mod in core_imports if self._imports_available([mod])]
        if install_optional:
            for pkg_spec, import_name in OPTIONAL_MODELING_PACKAGES:
                if self._imports_available([import_name]):
                    available.append(import_name)
                    continue
                try:
                    self.install_packages([pkg_spec], timeout_seconds=timeout_seconds)
                    if self._imports_available([import_name]):
                        available.append(import_name)
                    else:
                        logger.warning(
                            "Optional package '%s' installed but failed runtime import check (e.g. missing native lib); skipping.",
                            import_name,
                        )
                except Exception as exc:
                    logger.warning(
                        "Optional modeling package '%s' unavailable (%s); continuing with scikit-learn/statsmodels.",
                        pkg_spec,
                        exc,
                    )
        return available

    def ensure_app_packages(
        self,
        *,
        target_platform: str = "hf_spaces",
        extra_packages: Sequence[str] | None = None,
        timeout_seconds: int = 360,
    ) -> list[str]:
        """Ensure runtime packages for the generated app (e.g. streamlit) exist in `.venv`."""
        self.ensure_base_ds_packages(timeout_seconds=timeout_seconds)
        installed: list[str] = []
        if target_platform == "hf_spaces":
            if not self._imports_available(["streamlit"]):
                self.install_packages(
                    list(DEFAULT_STREAMLIT_APP_PACKAGES),
                    timeout_seconds=timeout_seconds,
                )
            if self._imports_available(["streamlit"]):
                installed.append("streamlit")
        if extra_packages:
            self.install_packages(list(extra_packages), timeout_seconds=timeout_seconds)
        return installed

    def _imports_available(self, modules: Sequence[str]) -> bool:
        """Quick check whether required modules/tools are already installed in the venv."""
        if not self.exists():
            return False
        python_modules = [m for m in modules if m != "ruff"]
        if "ruff" in modules and not self.ruff_executable.exists():
            return False
        if not python_modules:
            return True
        code = "; ".join(f"import {mod}" for mod in python_modules)
        proc = subprocess.run(
            [str(self.python_executable), "-c", code],
            cwd=str(self.workspace_dir),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return proc.returncode == 0

    def build_env(self, extra_env: dict[str, str] | None = None) -> dict[str, str]:
        """Build an isolated subprocess environment pinned to this workspace `.venv`.

        Only allowlisted system variables are inherited from `os.environ`, ensuring
        host secrets (GitHub/Vercel/HF/Telegram/LLM keys) are never exposed to
        LLM-generated scripts or tests running inside the workspace.
        """
        env: dict[str, str] = {}
        for key in SANDBOX_ENV_ALLOWLIST:
            val = os.environ.get(key)
            if val is not None:
                env[key] = val
        env["VIRTUAL_ENV"] = str(self.venv_dir)
        existing_path = env.get("PATH", "")
        env["PATH"] = (
            f"{self.bin_dir}{os.pathsep}{existing_path}" if existing_path else str(self.bin_dir)
        )
        env["PYTHONPATH"] = str(self.workspace_dir)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["MPLBACKEND"] = "Agg"
        env.pop("PYTHONHOME", None)
        if extra_env:
            env.update(extra_env)
        return env
