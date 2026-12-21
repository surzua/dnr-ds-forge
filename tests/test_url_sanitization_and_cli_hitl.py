"""Regression tests for URL sanitization, SSRF redirect guards, InvalidURL handling, and CLI HITL commands."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from dnr_ds_forge.agents.data_scout import _extract_dnr_direct_urls
from dnr_ds_forge.agents.triage_editor import probe_candidate_sources
from dnr_ds_forge.cli import app
from dnr_ds_forge.contracts.dnr_models import DNRDataSource, DNRHistoryEntry
from dnr_ds_forge.intake.dnr_bridge import _validate_http_url
from dnr_ds_forge.tools.ckan_chile import CKANChileConnector
from dnr_ds_forge.tools.http_data_inspector import (
    DataDownloadError,
    download_and_verify_dataset,
    extract_first_http_url,
    extract_http_urls,
    validate_public_url,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_extract_http_urls_handles_prose_multi_urls_and_punctuation() -> None:
    # Exact failing payload from DNR entry 2026-12-16-002
    assert extract_http_urls(
        "https://www.sii.cl o consulta oficial de subsidios energéticos"
    ) == ["https://www.sii.cl"]

    # Multi-URL field from DNR entry 2026-12-20-002
    assert extract_http_urls(
        "https://portal.beneficiosestudiantiles.cl/ https://chocale.cl/2026/12/noticia/"
    ) == [
        "https://portal.beneficiosestudiantiles.cl/",
        "https://chocale.cl/2026/12/noticia/",
    ]

    # Wrapped in punctuation
    assert extract_first_http_url("Fuente: (https://datos.gob.cl/files/export.csv).") == (
        "https://datos.gob.cl/files/export.csv"
    )

    # No URL present
    assert extract_http_urls("Consulta oficial sin enlace") == []
    assert extract_first_http_url(None) is None


def test_validate_public_url_rejects_malformed_idna_whitespace_port_and_ssrf() -> None:
    bad_urls = [
        "",
        "   ",
        "https://www.sii.cl o consulta oficial de subsidios energéticos",
        "https://datos.gob.cl/path\nwith-newline",
        "https://datos.gob.cl:invalidport/file.csv",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://localhost:8000/data.csv",
        "ftp://datos.gob.cl/data.csv",
    ]
    for bad in bad_urls:
        with pytest.raises(DataDownloadError):
            validate_public_url(bad, resolve_dns=False)

    # Valid public URL passes
    validate_public_url("https://www.sii.cl/destacados/boletas_honorarios/", resolve_dns=False)


@respx.mock
def test_download_rejects_ssrf_redirect_and_malformed_url(tmp_path: Path) -> None:
    # Malformed URL raises DataDownloadError, never uncaught httpx.InvalidURL
    with pytest.raises(DataDownloadError):
        download_and_verify_dataset(
            url="https://www.sii.cl o consulta oficial de subsidios energéticos",
            dest_dir=tmp_path,
            source_name="Malformed",
        )

    # Public URL redirecting to localhost metadata/loopback is blocked by redirect hook
    respx.get("https://datos.gob.cl/redirect-ssrf.csv").mock(
        return_value=httpx.Response(
            302,
            headers={"Location": "http://169.254.169.254/latest/meta-data/"},
        )
    )
    with pytest.raises(DataDownloadError, match=r"SSRF|private|loopback|link-local"):
        download_and_verify_dataset(
            url="https://datos.gob.cl/redirect-ssrf.csv",
            dest_dir=tmp_path,
            source_name="Redirect SSRF",
        )


def test_probe_candidate_sources_sanitizes_dnr_prose_and_never_crashes() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, headers={"content-type": "text/html"})

    entries = [
        DNRHistoryEntry(
            id="2026-12-16-002",
            timestamp=datetime(2026, 12, 16, 14, 0, tzinfo=UTC),
            topic="Calculadora de Subsidio Eléctrico 2027 por Región",
            data_sources=[
                DNRDataSource(
                    name="Subsidio Eléctrico 2027 - SII/MinEnergía",
                    verification_url="https://www.sii.cl o consulta oficial de subsidios energéticos",
                    potential_url_or_query="https://www.sii.cl o consulta oficial de subsidios energéticos",
                )
            ],
        ),
        DNRHistoryEntry(
            id="2026-12-16-bad",
            timestamp=datetime(2026, 12, 16, 15, 0, tzinfo=UTC),
            topic="Malformed URL entry",
            data_sources=[
                DNRDataSource(
                    name="Broken",
                    verification_url="https://[invalid-host:abc",
                )
            ],
        ),
    ]

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        probes = probe_candidate_sources(entries, http_client=client)

    assert "2026-12-16-002" in probes
    assert probes["2026-12-16-002"][0]["url"] == "https://www.sii.cl"
    assert probes["2026-12-16-002"][0]["reachable"] is True
    assert seen_urls == ["https://www.sii.cl"]

    assert "2026-12-16-bad" in probes
    assert probes["2026-12-16-bad"][0]["reachable"] is False
    assert probes["2026-12-16-bad"][0]["error"]


def test_extract_dnr_direct_urls_and_ckan_parse_sanitize_urls() -> None:
    entry = DNRHistoryEntry(
        id="2026-12-20-csv",
        timestamp=datetime(2026, 12, 20, 12, 0, tzinfo=UTC),
        topic="Subsidio eléctrico",
        data_sources=[
            DNRDataSource(
                name="CNE CSV",
                potential_url_or_query="https://datos.gob.cl/files/subsidio_2026.csv o portal alternativo",
            )
        ],
    )
    direct = _extract_dnr_direct_urls(entry)
    assert len(direct) == 1
    assert direct[0]["url"] == "https://datos.gob.cl/files/subsidio_2026.csv"

    parsed = CKANChileConnector._parse_resources(
        [
            {"id": "1", "name": "Bad", "format": "CSV", "url": "https://[bad"},
            {
                "id": "2",
                "name": "Good",
                "format": "CSV",
                "url": "https://datos.gob.cl/files/ok.csv nota extra",
            },
        ],
        only_tabular=True,
    )
    assert [r.url for r in parsed] == ["https://datos.gob.cl/files/ok.csv"]


def test_dnr_bridge_validate_http_url_rejects_spaces() -> None:
    assert _validate_http_url("https://example.vercel.app") == "https://example.vercel.app"
    with pytest.raises(ValueError):
        _validate_http_url("https://example.vercel.app extra text")


def test_cli_exposes_all_github_actions_workflow_commands() -> None:
    runner = CliRunner()
    for cmd_args in (
        ["skip", "--help"],
        ["revise", "--help"],
        ["status", "--help"],
        ["discard", "--help"],
        ["approve", "--help"],
        ["poll-telegram", "--help"],
    ):
        res = runner.invoke(app, cmd_args)
        assert res.exit_code == 0, f"CLI command {cmd_args} failed: {res.output}"

    # Verify every `ds-forge <subcommand>` invoked by weekly_ds_forge.yml exists on the Typer CLI
    workflow_text = (PROJECT_ROOT / ".github" / "workflows" / "weekly_ds_forge.yml").read_text(
        encoding="utf-8"
    )
    invoked_cmds = set(re.findall(r"CMD=\(ds-forge\s+([a-z0-9-]+)", workflow_text))
    assert invoked_cmds >= {"run", "poll-telegram", "resume", "approve", "status", "skip", "discard", "revise"}
    for subcmd in sorted(invoked_cmds):
        res = runner.invoke(app, [subcmd, "--help"])
        assert res.exit_code == 0, f"Workflow subcommand `ds-forge {subcmd}` missing from CLI!"
