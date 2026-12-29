"""Open data connectors (Chile + Global) and HTTP/tabular verification tools."""

from dnr_ds_forge.tools.ckan_chile import CKANChileConnector, CKANDataset, CKANResource
from dnr_ds_forge.tools.economic_chile import (
    MINDICADOR_CATALOG,
    MindicadorChileConnector,
)
from dnr_ds_forge.tools.global_open_data import (
    GlobalOpenDataConnector,
    OpenDataCandidate,
    OpenDataToolkit,
)
from dnr_ds_forge.tools.http_data_inspector import (
    DataDownloadError,
    TabularInspection,
    compute_sha256,
    detect_csv_header_row,
    detect_encoding,
    detect_fake_html_or_waf,
    download_and_verify_dataset,
    inspect_tabular_file,
    sniff_csv_delimiter,
)

__all__ = [
    "MINDICADOR_CATALOG",
    "CKANChileConnector",
    "CKANDataset",
    "CKANResource",
    "DataDownloadError",
    "GlobalOpenDataConnector",
    "MindicadorChileConnector",
    "OpenDataCandidate",
    "OpenDataToolkit",
    "TabularInspection",
    "compute_sha256",
    "detect_csv_header_row",
    "detect_encoding",
    "detect_fake_html_or_waf",
    "download_and_verify_dataset",
    "inspect_tabular_file",
    "sniff_csv_delimiter",
]
