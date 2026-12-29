"""Windows desktop launcher for the Databricks scanner."""

from __future__ import annotations

import logging
import os
import queue
import socket
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import messagebox

import uvicorn
from fastapi import FastAPI

from datapulse.ledger.postgres_audit_ledger import resolve_postgres_dsn
from datapulse.ui.ui_launcher import (
    DEFAULT_REQUEST_ID_COLUMN,
    create_databricks_scanner_app,
)


def create_desktop_app(config_directory: Path) -> FastAPI:
    """Load per-user configuration and verify the approved PostgreSQL ledger."""
    profile = config_directory / "scanner-profile.yml"
    policy = config_directory / "ledger_target.yml"
    for path in (profile, policy):
        if not path.is_file():
            raise FileNotFoundError(f"Required configuration file is missing: {path}")

    dsn = resolve_postgres_dsn(None, env_file=config_directory / ".env")
    if not dsn:
        raise ValueError(
            f"PostgreSQL connection settings are required in {config_directory / '.env'} "
            "or the process environment."
        )
    return create_databricks_scanner_app(
        profile_path=profile,
        postgres_dsn=dsn,
        request_id_column=os.environ.get(
            "DATAPULSE_REQUEST_ID_COLUMN", DEFAULT_REQUEST_ID_COLUMN
        ),
        ledger_policy_path=policy,
    )


class DesktopLauncher:
    def __init__(self, root: tk.Tk, config_directory: Path) -> None:
        self.root = root
        self.config_directory = config_directory
        self.server: uvicorn.Server | None = None
        self.url: str | None = None
        self.errors: queue.SimpleQueue[Exception] = queue.SimpleQueue()
        self.stopping = threading.Event()
        self.opened = False

        root.title("DataPulse Scanner")
        root.resizable(False, False)
        self.status = tk.StringVar(value="Starting scanner...")
        tk.Label(root, textvariable=self.status, padx=24, pady=16).pack()
        self.open_button = tk.Button(
            root, text="Open Scanner", command=self.open_browser
        )
        self.open_button.pack(pady=(0, 8))
        self.open_button.config(state=tk.DISABLED)
        tk.Button(root, text="Exit", command=self.stop).pack(pady=(0, 16))
        root.protocol("WM_DELETE_WINDOW", self.stop)

        self.worker = threading.Thread(target=self._serve, daemon=True)
        self.worker.start()
        root.after(100, self._poll)

    def _serve(self) -> None:
        diagnostic_logger = logging.getLogger("datapulse.ui.fastapi_app")
        original_log_level = diagnostic_logger.level
        diagnostic_handler: logging.FileHandler | None = None
        try:
            self.config_directory.mkdir(parents=True, exist_ok=True)
            diagnostic_handler = logging.FileHandler(
                self.config_directory / "scanner-diagnostics.log",
                encoding="utf-8",
            )
            diagnostic_handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s %(message)s")
            )
            diagnostic_logger.addHandler(diagnostic_handler)
            diagnostic_logger.setLevel(logging.ERROR)
            app = create_desktop_app(self.config_directory)
            if self.stopping.is_set():
                return
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen(128)
                self.url = f"http://127.0.0.1:{listener.getsockname()[1]}"
                self.server = uvicorn.Server(
                    uvicorn.Config(app, log_config=None, access_log=False)
                )
                if self.stopping.is_set():
                    return
                self.server.run(sockets=[listener])
                if not self.stopping.is_set():
                    raise RuntimeError("The scanner service stopped unexpectedly.")
        except Exception as exc:
            if diagnostic_handler is not None:
                diagnostic_logger.exception(
                    "[DP-DIAG] Desktop scanner startup or service failed."
                )
            self.errors.put(exc)
        finally:
            if diagnostic_handler is not None:
                diagnostic_logger.removeHandler(diagnostic_handler)
                diagnostic_handler.close()
                diagnostic_logger.setLevel(original_log_level)

    def _poll(self) -> None:
        if not self.errors.empty():
            error = self.errors.get()
            messagebox.showerror(
                "DataPulse Scanner", f"Unable to run scanner:\n{error}"
            )
            self.root.destroy()
            return
        if self.stopping.is_set():
            if not self.worker.is_alive():
                self.root.destroy()
                return
            if self.server is not None:
                self.server.should_exit = True
        elif self.server is not None and self.server.started and not self.opened:
            self.opened = True
            self.status.set("Scanner is running. Keep this window open.")
            self.open_button.config(state=tk.NORMAL)
            self.open_browser()
        elif not self.worker.is_alive():
            messagebox.showerror(
                "DataPulse Scanner", "The scanner service stopped unexpectedly."
            )
            self.root.destroy()
            return
        self.root.after(100, self._poll)

    def open_browser(self) -> None:
        if self.url:
            try:
                opened = webbrowser.open(self.url)
            except webbrowser.Error:
                opened = False
            if not opened:
                messagebox.showinfo(
                    "DataPulse Scanner", f"Open this address:\n{self.url}"
                )

    def stop(self) -> None:
        self.stopping.set()
        self.status.set("Stopping scanner...")
        self.open_button.config(state=tk.DISABLED)
        if self.server is not None:
            self.server.should_exit = True


def main() -> None:
    root = tk.Tk()
    DesktopLauncher(root, Path.home() / "Documents" / "DataPulse")
    root.mainloop()


def verify_bundle() -> None:
    """Verify dependencies and report resources in a frozen prototype."""
    import importlib
    import importlib.util

    from databricks.sql.thrift_api.TCLIService import ttypes
    from thrift.protocol import TBinaryProtocol
    from thrift.transport import TTransport

    from datapulse.coordinator.check_execution_engine import CheckExecutionEngine
    from datapulse.presentation.html_report_generator import HtmlReportGenerator

    if getattr(sys, "frozen", False) and importlib.util.find_spec("duckdb") is not None:
        raise RuntimeError("The desktop bundle unexpectedly contains DuckDB.")
    importlib.import_module("databricks.sql")
    importlib.import_module("psycopg")
    transport = TTransport.TMemoryBuffer()
    protocol = TBinaryProtocol.TBinaryProtocolAccelerated(transport)
    if protocol._fast_encode is None:
        raise RuntimeError(
            "The desktop bundle is missing the accelerated Thrift serializer."
        )
    request = ttypes.TOpenSessionReq(
        client_protocol=ttypes.TProtocolVersion.HIVE_CLI_SERVICE_PROTOCOL_V1
    )
    request.write(protocol)
    CheckExecutionEngine()
    HtmlReportGenerator(suite_name="verification", target_path="verification")


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify-bundle"]:
        verify_bundle()
    else:
        main()
