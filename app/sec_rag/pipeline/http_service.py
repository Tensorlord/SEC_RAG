"""Composition and process entry point for the HTTP pipeline transport."""

from __future__ import annotations

import os
import sys

from sec_rag.pipeline.application import ConfigurationError
from sec_rag.pipeline.http_transport import LISTEN_HOST, HttpTransport, load_http_config, serve_http
from sec_rag.pipeline.service_runtime import run_service
from sec_rag.pipeline.stage_events import configure_stage_event_logging


async def _serve(config_path: str | None, http_config) -> None:
    from sec_rag.pipeline.runtime import create_application
    from sec_rag.pipeline.service_runtime import close_runtime_resources

    application = create_application(config_path)
    try:
        initialize = getattr(application.index, "initialize", None)
        if initialize is not None:
            await initialize(vector_size=application.embedder.dimensions)
        await serve_http(
            HttpTransport(application, http_config),
            LISTEN_HOST,
            http_config.listen_port,
        )
    finally:
        await close_runtime_resources(application._runtime_resources)


def main() -> int:
    configure_stage_event_logging()
    config_path = os.environ.get("SEC_RAG_CONFIG")
    try:
        http_config = load_http_config(config_path)
        run_service(_serve(config_path, http_config))
    except ConfigurationError as exc:
        # The message of a configuration error names a key or a secret, never a value.
        sys.stderr.write(f"sec-rag-http: configuration_error: {exc}\n")
        return 3
    except KeyboardInterrupt:
        return 0
    except Exception:
        sys.stderr.write("sec-rag-http: internal_error\n")
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
