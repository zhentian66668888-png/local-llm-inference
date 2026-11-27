# SPDX-License-Identifier: Apache-2.0
"""Run the gateway with uvicorn. Docker Compose is the supported entrypoint."""

from __future__ import annotations

import uvicorn

from local_llm_inference.config import Settings


def main() -> None:
    settings = Settings.from_env()
    uvicorn.run(
        "local_llm_inference.app:app",
        host=settings.host,
        port=settings.port,
        workers=1,
        log_level="info",
    )


if __name__ == "__main__":
    main()
