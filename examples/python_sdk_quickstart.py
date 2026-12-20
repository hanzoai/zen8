#!/usr/bin/env python3
"""Zen 8 Public Example: Python Quickstart (Zen 7 Today + Zen 8 Research Preview).

Zero-dependency Python 3.10+ script demonstrating:
  1. Calling open-weight Zen 7 today via Hanzo Cloud or local `hanzo-engine`.
  2. Routing to the Zen 8 Selected-Researcher preview when `ZEN8_PREVIEW_TOKEN`
     is configured.

NOTE: Full Zen 8 weights, proprietary training pipelines, and autonomous
research orchestrators are Private Research Previews available exclusively to
Selected Researchers, Alpha Testers, and Design Partners:
  - Research Access:                https://hanzo.ai/research-access
  - Beta & Hardware Partner Signup: https://hanzo.ai/beta/research
  - General Beta Enrollment:        https://hanzo.ai/beta
  - Open-Weight Zen 7 & Docs:       https://hanzo.ai | https://docs.hanzo.ai

Usage:
  python3 examples/python_sdk_quickstart.py --dry-run
  HANZO_API_KEY=... python3 examples/python_sdk_quickstart.py
  HANZO_API_KEY=... ZEN8_PREVIEW_TOKEN=... python3 examples/python_sdk_quickstart.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

DEFAULT_BASE_URL = "https://api.hanzo.ai/v1"
ZEN7_OPEN_WEIGHT_MODEL = "zen7-35b-a3b"
ZEN8_PREVIEW_MODEL = "zen8-research-preview"

RESEARCH_ACCESS_URL = "https://hanzo.ai/research-access"
BETA_RESEARCH_URL = "https://hanzo.ai/beta/research"


@dataclass(frozen=True)
class HanzoClientConfig:
    base_url: str
    api_key: str | None
    zen8_preview_token: str | None
    qsa_unlimited_window: bool = True
    qsa_window_tokens: int = 16384

    @property
    def selected_model(self) -> str:
        if self.zen8_preview_token:
            return ZEN8_PREVIEW_MODEL
        return ZEN7_OPEN_WEIGHT_MODEL


def build_chat_request(
    config: HanzoClientConfig,
    prompt: str,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    endpoint = f"{config.base_url.rstrip('/')}/chat/completions"
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "X-Hanzo-QSA-Unlimited-Window": str(config.qsa_unlimited_window).lower(),
        "X-Hanzo-QSA-Window-Tokens": str(config.qsa_window_tokens),
    }
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    if config.zen8_preview_token:
        headers["X-Hanzo-Research-Preview-Token"] = config.zen8_preview_token

    body: dict[str, Any] = {
        "model": config.selected_model,
        "temperature": 0.2,
        "max_tokens": 256,
        "messages": [
            {
                "role": "system",
                "content": "You are a concise, helpful engineering assistant.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    return endpoint, headers, body


def call_hanzo_chat(
    endpoint: str,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def redact_headers(headers: dict[str, str]) -> dict[str, str]:
    redacted = dict(headers)
    if "Authorization" in redacted:
        redacted["Authorization"] = "Bearer <redacted>"
    if "X-Hanzo-Research-Preview-Token" in redacted:
        redacted["X-Hanzo-Research-Preview-Token"] = "<redacted>"
    return redacted


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Call open-weight Zen 7 today or Zen 8 Selected-Researcher preview via Hanzo Cloud."
    )
    parser.add_argument(
        "--prompt",
        default="Summarize the trade-off between linear-time recurrent layers and bounded sliding-window attention.",
        help="User prompt to send to the model.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved endpoint, headers, and JSON body without making a network request.",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    config = HanzoClientConfig(
        base_url=os.environ.get("HANZO_BASE_URL", DEFAULT_BASE_URL),
        api_key=os.environ.get("HANZO_API_KEY"),
        zen8_preview_token=os.environ.get("ZEN8_PREVIEW_TOKEN"),
    )

    if not config.zen8_preview_token:
        print(
            "[info] ZEN8_PREVIEW_TOKEN not set -> using open-weight Zen 7 "
            f"({ZEN7_OPEN_WEIGHT_MODEL}).",
            file=sys.stderr,
        )
        print(
            f"[info] Selected Researchers can apply for Zen 8 preview at {RESEARCH_ACCESS_URL}",
            file=sys.stderr,
        )
        print(
            f"[info] Hardware partners can submit chipset profiles at {BETA_RESEARCH_URL}",
            file=sys.stderr,
        )

    endpoint, headers, body = build_chat_request(config, args.prompt)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "endpoint": endpoint,
                    "headers": redact_headers(headers),
                    "body": body,
                },
                indent=2,
            )
        )
        return 0

    is_local = config.base_url.startswith(("http://127.0.0.1", "http://localhost"))
    if not is_local and not config.api_key:
        print(
            "Error: set HANZO_API_KEY for Hanzo Cloud, pass --dry-run, or set "
            "HANZO_BASE_URL=http://127.0.0.1:36900/v1 for local hanzo-engine.",
            file=sys.stderr,
        )
        return 1

    try:
        response = call_hanzo_chat(endpoint, headers, body)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP {exc.code} from {endpoint}: {detail}", file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"Network error calling {endpoint}: {exc.reason}", file=sys.stderr)
        return 1

    choices = response.get("choices", [])
    if not choices:
        print(json.dumps(response, indent=2))
        return 0

    message = choices[0].get("message", {})
    print(message.get("content", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
