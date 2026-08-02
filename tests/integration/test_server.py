#!/usr/bin/env python3
"""BlackBox local-server integration smoke test."""

from __future__ import annotations

import json
import os
from urllib.error import HTTPError
from urllib.request import urlopen


BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:4173")


def get(path: str):
    with urlopen(f"{BASE_URL}{path}", timeout=5) as response:
        return response.status, response.read()


def main() -> None:
    status, body = get("/health")
    health = json.loads(body)
    assert status == 200
    assert health["status"] == "ok"

    status, body = get("/")
    assert status == 200
    assert b"Generalization Lab" in body

    status, body = get("/data/demo_payload.json")
    payload = json.loads(body)
    assert status == 200
    assert payload["schema_version"] == "1.0.0"
    assert "truth" not in body.decode("utf-8")

    try:
        get("/data/demo_evaluation.json")
    except HTTPError as error:
        assert error.code == 404
    else:
        raise AssertionError("private evaluation artifact was served")

    print("server integration checks: PASS")


if __name__ == "__main__":
    main()

