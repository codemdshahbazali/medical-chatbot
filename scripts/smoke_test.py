"""Smoke-test an installed server without calling any model.

Usage: python scripts/smoke_test.py http://127.0.0.1:8000 [--ready]
"""

import sys
import time
import urllib.error
import urllib.request


def status(url: str) -> int:
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def wait_until_healthy(base_url: str, attempts: int = 60) -> None:
    for _ in range(attempts):
        try:
            if status(f"{base_url}/health") == 200:
                return
        except OSError:
            pass
        time.sleep(1)
    sys.exit("The server did not become healthy")


def main() -> None:
    base_url = sys.argv[1].rstrip("/")
    expected = {
        "/chat": 200,
        "/static/js/index.js": 200,
        "/static/css/index.css": 200,
        "/ready": 200 if "--ready" in sys.argv else 503,
    }
    wait_until_healthy(base_url)
    results = {path: status(base_url + path) for path in expected}
    print(results)
    if results != expected:
        sys.exit(f"Expected {expected}")


if __name__ == "__main__":
    main()
