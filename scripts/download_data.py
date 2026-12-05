"""Re-download the raw data into data/raw/ and verify it.

Usage (from the repository root):
    python scripts/download_data.py

Tries the official UCI file first and falls back to an exact GitHub mirror.
The result is checked against the statistics published by UCI and against
the SHA-256 hash of the committed CSV.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pdscore import data  # noqa: E402

if __name__ == "__main__":
    path = data.download_raw()
    digest = data.sha256(path)
    status = "matches" if digest == data.SHA256 else "DIFFERS FROM"
    print(f"SHA-256 {digest} {status} the committed file")
