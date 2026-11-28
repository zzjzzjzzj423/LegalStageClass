"""Shared pytest fixtures.

``workspace_tmp`` replaces pytest's built-in ``tmp_path`` in this suite: the
built-in fixture creates its directories with ``mkdir(mode=0o700)``, which the
DSH sandbox on Windows records with a broken directory ACL (``mode=0o755`` and
default-mode ``mkdir`` are fine). ``workspace_tmp`` uses a default-mode
``mkdir`` under the workspace instead, so the same tests run both here and on a
normal local machine.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest


@pytest.fixture
def workspace_tmp() -> Path:
    root = Path.cwd() / ".test-tmp" / uuid.uuid4().hex
    root.mkdir(parents=True, exist_ok=True)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)
