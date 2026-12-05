"""Structure check for .github/dependabot.yml (release hygiene, V6C slice A).

Offline and read-only. It cannot prove GitHub accepts the file; GitHub validates it when pushed.
PyYAML is available here through `uvicorn[standard]` in requirements.txt (it is not declared directly).
"""

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / ".github" / "dependabot.yml"
EXPECTED = {("pip", "/"), ("github-actions", "/")}
MAX_OPEN_PRS = 3


@pytest.fixture(scope="module")
def updates():
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert data["version"] == 2
    return data["updates"]


def test_expected_ecosystems_and_directories_exactly(updates):
    assert {(u["package-ecosystem"], u["directory"]) for u in updates} == EXPECTED


def test_every_directory_holds_its_manifest(updates):
    assert (REPO_ROOT / "requirements.txt").is_file()
    assert list((REPO_ROOT / ".github" / "workflows").glob("*.yml"))


def test_weekly_low_limit_and_python_grouped(updates):
    for u in updates:
        assert u["schedule"]["interval"] == "weekly"
        assert 1 <= u["open-pull-requests-limit"] <= MAX_OPEN_PRS
        if u["package-ecosystem"] == "pip":
            assert u.get("groups")


def test_no_ecosystem_listed_without_a_manifest():
    # If a Dockerfile or package.json is ever added, this reminder fails and the config must be extended deliberately.
    assert not (REPO_ROOT / "Dockerfile").exists()
    assert not (REPO_ROOT / "package.json").exists()
