import pytest


def pytest_addoption(parser):
    parser.addoption("--work", default=None, help="smoke/real work dir produced by Stage 1")


@pytest.fixture
def work(request):
    w = request.config.getoption("--work")
    if not w:
        pytest.skip("needs --work <dir> from tests/smoke_stage1.sh")
    return w
