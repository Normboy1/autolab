import pytest


@pytest.fixture
def verifies(record_property):
    """Names the requirements that a test proves; tools/trace.py reads them from the report."""
    return lambda ids: record_property("verifies", ids)
