import logging

import pytest
from conftest import FakeClient, response

from legion import LLM


def test_A15_A18_metadata_only(caplog):
    key, prompt = "secret-key", "prompt-text"
    logger = logging.getLogger("legion")
    before = (list(logger.handlers), logger.level, logging.getLogger().level)
    llm = LLM("m", api_key=key, client=FakeClient(response(model=f"m-{key}")))
    assert before == (list(logger.handlers), logger.level, logging.getLogger().level)
    assert key not in repr(llm)
    with caplog.at_level(logging.DEBUG, logger="legion"):
        llm.complete([{"role": "user", "content": prompt}])
    records = [r for r in caplog.records if r.name == "legion"]
    assert len(records) == 1
    record = records[0]
    assert record.model == "m-[REDACTED]"
    assert record.message_count == 1 and record.latency >= 0
    assert record.usage == dict(prompt_tokens=2, completion_tokens=3, total_tokens=5)
    assert not record.exc_info
    assert key not in str(record.__dict__)
    assert prompt not in str(record.__dict__)


def test_A18_failure_does_not_log_provider_error(caplog):
    with caplog.at_level(logging.DEBUG, logger="legion"), pytest.raises(RuntimeError):
        LLM("m", client=FakeClient(error=RuntimeError("sensitive"))).complete(
            [{"role": "user", "content": "prompt-text"}]
        )
    assert not [r for r in caplog.records if r.name == "legion"]
