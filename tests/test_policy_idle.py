import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from deployment.model_server.tools import msgpack_numpy
from deployment.model_server.tools import websocket_policy_server as server


def test_inference_time_does_not_consume_idle_budget(monkeypatch):
    now = 0.0

    def predict_action(**kwargs):
        nonlocal now
        now += 30
        return {}

    def clock():
        return now

    monkeypatch.setattr(server, "time", SimpleNamespace(time=clock, monotonic=clock))
    policy = server.WebsocketPolicyServer(SimpleNamespace(predict_action=predict_action), idle_timeout=10)
    ws = SimpleNamespace(
        remote_address="test",
        send=AsyncMock(),
        recv=AsyncMock(side_effect=[msgpack_numpy.packb({}), asyncio.CancelledError()]),
    )

    async def exercise():
        with pytest.raises(asyncio.CancelledError):
            await policy._handler(ws)

        listener = SimpleNamespace(close=Mock(), wait_closed=AsyncMock())
        ticks = []

        async def tick(seconds):
            nonlocal now
            now += seconds
            ticks.append(now)
            assert len(ticks) <= 4

        monkeypatch.setattr(server, "asyncio", SimpleNamespace(sleep=tick))
        await policy._idle_watchdog(listener)
        assert ticks[-1] - 30 >= 10
        listener.close.assert_called_once()

    asyncio.run(exercise())
