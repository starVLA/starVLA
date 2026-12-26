import asyncio

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from deployment.model_server.tools import msgpack_numpy
from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer


def test_non_dict_messages_do_not_close_the_connection(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    async def exercise():
        policy_server = WebsocketPolicyServer(None, metadata={"ready": True})
        async with serve(policy_server._handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as client:
                assert msgpack_numpy.unpackb(await client.recv()) == {"ready": True}
                for message in ([], None, "infer"):
                    await client.send(msgpack_numpy.packb(message))
                    response = msgpack_numpy.unpackb(await client.recv())
                    assert response["ok"] is False
                    assert response["status"] == "error"
                    assert "dict" in response["error"]["message"]

                await client.send(msgpack_numpy.packb({"type": "ping", "request_id": "next"}))
                response = msgpack_numpy.unpackb(await client.recv())
                assert response["ok"] is True
                assert response["request_id"] == "next"

    asyncio.run(asyncio.wait_for(exercise(), timeout=10))
