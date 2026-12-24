"""Run Qwen in a separate Python environment over a private local socket pair."""

from contextlib import contextmanager
from multiprocessing.connection import Connection
from pathlib import Path
import socket
import subprocess
import sys


@contextmanager
def open_policy(python, options):
    # LIBERO and the model often require different Python and PyTorch versions.
    parent, child = socket.socketpair()
    with parent, child:
        process = subprocess.Popen([python, str(Path(__file__).resolve()), str(child.fileno())],
                                   pass_fds=(child.fileno(),))
        child.close()
        with Connection(parent.detach()) as channel:
            try:
                channel.send(options)
                if channel.recv() != "ready":
                    raise RuntimeError("Unexpected response while loading the StarRUA policy")

                def predict(state, views, instruction, *, standard_camera=True):
                    frames = [(view.shape[1], view.shape[0], view.tobytes()) for view in views]
                    channel.send((instruction, state, frames, standard_camera))
                    return channel.recv()

                yield predict
                channel.send(None)
                if process.wait() != 0:
                    raise RuntimeError("StarRUA policy exited unsuccessfully")
            except (EOFError, BrokenPipeError, ConnectionResetError) as error:
                raise RuntimeError("StarRUA policy process disconnected. See its error output above.") from error
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


def serve(fd):
    from PIL import Image
    from starRUA.eval_files.robot_tasks.starrua_libero_policy import (
        InvalidResponse, PolicyContextLimit, StarRUALiberoPolicy,
    )

    with Connection(fd) as channel:
        policy = StarRUALiberoPolicy(**channel.recv())
        channel.send("ready")
        while (request := channel.recv()) is not None:
            instruction, state, frames, standard_camera = request
            if instruction is not None:
                policy.reset(instruction, standard_camera=standard_camera)
            images = [Image.frombytes("RGB", (width, height), raw) for width, height, raw in frames]
            try:
                response, action = policy.act(state, *images)
                result = {"response": response, "action": action}
            except InvalidResponse as error:
                result = {"stop_reason": error.stop_reason, "error": str(error), "response": error.response}
            except PolicyContextLimit as error:
                result = {"stop_reason": "context_limit", "error": str(error)}
            channel.send(result)


if __name__ == "__main__":
    serve(int(sys.argv[1]))
