import numpy as np
import pytest

from deployment.model_server.tools.zmq_policy_server import pack, unpack


@pytest.mark.parametrize("value", [True, False])
def test_numpy_boolean_in_policy_info(value):
    response = ({"arm": np.zeros((1, 2, 3), dtype=np.float32)}, {"done": np.bool_(value)})
    actions, info = unpack(pack(response))
    assert info["done"] is value
    np.testing.assert_array_equal(actions["arm"], response[0]["arm"])


def test_boolean_arrays_keep_their_dtype_and_shape():
    mask = np.array([[True, False]])
    result = unpack(pack(mask))
    assert result.dtype == mask.dtype
    np.testing.assert_array_equal(result, mask)
