import socket
import threading
import time

import numpy as np

from evaluation.robotwin.mock_policy_server import MockPolicy
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy
from wan_va.utils.Simple_Remote_Infer.deploy.websocket_policy_server import (
    WebsocketPolicyServer,
)


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_mock_server_speaks_the_policy_protocol():
    port = _free_port()
    policy = MockPolicy(seed=0)
    server = WebsocketPolicyServer(policy, host="127.0.0.1", port=port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.5)
    client = WebsocketClientPolicy(host="127.0.0.1", port=port)

    assert client.infer({"reset": True, "use_icl": True}).keys() <= {"server_timing"}
    action = client.infer({"obs": {}, "prompt": "x"})["action"]
    assert action.shape == (16, 2, 16) and action.shape[2] % 4 == 0
    # relative EE pose with identity rotation and open grippers, as the client expects
    np.testing.assert_allclose(action[3:7, 0, 0], [0, 0, 0, 1])
    np.testing.assert_allclose(action[[7, 15]], 1.0)
    assert client.infer({"obs": [], "compute_kv_cache": True}).keys() <= {"server_timing"}
    assert policy.calls == {"reset": 1, "infer": 1, "kv": 1}
