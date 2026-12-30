"""Named cameras preserve the complete MuJoCo orientation."""

from unittest.mock import Mock

import mujoco
import numpy as np
import pytest
import viser
import viser.transforms as vtf

from mjviser import ViserMujocoScene


@pytest.mark.parametrize("roll", [0, 90, 180, -45])
def test_named_camera_preserves_roll(monkeypatch, roll):
  model = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <worldbody>
        <geom type="sphere" size=".1"/>
        <camera name="rolled" pos="1 2 3" euler="0 0 {roll}"/>
      </worldbody>
    </mujoco>
  """)
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  server = viser.ViserServer(port=0)
  try:
    scene = ViserMujocoScene(server, model, num_envs=1)
    scene.create_visualization_gui()
    # Use the real Viser camera setter and rotation reconstruction, with
    # only the client transport replaced so no browser is needed.
    client = Mock(spec=viser.ClientHandle)
    client._websock_connection = Mock()
    camera = viser.CameraHandle(client)
    camera._state.update_timestamp = 1.0
    camera._state.position = np.array([0.0, 0.0, 2.0])
    camera._state.look_at = np.zeros(3)
    camera._state.up_direction = np.array([0.0, 1.0, 0.0])
    camera._update_wxyz()
    client.camera = camera
    monkeypatch.setattr(server, "get_clients", lambda: {0: client})

    scene.update_from_mjdata(data)
    assert scene._camera_dropdown is not None
    scene._camera_dropdown.value = "rolled"

    np.testing.assert_allclose(camera.position, data.cam_xpos[0], atol=1e-7)
    # MuJoCo uses OpenGL camera axes (+X right, +Y up, -Z forward).
    # Viser reports OpenCV axes (+X right, -Y up, +Z forward).
    expected = data.cam_xmat[0].reshape(3, 3) @ np.diag([1, -1, -1])
    assert not np.shares_memory(camera.up_direction, data.cam_xmat)
    np.testing.assert_allclose(vtf.SO3(camera.wxyz).as_matrix(), expected, atol=1e-7)
  finally:
    server.stop()
