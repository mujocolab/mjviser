import mujoco
import numpy as np
import pytest
import viser

from mjviser import Viewer

_SLIDER_XML = """
<mujoco>
  <worldbody>
    <body>
      <joint name="slide" type="slide" limited="true" range="-1 1"/>
      <geom type="sphere" size=".1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="motor" joint="slide" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
  <keyframe>
    <key name="precise" qpos="0.123456" ctrl="-0.654321"/>
    <key name="outside_slider" qpos="1.2" ctrl="-1.3"/>
  </keyframe>
</mujoco>
"""


@pytest.fixture
def viewer():
  model = mujoco.MjModel.from_xml_string(_SLIDER_XML)
  data = mujoco.MjData(model)
  server = viser.ViserServer(port=0)
  try:
    v = Viewer(model, data, server=server)
    v._setup_joint_sliders()
    v._setup_actuator_sliders()
    yield v
  finally:
    server.stop()


@pytest.mark.parametrize("key", [0, 1])
@pytest.mark.parametrize("field", ["qpos", "ctrl"])
def test_sync_sliders_preserves_keyframe_state(viewer, key, field):
  # The reset/keyframe path copies the simulator's current values into GUI
  # sliders, which have limited precision and a finite display range.
  mujoco.mj_resetDataKeyframe(viewer.model, viewer.data, key)
  mujoco.mj_forward(viewer.model, viewer.data)
  qpos = viewer.data.qpos.copy()
  ctrl = viewer.data.ctrl.copy()
  viewer._sync_sliders()

  joint_slider, _ = viewer._joint_sliders[0]
  actuator_slider, _ = viewer._actuator_sliders[0]
  assert joint_slider.value == round(float(np.clip(qpos[0], -1, 1)), 3)
  assert actuator_slider.value == round(float(np.clip(ctrl[0], -1, 1)), 3)
  np.testing.assert_array_equal(
    getattr(viewer.data, field), {"qpos": qpos, "ctrl": ctrl}[field]
  )


def test_client_slider_updates_still_edit_state(viewer):
  joint_slider, _ = viewer._joint_sliders[0]
  actuator_slider, _ = viewer._actuator_sliders[0]
  joint_slider.value = 0.25
  actuator_slider.value = -0.5
  viewer.data.qpos[0] = 0.0
  viewer.data.ctrl[0] = 0.0

  # Simulate the callback event Viser delivers for client-originated changes.
  for slider in (joint_slider, actuator_slider):
    for callback in slider._impl.update_cb:
      callback(viser.GuiEvent(client=None, client_id=1, target=slider))

  assert viewer.data.qpos[0] == 0.25
  assert viewer.data.ctrl[0] == -0.5
