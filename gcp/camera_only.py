"""Camera-only SmolVLA: replace observation.state (measured speed) with zeros.

SmolVLA always expects a state input, so instead of dropping it we feed a constant zero vector.
The model then gets no speed information and has to steer from the camera image alone.
Import this module before training or running a camera-only checkpoint (train_camera_only.py and
eval_test.py with CAMERA_ONLY=1 do this). The dataset is unchanged.
"""
import torch

from lerobot.policies.smolvla import modeling_smolvla


def _zero_state(self, batch):
	state = batch["observation.state"]
	return torch.zeros(state.shape[0], self.config.max_state_dim, device=state.device, dtype=state.dtype)


modeling_smolvla.SmolVLAPolicy.prepare_state = _zero_state
print("camera_only: observation.state is replaced with zeros", flush=True)
