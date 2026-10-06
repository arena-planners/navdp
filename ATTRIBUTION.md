# Attribution

## Code

Model code from InternRobotics/NavDP, commit bff5eb8 (2026-09-07), https://github.com/InternRobotics/NavDP.
The repository carries no LICENSE file, its README states the code is CC BY-NC-SA 4.0. The X-NavDP baseline in the
same repository (`baselines/x-navdp/`) carries its own MIT LICENSE, and the Depth Anything V2 copy inside it is
Apache-2.0 (https://github.com/DepthAnything/Depth-Anything-V2, with Meta's DINOv2 layers).

`navdp_model/` holds these upstream files verbatim, except that absolute imports became relative:

- `baselines/navdp/policy_backbone.py` (`from depth_anything...` became `from .depth_anything...`), CC BY-NC-SA 4.0
- `baselines/navdp/policy_network.py` (`from policy_backbone import *` became relative), CC BY-NC-SA 4.0
- `baselines/x-navdp/eval/src/policy_network_embodiment.py`, MIT, with its try/except import of `policy_backbone`
  replaced by the relative import of the NavDP copy above (the X-NavDP copy is the same file reformatted, minus the
  image-goal and pixel-goal encoders)
- `baselines/navdp/depth_anything/depth_anything_v2/` (`dinov2.py`, `dpt.py`, `dinov2_layers/`, `util/`) and its
  `LICENSE`, Apache-2.0

`planner.py` ports `NavDP_Agent` of `baselines/navdp/policy_agent.py` and `baselines/x-navdp/eval/src/policy_agent.py`
plus the `/pointgoal_step` route of `navdp_server.py` and `eval/src/policy_server.py`:

- `process_image` and `process_depth`: the letterbox to 224x224, the 0 to 1 scaling and the depth clip to
  [0.1, 5] m. NaN depth is zeroed like inf, which upstream never receives because its depth travels as uint16.
- `process_pointgoal`: NavDP's box clip (x in [0, 10] m, y in [-10, 10] m) and X-NavDP's 25 m norm clip.
- the RGB memory: NavDP's 8-frame queue with zero frames in front, X-NavDP's 16-frame window sampled to 7 plus the
  current frame (`_update_and_sample_history` with the wheeled `history_window` of 16).
- NavDP's `step_pointgoal`: 16 candidates, the critic's best, and the turn in place (x zeroed, y set to the sign of
  the mean lateral offset) when every critic value is below `stop_threshold`.
- X-NavDP's `step_pointgoal_with_guidance`: `_update_stuck_state`, `_build_guidance_factor_batch`,
  `get_guidance_trajectory` (with `_make_ref_denser`), `_update_last_trajectory_state`,
  `_first_waypoint_direction_inconsistent_with_last`, the random candidate while stuck, and the 1.5 s pause before
  the next prediction after a direction flip. The pause re-emits the committed trajectory in the current robot
  frame instead of sleeping in the server.
- both agents construct their network with the device passed as the seventh positional argument, which is
  `channels`, which leaves the network on its default `cuda:0`. The port passes `device` by keyword.
- the visualization (`project_trajectory`, `project_trajectory_2d`, `_trajectory_debug_panel`) and the video writers
  are left out, as is the batched multi-environment handling.

Both agents load the checkpoint with `strict=False`. The port fails on missing tensors and only logs unused ones (the
checkpoints carry `image_aux_head`, `pixel_aux_head`, `log_alpha` and the goal encoders the networks do not define).

## Weights

Both checkpoints come from https://huggingface.co/InternRobotics/X-NavDP, revision 7cee38a, ungated:

- `navdp_pretrain.ckpt` (543 MB, sha256 3bb3ad4ab241e857bb57a4021cc6aab76d5263e81fbf80298d579053ef011947): the NavDP
  checkpoint X-NavDP post-trains from, with the original `NavDP_Policy` tensors (point, image and pixel goal
  encoders, critic head). It serves the `navdp` variant.
- `x-navdp_posttrain.ckpt` (873 MB, sha256 267089a81bbbe7a913debda6603f3f1b66a79520370ce953b2d888d793b89f24): the
  X-NavDP post-trained policy with the embodiment modulation, the fine-tuned decoder and the twin Q heads.

The model card names no license for the weights. Its License section states that the original X-NavDP code is MIT and
that vendored and external dependencies keep their upstream terms. The NavDP code terms (CC BY-NC-SA 4.0) are therefore
the closest statement for the pretrain checkpoint. The NavDP README offers its latest checkpoint through a Google form
(the "InternVLA-N1 System-1 Model"), which this planner does not use. https://huggingface.co/InternRobotics/
InternVLA-N1-w-NavDP is the 7B dual-system InternVLA-N1 model (`InternVLAN1ForCausalLM`, `system1: navdp_async`) whose
System 1 runs on latent goals from its Qwen2.5-VL System 2 and takes no point goal.

Cite:

```bibtex
@inproceedings{cai2026navdp,
  title={NavDP: Learning Sim-to-Real Navigation Diffusion Policy with Privileged Information Guidance},
  author={Cai, Wenzhe and Peng, Jiaqi and Yang, Yuqiang and Zhang, Yujian and Wei, Meng and Wang, Hanqing and Chen, Yilun and Wang, Tai and Pang, Jiangmiao},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2026}
}

@inproceedings{yang2026xnavdp,
  title={X-NavDP: Generalizing Navigation Diffusion Policy to Novel Behavior and Embodiments with Group Q-score Reweighted Matching},
  author={Yang, Tianyu and Zeng, Yiming and Cai, Wenzhe and Yang, Yuqiang and Peng, Jiaqi and Cheng, Hui and Pang, Jiangmiao and Wang, Tai},
  booktitle={Conference on Robot Learning (CoRL)},
  year={2026}
}
```

See LICENSE for the upstream terms.
