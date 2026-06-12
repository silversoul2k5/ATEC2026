Checkpoint files go here.

task_e_dp.ckpt        — produced by: python training/task_e/train_diffusion.py
task_a_loco.ckpt      — produced by: python training/task_a/train_locomotion.py
task_b_loco.ckpt      — produced by: python training/task_b/train_locomotion.py
task_b_grasp.ckpt     — produced by: python training/task_b/train_grasp.py
task_d_loco.ckpt      — produced by: python training/task_d/train_locomotion.py

None of these exist until you run training. The directory must exist
(so the trainer can write to it) — that is the only reason this folder
is in the repo before training runs.
