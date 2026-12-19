_base_ = ['./co_dino_vitl_coco_aic_clean_allrefit.py']

# Controlled continuation used only to test the user's concern that two more
# epochs may outperform the exposure-matched epoch-13 endpoint.  Auto-resume
# restores the epoch-13 optimizer and scheduler state, so epochs 14-15 stay at
# already-decayed learning rates instead of restarting the schedule.
# 1.889e-9 in historical logs is one layer-decayed group, not every group.
runner = dict(max_epochs=15)
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
evaluation = dict(interval=15)
