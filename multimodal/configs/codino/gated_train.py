import runtime as _rt

_base_ = 'scheme_a_train.py'
model = dict(
    auxiliary_kind='gated_mobilenet_v3_small',
    auxiliary_cfg=dict(gate_channels=16, initial_gate=.1, finetune_from=9),
    ir_limit=.01, depth_limit=.005)
experiment = dict(
    mode='gated_legacy_staged', seed=20261027, accumulation=16,
    auxiliary_encoder_frozen=False, encoder_lr=1e-5, adapter_lr=1e-4,
    independent_epochs=3, joint_epochs=6, encoder_warmup_epochs=1,
    dropout=.1, label_version='labels_clean_new_20260831',
    training_ir_limit=.01, training_depth_limit=.005,
    inference_ir_limit=.01, inference_depth_limit=.005)
work_dir = str(_rt.RUNS / 'gated_legacy')
