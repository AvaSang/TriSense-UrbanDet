import runtime as _rt

_base_ = 'scheme_a.py'
model = dict(
    auxiliary_kind='gated_mobilenet_v3_small',
    auxiliary_cfg=dict(gate_channels=16, initial_gate=.1, finetune_from=9),
    ir_limit=.01, depth_limit=.005)
work_dir = str(_rt.RUNS / 'gated_legacy')
load_from = None
experiment = dict(mode='gated_legacy_trained_candidate',
                  auxiliary_encoder_frozen=False,
                  training_ir_limit=.01, training_depth_limit=.005,
                  inference_ir_limit=.01, inference_depth_limit=.005,
                  full_map_evaluation_performed=False)
