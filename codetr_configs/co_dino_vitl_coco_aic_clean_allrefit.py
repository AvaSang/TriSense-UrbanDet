_base_ = ['./co_dino_vitl_coco_aic_grouped_balanced.py']

# Full 2,000-image refit using the teammate-cleaned labels.  The balanced
# manifest and 13-epoch exposure replay the proven epoch-16 grouped recipe.
clean_annotation_root = (
    'data/annotations'
)

data = dict(
    train=dict(ann_file=f'{clean_annotation_root}/all_balanced.json'))

# Four GPUs x one sample x four accumulated micro-batches preserves the
# original effective batch of 16.  Warmup iterations are divided by four so
# warmup sees the same number of global samples as the single-GPU recipe.
optimizer_config = dict(cumulative_iters=4)
lr_config = dict(warmup_iters=250, step=[10, 11])
runner = dict(max_epochs=13)
checkpoint_config = dict(interval=1, max_keep_ckpts=2)
evaluation = dict(interval=13)

seed = 20261641
auto_resume = True
work_dir = (
    'runs/'
    'co_dino_vitl_coco_aic_clean_all_balanced_e13_seed20261641'
)
