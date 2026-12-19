"""Single-GPU, resumable legacy-label training of independent gated auxiliaries."""
import argparse
import copy
import hashlib
import json
import os
import random
import shutil
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch

from runtime import (ROOT, DATA, DATASET, CONFIGS, WEIGHTS, WEIGHTS_SHA,
                     BASELINE_PROVENANCE, setup, sha256, write_json)
from train import require_reservation, apply_gpu_budget, enable_mmcv_amp_guards

LABELS = DATASET / 'labels_clean_new_20260831'
BRANCHES = ('ir', 'depth')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


def stage_for_epoch(epoch):
    if not 1 <= epoch <= 12:
        raise ValueError('epoch must be 1..12')
    return ('ir', epoch) if epoch <= 3 else ('depth', epoch-3) if epoch <= 6 else ('joint', epoch-6)


def configure_stage(model, epoch):
    stage, local_epoch = stage_for_epoch(epoch)
    model.set_stage(stage)
    # Depth is trained independently, without the already trained IR branch.
    model.enabled = (stage in ('ir','joint'), stage in ('depth','joint'))
    model.modality_dropout = .1 if stage == 'joint' else 0.
    for name in BRANCHES:
        getattr(model,name+'_branch').set_encoder_tuning(local_epoch > 1 or stage == 'joint')
    model.ir_limit, model.depth_limit = .01, .005
    model.train()
    return stage, local_epoch


def make_optimizer(model, joint=False):
    groups=[]
    for name in BRANCHES:
        branch=getattr(model,name+'_branch')
        groups.extend([
            dict(params=[p for n,p in branch.named_parameters() if not n.startswith('encoder.')],
                 lr=5e-5 if joint else 1e-4, group_name=name+'_adapters'),
            dict(params=list(branch.encoder[branch.finetune_from:].parameters()),
                 lr=5e-6 if joint else 1e-5, group_name=name+'_encoder')])
    return torch.optim.AdamW(groups,weight_decay=.01)


def auxiliary_state(model):
    return {n:v.detach().cpu().clone() for n,v in model.state_dict().items()
            if n.startswith(('ir_branch.','depth_branch.'))}


def load_auxiliary(model, state, names=BRANCHES):
    for name in names:
        prefix=name+'_branch.'
        getattr(model,name+'_branch').load_state_dict(
            {n[len(prefix):]:v for n,v in state.items() if n.startswith(prefix)},strict=True)


def atomic_save(payload,path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    torch.save(payload,temp)
    temp.replace(path)


def data_audit():
    from prepare_aic_coco import convert_manifest
    report=json.loads((DATA/'conversion_report.json').read_text())
    manifests={name:[Path(p) for p in (DATA/(name+'.txt')).read_text().splitlines() if p.strip()]
               for name in ('train','val','train_balanced')}
    train={p.stem for p in manifests['train']}
    val={p.stem for p in manifests['val']}
    if len(train)!=1600 or len(val)!=400 or train&val or len(manifests['train_balanced'])!=2623:
        raise RuntimeError('legacy split counts/membership changed')
    if {p.stem for p in manifests['train_balanced']}!=train:
        raise RuntimeError('balanced training membership changed')
    digest=hashlib.sha256()
    for stem in sorted(train|val):
        digest.update(stem.encode())
        digest.update((LABELS/(stem+'.txt')).read_bytes())
    expected=json.loads((DATA/'statistics.json').read_text())['labels_sha256']
    if digest.hexdigest()!=expected:
        raise RuntimeError('legacy label hash mismatch')
    hashes={}
    for name,paths in manifests.items():
        if any(not p.is_file() or p.resolve().parent!=DATASET/'visible' for p in paths):
            raise RuntimeError('legacy RGB paths do not resolve to train_2000/visible')
        # Historical byte hashes predate the recorded physical relocation.
        # Verify labels/geometry/order directly without rewriting those records.
        converted,_=convert_manifest(DATA/(name+'.txt'),LABELS)
        if converted!=json.loads((DATA/(name+'.json')).read_text()):
            raise RuntimeError('legacy COCO content differs from old labels: '+name)
        original_name='train_balanced_t300_r8.txt' if name=='train_balanced' else name+'.txt'
        original_stems=[Path(p).stem for p in (ROOT/'datasets/splits/codino'/original_name).read_text().splitlines() if p.strip()]
        if original_stems!=[p.stem for p in paths]:
            raise RuntimeError('legacy sampling order/membership changed: '+name)
        for suffix in ('.json','.txt'):
            value=sha256(DATA/(name+suffix))
            hashes[name+suffix]=value
    if sha256(WEIGHTS)!=WEIGHTS_SHA:
        raise RuntimeError('RGB checkpoint hash mismatch')
    return dict(label_version=LABELS.name,labels_sha256=expected,derived_hashes=hashes,
                annotation_semantics_verified=True,historical_conversion_report_sha256=sha256(DATA/'conversion_report.json'),
                rgb_checkpoint=str(WEIGHTS),rgb_sha256=WEIGHTS_SHA,
                **BASELINE_PROVENANCE)


def training_config():
    from mmcv import Config
    cfg=Config.fromfile(str(CONFIGS/'gated_train.py'))
    # Restore the full legacy training scale range; Scheme A used only 480/512.
    def expand(value):
        if isinstance(value,dict):
            if value.get('type')=='SharedResize' and value.get('img_scale')==[(480,2400),(512,2400)]:
                value['img_scale']=[(s,2400) for s in range(480,1025,32)]
            for child in value.values():
                expand(child)
        elif isinstance(value,(list,tuple)):
            for child in value:
                expand(child)
    expand(cfg.data.train)
    return cfg


def set_fp32_eval(model):
    flags=[(m,m.fp16_enabled) for m in model.modules() if hasattr(m,'fp16_enabled')]
    for module,_ in flags:
        module.fp16_enabled=False
    model.eval()
    return flags


def diagnose(model,cfg,output,mode='full'):
    """Fixed single-scale diagnostics for selection, not independent validation."""
    from mmdet.apis import inference_detector
    from infer_codetr_submit import result_rows
    from evaluate_official import evaluate
    output=Path(output)
    if (output/'score.json').exists():
        return json.loads((output/'score.json').read_text())
    output.mkdir(parents=True,exist_ok=True)
    saved_rng=rng_state()
    enabled=model.enabled
    old_cfg=model.cfg
    flags=set_fp32_eval(model)
    model.enabled=(False,False) if mode=='rgb' else enabled
    model.cfg=copy.deepcopy(cfg)
    model.cfg.data.test.pipeline[1].img_scale=(1536,960)
    paths=[Path(p) for p in (DATA/'val.txt').read_text().splitlines() if p.strip()]
    gates={name:[] for name in BRANCHES}
    ratios={name:[] for name in BRANCHES}
    try:
        for index,path in enumerate(paths):
            with torch.no_grad():
                result=inference_detector(model,str(path))
            image=cv2.imread(str(path))
            rows=result_rows(result,image.shape[1],image.shape[0],.001,100)
            (output/(path.stem+'.txt')).write_text('\n'.join(rows)+('\n' if rows else ''))
            for name,on in zip(BRANCHES,model.enabled):
                if on:
                    gates[name].append(getattr(model,name+'_branch').last_gates.cpu().numpy())
                    ratios[name].append(model.last_ratios[name].cpu().numpy())
            if (index+1)%25==0:
                print(f'diagnostic {output.name}: {index+1}/{len(paths)}',flush=True)
        score=evaluate(output,LABELS,[p.stem for p in paths],12,True,0.)
        score.update(mode=mode,scale=[1536,960],precision='FP32',
                     evaluation_role=BASELINE_PROVENANCE['evaluation_role'],
                     independent_heldout_validation=False,
                     gates={n:np.concatenate(v).mean(0).tolist() for n,v in gates.items() if v},
                     residual_ratios={n:np.concatenate(v).mean(0).tolist() for n,v in ratios.items() if v})
        write_json(output/'score.json',score)
        return score
    finally:
        model.enabled=enabled
        model.cfg=old_cfg
        for module,value in flags:
            module.fp16_enabled=value
        restore_rng(saved_rng)


def preflight(model,cfg,output):
    """Restored optimizer probes on both depth encodings and a dense large image."""
    from mmcv.parallel import collate,scatter
    from mmdet.datasets import build_dataset
    from mmdet.apis import inference_detector
    from multimodal import original_digest,modality_path
    original=original_digest(model)
    initial=auxiliary_state(model)
    saved_rng=rng_state()
    report=dict(status='running',checks=[],probe_updates=0)
    write_json(output/'preflight.json',report)
    data_cfg=copy.deepcopy(cfg.data.train)
    pipeline=[]
    for op in data_cfg.pipeline:
        if op.type=='AutoAugment':
            pipeline.append(dict(type='SharedResize',mask_aware_depth=True,
                                 img_scale=(2400,1024),keep_ratio=True))
        elif op.type=='RandomFlip':
            pipeline.append(dict(type='RandomFlip',flip_ratio=0.))
        else:
            pipeline.append(op)
    data_cfg.pipeline=pipeline
    dataset=build_dataset(data_cfg)
    chosen={}
    for index,info in enumerate(dataset.data_infos):
        encoding=modality_path(info['filename'],'depth').suffix.lower()
        chosen.setdefault(encoding,index)
    if len(chosen)!=2:
        raise RuntimeError('preflight requires both depth encodings')
    dense=max(range(len(dataset)),key=lambda i:len(dataset.get_ann_info(i)['bboxes']))
    selected=list(chosen.values())+[dense]
    model.cfg=copy.deepcopy(cfg)
    flags=set_fp32_eval(model)
    try:
        for index in list(chosen.values()):
            path=dataset.data_infos[index]['filename']
            for scale in ((1536,960),(2048,1280)):
                model.cfg.data.test.pipeline[1].img_scale=scale
                with torch.no_grad():
                    model.enabled=(False,False)
                    baseline=inference_detector(model,path)
                    model.enabled=(True,True)
                    initial_result=inference_detector(model,path)
                if not all(np.array_equal(a,b) for a,b in zip(baseline,initial_result)):
                    raise RuntimeError('zero-initialized gated model differs from RGB')
                report['checks'].append(dict(test='zero_identity',path=path,scale=scale,passed=True))
        for module,value in flags:
            module.fp16_enabled=value
        enable_mmcv_amp_guards(model)
        configure_stage(model,7)
        model.modality_dropout=0.
        optimizer=make_optimizer(model)
        scaler=torch.cuda.amp.GradScaler(init_scale=16.)
        for index in selected:
            for repeat in range(2):
                batch=scatter(collate([dataset[index]],samples_per_gpu=1),[0])[0]
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast():
                    losses=model(return_loss=True,**batch)
                    loss,_=model._parse_losses(losses)
                if not torch.isfinite(loss):
                    raise RuntimeError('nonfinite preflight loss')
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                for name in BRANCHES:
                    branch=getattr(model,name+'_branch')
                    groups=[branch.projections] if report['probe_updates']==0 else [branch.projections,branch.gates,branch.encoder[9:]]
                    for group in groups:
                        grads=[p.grad for p in group.parameters() if p.grad is not None]
                        if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(g.abs().max()>0 for g in grads):
                            raise RuntimeError('missing/invalid preflight gradient: '+name)
                    if model.last_ratios[name].max()>getattr(model,name+'_limit')+1e-7:
                        raise RuntimeError('preflight residual limit exceeded')
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],.1,error_if_nonfinite=True)
                scale=scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale()<scale:
                    raise RuntimeError('AMP skipped a preflight update')
                report['probe_updates']+=1
                print(f'preflight update={report["probe_updates"]} loss={float(loss):.5f}',flush=True)
                del batch,losses,loss
        if original_digest(model)!=original:
            raise RuntimeError('RGB changed during preflight')
        report.update(status='passed',rgb_unchanged=True,
                      max_training_short_side=1024,dense_boxes=len(dataset.get_ann_info(dense)['bboxes']),
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    finally:
        model.zero_grad(set_to_none=True)
        load_auxiliary(model,initial)
        model.cfg=cfg
        restore_rng(saved_rng)
        torch.cuda.empty_cache()
    report['probe_weights_discarded']=True
    write_json(output/'preflight.json',report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    if (output/'plan.json').exists() and not args.resume:
        raise FileExistsError('existing plan requires --resume')
    setup()
    from mmcv import Config
    from mmcv.parallel import scatter
    from mmcv.utils import get_logger
    from mmdet.models import build_detector
    from mmdet.datasets import build_dataset,build_dataloader
    from multimodal import strict_load,original_digest,module_digest
    from eval_attention import enable_chunked_rgb_attention
    get_logger('mmcv').setLevel('WARNING')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    audit=data_audit()
    cfg=training_config()
    sources=['src/codino/'+name for name in ('gated_auxiliary.py','train_gated.py','multimodal.py','mobilenet_auxiliary.py','eval_attention.py')]
    identity=dict(data=audit,config_sha256=hashlib.sha256(cfg.pretty_text.encode()).hexdigest(),
                  source_hashes={p:sha256(ROOT/p) for p in sources})
    plan=dict(identity=identity,stages=[dict(stage=s,epochs=e) for s,e in [('ir',3),('depth',3),('joint',6)]],
              independent_depth=True,gpu_count=1,accumulation=16,seed=20261027,
              references=[dict(paper='https://arxiv.org/abs/2007.09183',
                  code='https://github.com/charlesCXK/RGBD_Semantic_Segmentation_PyTorch/blob/master/model/SA-Gate.nyu/net_util.py',
                  use='design reference; independent implementation with sigmoid residual gates')])
    if (output/'plan.json').exists():
        if json.loads((output/'plan.json').read_text())!=plan:
            raise RuntimeError('resume data/config/source identity mismatch')
    else:
        write_json(output/'plan.json',plan)
        cfg.dump(str(output/'training_config.py'))
        for source in sources:
            target=output/'source'/source
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/source,target)
    if args.prepare_only:
        print(json.dumps(plan,indent=2),flush=True)
        return
    require_reservation()
    apply_gpu_budget()
    seed_all(20261027)
    model=build_detector(copy.deepcopy(cfg.model))
    model.init_weights()
    strict_load(model,WEIGHTS,allow_aux_missing=True)
    model.cuda()
    model.cfg=cfg
    model.CLASSES=cfg.classes
    enable_mmcv_amp_guards(model)
    enable_chunked_rgb_attention(model)
    frozen=original_digest(model)
    checkpoint_path=output/'latest.pth'
    start=1
    best={}
    updates=0
    resume_payload=None
    if args.resume and checkpoint_path.exists():
        resume_payload=torch.load(checkpoint_path,map_location='cpu')
        if resume_payload['identity']!=identity or resume_payload['frozen_digest']!=frozen:
            raise RuntimeError('resume checkpoint identity mismatch')
        load_auxiliary(model,resume_payload['auxiliary_state'])
        start=resume_payload['epoch']+1
        best=resume_payload['best']
        updates=resume_payload['updates']
    elif not (output/'preflight.json').exists() or json.loads((output/'preflight.json').read_text()).get('status')!='passed':
        write_json(output/'status.json',dict(status='preflight',gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))
        preflight(model,cfg,output)
    if args.preflight_only:
        return
    seed_all(20261027)
    dataset=build_dataset(copy.deepcopy(cfg.data.train))
    previous_stage=None
    optimizer=None
    scaler=torch.cuda.amp.GradScaler(init_scale=16.)
    for epoch in range(start,13):
        stage,local_epoch=configure_stage(model,epoch)
        if epoch==7:
            for name in BRANCHES:
                chosen=torch.load(best[name]['checkpoint'],map_location='cpu')
                load_auxiliary(model,chosen['auxiliary_state'],names=(name,))
        if stage!=previous_stage:
            optimizer=make_optimizer(model,joint=stage=='joint')
            scaler=torch.cuda.amp.GradScaler(init_scale=16.)
        if resume_payload is not None:
            if resume_payload['stage']==stage:
                optimizer.load_state_dict(resume_payload['optimizer'])
                scaler.load_state_dict(resume_payload['scaler'])
            restore_rng(resume_payload['rng'])
            resume_payload=None
        previous_stage=stage
        inactive=next((getattr(model,n+'_branch') for n,on in zip(BRANCHES,model.enabled) if not on),None)
        inactive_hash=module_digest(inactive) if inactive is not None else None
        # Epoch-derived worker seeds make resumed epoch boundaries reproducible.
        loader=build_dataloader(dataset,samples_per_gpu=1,workers_per_gpu=4,num_gpus=1,
                               dist=False,shuffle=True,seed=20261027+epoch,persistent_workers=False)
        configure_stage(model,epoch)
        optimizer.zero_grad(set_to_none=True)
        tick=time.monotonic()
        losses=[]
        skipped=0
        epoch_updates=0
        for iteration,raw in enumerate(loader):
            batch=scatter(raw,[0])[0]
            # Gradually allow the full cap during each branch's first epoch.
            warmup=.1+.9*min(1.,(iteration+1)/len(loader)) if local_epoch==1 and stage!='joint' else 1.
            model.ir_limit=.01*warmup
            model.depth_limit=.005*warmup
            divisor=min(16,len(loader)-(iteration//16)*16)
            with torch.cuda.amp.autocast():
                result=model(return_loss=True,**batch)
                loss,_=model._parse_losses(result)
            if not torch.isfinite(loss):
                raise RuntimeError(f'nonfinite loss at epoch {epoch}, iter {iteration}')
            scaler.scale(loss/divisor).backward()
            losses.append(float(loss.detach()))
            if (iteration+1)%16==0 or iteration+1==len(loader):
                scaler.unscale_(optimizer)
                parameters=[p for p in model.parameters() if p.requires_grad]
                grads=[p.grad for p in parameters if p.grad is not None]
                finite=bool(grads) and all(torch.isfinite(g).all() for g in grads)
                if finite:
                    if not any(g.abs().max()>0 for g in grads):
                        raise RuntimeError('zero auxiliary gradients')
                    torch.nn.utils.clip_grad_norm_(parameters,.1,error_if_nonfinite=True)
                scale=scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale()<scale:
                    skipped+=1
                else:
                    epoch_updates+=1
                    updates+=1
                optimizer.zero_grad(set_to_none=True)
                if skipped>=10:
                    raise RuntimeError('too many AMP skips in an epoch')
            if (iteration+1)%20==0 or iteration==0:
                health=dict(status='training',epoch=epoch,stage=stage,local_epoch=local_epoch,
                            iteration=iteration+1,total_iterations=len(loader),updates=updates,
                            epoch_updates=epoch_updates,amp_skips=skipped,loss=losses[-1],
                            elapsed_seconds=time.monotonic()-tick,
                            gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
                            allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                            gates={n:getattr(model,n+'_branch').last_gates.detach().cpu().tolist()
                                   for n,on in zip(BRANCHES,model.enabled) if on},
                            residual_ratios={n:r.cpu().tolist() for n,r in model.last_ratios.items()})
                write_json(output/'status.json',health)
                print(f'epoch={epoch} stage={stage} iter={iteration+1}/{len(loader)} updates={updates} loss={losses[-1]:.5f}',flush=True)
            del batch,result,loss
        if original_digest(model)!=frozen:
            raise RuntimeError('frozen RGB parameters or buffers changed')
        if inactive is not None and module_digest(inactive)!=inactive_hash:
            raise RuntimeError('inactive branch changed')
        model.ir_limit,model.depth_limit=.01,.005
        write_json(output/'status.json',dict(status='diagnostic',epoch=epoch,stage=stage,updates=updates))
        if not (output/'diagnostics/rgb/score.json').exists():
            diagnose(model,cfg,output/'diagnostics/rgb',mode='rgb')
        score=diagnose(model,cfg,output/'diagnostics'/f'epoch_{epoch:02d}')
        metric=float(score['map50_95'])
        path=output/'checkpoints'/f'epoch_{epoch:02d}.pth'
        if stage not in best or metric>best[stage]['score']:
            best[stage]=dict(epoch=epoch,score=metric,checkpoint=str(path))
        payload=dict(auxiliary_state=auxiliary_state(model),epoch=epoch,stage=stage,best=copy.deepcopy(best),
                     optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),rng=rng_state(),
                     identity=identity,frozen_digest=frozen,updates=updates)
        atomic_save(payload,path)
        temporary=output/'latest.tmp'
        if temporary.exists():
            temporary.unlink()
        os.link(path,temporary)
        temporary.replace(checkpoint_path)
        write_json(output/'checkpoints'/f'epoch_{epoch:02d}.json',dict(
            epoch=epoch,stage=stage,mean_loss=float(np.mean(losses)),updates=epoch_updates,
            amp_skips=skipped,seconds=time.monotonic()-tick,diagnostic=score,best=best,
            checkpoint_sha256=sha256(path)))
        print(f'saved epoch={epoch} diagnostic_mAP={metric:.6f}',flush=True)
        del payload,loader
    selected=torch.load(best['joint']['checkpoint'],map_location='cpu')
    load_auxiliary(model,selected['auxiliary_state'])
    if original_digest(model)!=frozen:
        raise RuntimeError('RGB changed before delivery')
    delivery=ROOT/'weights'/output.name
    delivery.mkdir(parents=True,exist_ok=True)
    final=delivery/'model.pth'
    if not final.exists():
        atomic_save(dict(state_dict={n:v.detach().cpu() for n,v in model.state_dict().items()},
                         meta=dict(CLASSES=cfg.classes,source_sha256=WEIGHTS_SHA,
                                   selected=best['joint'],provenance=audit)),final)
    inference_cfg=Config.fromfile(str(CONFIGS/'gated.py'))
    inference_cfg.load_from=str(final)
    inference_cfg.dump(str(delivery/'inference_config.py'))
    write_json(output/'selection.json',dict(best=best,checkpoint=str(final),sha256=sha256(final),
                                           status='trained_candidate',validation_provenance=audit))
    write_json(output/'status.json',dict(status='final_two_scale_diagnostics',updates=updates,selected=best['joint']))
    del model,optimizer,scaler,dataset
    torch.cuda.empty_cache()
    from evaluate import validate
    final_output=output/'final_diagnostics'
    if not (final_output/'report.json').exists():
        validate(final,final_output,final=True,config_path=delivery/'inference_config.py')
    write_json(output/'status.json',dict(status='complete',updates=updates,selected=best['joint'],
                                        checkpoint=str(final),validation_provenance=audit))


if __name__=='__main__':
    try:
        main()
    except Exception:
        # The last status remains available; append the complete error separately.
        import sys
        if '--output' in sys.argv:
            target=Path(sys.argv[sys.argv.index('--output')+1])
            target.mkdir(parents=True,exist_ok=True)
            write_json(target/'failure.json',dict(time=time.time(),traceback=traceback.format_exc()))
        raise
