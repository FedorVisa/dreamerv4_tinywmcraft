"""Package the selected OriginalFT tokenizer and build its reusable latent caches.

No parameter updates and no world-model training. Standard downstream225/25 split;
its validation streams were already seen by the selected all250 tokenizer.
"""
from dreamerv4.sources import source_file
import argparse
import json
import shutil
from pathlib import Path

from dreamerv4.world_model import train
from dreamerv4.data.cache_latents import build_cache, load_cache
from dreamerv4.world_model.compare_saved_tokenizers import load_saved
from dreamerv4.world_model.original_ft_tokenizer import OriginalFTTokenizer, assemble, load_tokenizer, KIND, VALIDATION_SCOPE
from dreamerv4.world_model.tokenizer_experiments import file_hash, state_hash

jax,jnp,nnx,np=train.jax,train.jnp,train.nnx,train.np


@nnx.jit
def compare_reconstruction(source,hud,assembled,frames):
    raw=source.encode(frames)
    expected=jnp.concatenate((source.decode(raw)[...,:49,:,:],hud.decode(raw)[...,49:,:,:]),axis=-3)
    encoded=assembled.encode(frames)
    actual=assembled.decode(encoded)
    return raw,encoded,expected,actual


def reconstruction_audit(expected,actual,template):
    """Record BF16 pixel differences and check HUD readings; weights are checked separately."""
    from evaluation import eval as benchmark
    if expected.shape!=actual.shape or not np.isfinite(actual).all() or actual.min()<0 or actual.max()>1:
        raise ValueError('Invalid assembled RGB reconstruction.')
    reference=np.clip(np.rint(expected*255),0,255).astype(np.uint8)
    candidate=np.clip(np.rint(actual*255),0,255).astype(np.uint8)
    read_a,read_b=benchmark.read_hud(reference,template),benchmark.read_hud(candidate,template)
    differences=int((read_a!=read_b).sum())
    result=dict(max_absolute_pixel_difference=float(np.max(np.abs(expected-actual))),
        mean_absolute_pixel_difference=float(np.mean(np.abs(expected-actual))),
        hud_max_absolute_pixel_difference=float(np.max(np.abs(expected[:,49:]-actual[:,49:]))),
        hud_reading_differences=differences,sample_frames=len(actual),
        note='Different BF16 graph layouts may round differently; source parameter equality is checked separately.')
    if differences:
        raise ValueError(f'Assembled decoder changes sampled HUD readings: {result}')
    return result


def run(args):
    args.out.mkdir(parents=True,exist_ok=args.resume)
    protected=(args.encoder,args.decoder)
    hashes={str(p):file_hash(p) for p in protected}
    with np.load(args.data,allow_pickle=False) as archive:
        split,train_ids,val_ids=train.load_split(args.data,args.split,archive['actions'].shape[1])
    print('[selection] OriginalFT decoder9000, frozen joint encoder; downstream split225/25.',flush=True)
    print('[validation scope]',VALIDATION_SCOPE,flush=True)
    source=load_saved(dict(path=str(args.encoder),kind='tokenizer'))
    hud=load_saved(dict(path=str(args.decoder),kind='tokenizer'))
    source_hash,hud_hash=state_hash(source),state_hash(hud)
    tok=assemble(source,hud)
    assert state_hash(tok.enc)==state_hash(source.enc) and state_hash(tok.dec)==state_hash(source.dec)
    assert state_hash(tok.hud_dec)==state_hash(hud.dec)
    for left,right in ((tok.tile,source.tile),(tok.bias,source.bias),(tok.hud_tile,hud.tile),(tok.hud_bias,hud.bias)):
        np.testing.assert_array_equal(left[...],right[...])
    cfg=train.Config(**train.load_meta(args.encoder)['cfg'])
    meta=dict(format_version=1,stage='original_ft_tokenizer',tokenizer_kind=KIND,complete=True,
        architecture=train.TOKENIZER_ARCHITECTURE,cfg=train.asdict(cfg),split=split,
        latent_statistics='not_fitted',encoder_training_stream_ids=list(range(250)),
        decoder_training_stream_ids=list(range(250)),validation_scope=VALIDATION_SCOPE,
        encoder_pretraining_steps=9000,decoder_finetuning_steps=9000,
        source_checkpoints={str(args.encoder):hashes[str(args.encoder)],str(args.decoder):hashes[str(args.decoder)]},
        source_encoder_state_sha256=state_hash(source.enc),source_map_state_sha256=source_hash,
        source_hud_state_sha256=hud_hash,selection='original_ft before the additional clean/noisy3000-step test',
        composition='Source joint encoder and map; original_ft HUD rows49:63; common latent normalization')
    checkpoint=args.out/'tokenizer.npz'
    if checkpoint.exists():
        if not args.resume or train.load_meta(checkpoint)!=meta:
            raise ValueError('Existing raw bundle has different provenance; refusing overwrite.')
        assert state_hash(train.load_tokenizer(checkpoint,cfg,split))==state_hash(tok)
    else:
        train.save_model_checkpoint(tok,checkpoint,meta)
    loaded=train.load_tokenizer(checkpoint,cfg,split)
    assert state_hash(loaded)==state_hash(tok)
    with np.load('runs/tokenizers-common-eval-seed20261207/uniform-sample.npz',allow_pickle=False) as archive:
        frames=jax.device_put(archive['frames'][:16])
    with np.load('data/eval.npz',allow_pickle=False) as archive:
        template=archive['hud_tpl']
    raw,encoded,expected,actual=map(np.asarray,compare_reconstruction(source,hud,loaded,frames))
    np.testing.assert_array_equal(raw,encoded)
    raw_audit=reconstruction_audit(expected,actual,template)
    print('[raw reconstruction audit]',json.dumps(raw_audit),flush=True)
    snapshots=args.out/'source'
    snapshots.mkdir(exist_ok=args.resume)
    source_hashes={}
    for filename in ('prepare_original_ft.py','original_ft_tokenizer.py','cache_latents.py','train.py','kernels.py'):
        shutil.copyfile(source_file(filename),snapshots/filename)
        source_hashes[filename]=file_hash(source_file(filename))
    (snapshots/'sha256.json').write_text(json.dumps(source_hashes,indent=2)+'\n')
    (args.out/'status.json').write_text(json.dumps(dict(status='building_cache',tokenizer=str(checkpoint)))+'\n')
    if (args.out/'latent-cache').exists():
        if not args.resume:
            raise FileExistsError('Refusing to overwrite an existing cache.')
        report=json.loads((args.out/'latent-cache/memory-report.json').read_text())
    else:
        report=build_cache(args.data,checkpoint,args.out/'latent-cache',split_path=args.split,batch_size=args.batch)
    manifest,z,v,mean,std=load_cache(args.out/'latent-cache',checkpoint,split)
    assert tuple(z.shape)==(2001,len(train_ids),4,4,32) and tuple(v.shape)==(2001,len(val_ids),4,4,32)
    tok.mean[...],tok.std[...]=jnp.asarray(mean),jnp.asarray(std)
    normalized_meta=meta|dict(latent_statistics='fitted_train_only',
        statistics_sha256=file_hash(args.out/'latent-cache/statistics.npz'),raw_tokenizer_sha256=file_hash(checkpoint),
        normalization_count_per_channel=manifest['normalization']['count_per_channel'])
    normalized_checkpoint=args.out/'tokenizer-normalized.npz'
    train.save_model_checkpoint(tok,normalized_checkpoint,normalized_meta)
    normalized=load_tokenizer(normalized_checkpoint,require_raw=False)
    assert state_hash(normalized)==state_hash(tok)
    norm_raw,norm_encoded,norm_expected,norm_actual=map(np.asarray,compare_reconstruction(source,hud,normalized,frames))
    np.testing.assert_allclose(norm_encoded,(norm_raw-mean)/std,rtol=1e-6,atol=1e-6)
    normalized_audit=reconstruction_audit(norm_expected,norm_actual,template)
    assert state_hash(source)==source_hash and state_hash(hud)==hud_hash
    assert all(file_hash(p)==digest for p,digest in hashes.items())
    command=f'python -m dreamerv4.world_model.train_original_ft_full --source {args.out.as_posix()} --split {args.split.as_posix()} --data {args.data.as_posix()}'
    result=dict(status='ready_for_dynamics',optimizer_updates=0,dynamics_trained=False,
        selected_encoder=str(args.encoder),selected_hud_decoder=str(args.decoder),
        tokenizer_kind=KIND,raw_tokenizer=str(checkpoint),normalized_tokenizer=str(normalized_checkpoint),
        cache=str(args.out/'latent-cache'),train_shape=list(z.shape),validation_shape=list(v.shape),
        total_payload_bytes=report['payload_bytes'],statistics_fit_subset='train225_only',
        validation_scope=VALIDATION_SCOPE,source_checkpoints_unchanged=True,
        raw_bundle_roundtrip_exact=True,source_encoder_and_decoder_parameters_exact=True,
        raw_reconstruction_audit=raw_audit,normalized_reconstruction_audit=normalized_audit,
        normalized_encoder_verified=True,cache_gpu_probe=report['status'],
        raw_tokenizer_sha256=file_hash(checkpoint),normalized_tokenizer_sha256=file_hash(normalized_checkpoint),
        next_command=command)
    (args.out/'preparation-verification.json').write_text(json.dumps(result,indent=2)+'\n')
    (args.out/'status.json').write_text(json.dumps(dict(status='ready_for_dynamics',next_step='Train compatible dynamics, then BC'))+'\n')
    print('[ready]',json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoder',type=Path,default=Path('runs/tokenizer-hud-head-seed0/joint_aux/tokenizer.npz'))
    parser.add_argument('--decoder',type=Path,default=Path('runs/decoder-probe-joint-seed19/original_ft/decoder.npz'))
    parser.add_argument('--data',type=Path,default=Path('data/train.npz'))
    parser.add_argument('--split',type=Path,default=Path('splits/data-split-v1.json'))
    parser.add_argument('--out',type=Path,default=Path('runs/original-ft-seed0'))
    parser.add_argument('--batch',type=int,default=256)
    parser.add_argument('--resume',action='store_true',help='Reuse only an identical raw bundle and verified existing cache')
    run(parser.parse_args())
