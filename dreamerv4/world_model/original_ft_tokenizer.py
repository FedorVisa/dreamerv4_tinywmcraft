"""One joint encoder, frozen source-map decoder and selected original_ft HUD decoder.

Both RGB branches share the inherited latent mean/std, applied exactly once.
Checkpoints explicitly identify the composite architecture and source exposure.
"""
import json

from dreamerv4.world_model import train

jax,jnp,nnx,np=train.jax,train.jnp,train.nnx,train.np
KIND='original_ft_split_v1'
VALIDATION_SCOPE=('Dynamics/BC stream holdout only: tokenizer encoder and decoder were already trained on all250 source streams.')


class OriginalFTTokenizer(train.Tokenizer):
    checkpoint_kind=KIND
    validation_scope=VALIDATION_SCOPE

    def __init__(self,rngs):
        super().__init__(rngs)
        hud_template=train.Tokenizer(nnx.Rngs(17))
        self.hud_dec,self.hud_tile,self.hud_bias=hud_template.dec,hud_template.tile,hud_template.bias

    def decode(self,z):
        source=super().decode(z)
        raw=z*self.std[...]+self.mean[...]
        h=self.hud_dec(raw.reshape(-1,train.LAT,train.LAT,train.TOK))
        x=h@self.hud_tile[...].astype(h.dtype).transpose(2,0,1,3).reshape(train.CH,-1)+jnp.tile(self.hud_bias[...],train.TILE**2)
        x=jax.nn.sigmoid(x.astype(jnp.float32))
        hud=x.reshape(-1,train.GRID,train.GRID,train.TILE,train.TILE,3).swapaxes(2,3).reshape(z.shape[:-3]+(63,63,3))
        return jnp.concatenate((source[...,:49,:,:],hud[...,49:,:,:]),axis=-3)


def assemble(source,hud):
    """Keep exact source encoder/map, copy only selected HUD decoder parameters."""
    for tok in (source,hud):
        if not (np.all(np.asarray(tok.mean[...])==0) and np.all(np.asarray(tok.std[...])==1)):
            raise ValueError('Assembly requires raw source tokenizers with mean0/std1.')
    before=[np.asarray(v) for v in jax.tree.leaves(source.enc)]
    after=[np.asarray(v) for v in jax.tree.leaves(hud.enc)]
    if len(before)!=len(after) or any(not np.array_equal(a,b) for a,b in zip(before,after,strict=True)):
        raise ValueError('HUD checkpoint uses a different encoder.')
    tok=OriginalFTTokenizer(nnx.Rngs(0))
    tok.enc,tok.dec,tok.tile,tok.bias=source.enc,source.dec,source.tile,source.bias
    tok.hud_dec,tok.hud_tile,tok.hud_bias=hud.dec,hud.tile,hud.bias
    return tok


def restore_state(template,archive):
    leaves,structure=jax.tree.flatten(template)
    if set(archive.files)!={'meta',*(f'arr_{i}' for i in range(len(leaves)))}:
        raise ValueError('OriginalFT tokenizer checkpoint state schema mismatch.')
    values=[]
    for i,expected in enumerate(leaves):
        value=archive[f'arr_{i}']
        if value.shape!=expected.shape or value.dtype!=expected.dtype or not np.isfinite(value).all():
            raise ValueError(f'OriginalFT checkpoint array mismatch: arr_{i}.')
        values.append(jax.device_put(value))
    return jax.tree.unflatten(structure,values)


def load_tokenizer(path,cfg=None,split=None,require_raw=True):
    with np.load(path,allow_pickle=False) as archive:
        meta=json.loads(str(archive['meta']))
        if (meta.get('format_version'),meta.get('stage'),meta.get('tokenizer_kind'))!=(1,'original_ft_tokenizer',KIND):
            raise ValueError('Expected an explicitly identified OriginalFT tokenizer bundle.')
        if meta.get('architecture')!=train.TOKENIZER_ARCHITECTURE or not meta.get('complete'):
            raise ValueError('OriginalFT architecture or completion mismatch.')
        if split is not None and meta.get('split')!=split:
            raise ValueError('OriginalFT downstream split mismatch.')
        if cfg is not None:
            for name in ('seed','tok_steps','tok_batch','lr'):
                if meta['cfg'][name]!=getattr(cfg,name):
                    raise ValueError(f'OriginalFT tokenizer configuration mismatch: {name}.')
        if require_raw and meta.get('latent_statistics')!='not_fitted':
            raise ValueError('Dynamics/cache entry requires raw OriginalFT checkpoint, before normalization.')
        tok=restore_state(OriginalFTTokenizer(nnx.Rngs(0)),archive)
    if require_raw and not (np.all(np.asarray(tok.mean[...])==0) and np.all(np.asarray(tok.std[...])==1)):
        raise ValueError('Raw OriginalFT checkpoint already has fitted normalization.')
    if not np.all(np.asarray(tok.std[...])>0):
        raise ValueError('OriginalFT normalization std must be positive.')
    return tok
