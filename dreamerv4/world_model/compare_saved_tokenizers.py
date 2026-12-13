"""Restore the two tokenizer components used by OriginalFT."""
from dreamerv4.world_model import train

np, jax, nnx = train.np, train.jax, train.nnx


def load_saved(row):
    """Restore every tokenizer array; ignore experimental optimizer arrays explicitly."""
    if row['kind'] == 'world_model':
        return train.load_model(row['path']).tok
    tok = train.Tokenizer(nnx.Rngs(0))
    template, structure = jax.tree.flatten(tok)
    with np.load(row['path'], allow_pickle=False) as archive:
        assert {k for k in archive.files if k.startswith('arr_')} == {f'arr_{i}' for i in range(len(template))}
        values = []
        for i, expected in enumerate(template):
            value = archive[f'arr_{i}']
            assert value.shape == expected.shape and value.dtype == expected.dtype
            assert np.isfinite(value).all()
            values.append(jax.device_put(value))
    return jax.tree.unflatten(structure, values)
