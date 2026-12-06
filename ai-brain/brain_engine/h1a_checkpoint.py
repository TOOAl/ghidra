"""Single-file H1a+Adam checkpoints for deterministic research continuation.

Strict same-source/same-NumPy loading, no pickle, no semantic-learning claims.
The caller owns the ordered stream fingerprint and the next-example cursor.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from brain_engine.h1a_span import H1aSpan
from brain_engine.gradient_updates import AdamUpdates

VERSION = 1
MAX_PARAMETERS = 5_000_000


def source_hashes():
    folder = Path(__file__).resolve().parent
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
            for name in ('h1a_span.py', 'gradient_updates.py', 'h1a_checkpoint.py')}


def progress_valid(progress):
    if not isinstance(progress, dict) or set(progress) != {'stream_sha256', 'next_example_index'}:
        raise ValueError('progress requires stream_sha256 and next_example_index')
    digest, index = progress['stream_sha256'], progress['next_example_index']
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('invalid stream fingerprint')
    if type(index) is not int or index < 0:
        raise ValueError('invalid next-example cursor')


def config_shapes(config):
    keys = {'embedding', 'hidden', 'head', 'max_text_bytes', 'max_question_bytes'}
    if not isinstance(config, dict) or set(config) != keys or any(type(v) is not int or v <= 0 for v in config.values()):
        raise ValueError('invalid model configuration')
    d, h, m = config['embedding'], config['hidden'], config['head']
    shapes = {'embedding': (256, d), 'head_w': (4*h, m), 'head_bias': (m,),
              'head_out': (m, 2), 'head_out_bias': (2,), 'null_w': (2*h,), 'null_bias': (1,)}
    for prefix in ('f', 'b'):
        shapes.update({prefix+'_w': (d, 3*h), prefix+'_u': (h, 3*h), prefix+'_bias': (3*h,)})
    if sum(__import__('math').prod(s) for s in shapes.values()) > MAX_PARAMETERS:
        raise ValueError('checkpoint exceeds research parameter limit')
    return shapes


def optimizer_valid(meta):
    keys = {'rate', 'beta1', 'beta2', 'epsilon', 'step'}
    if not isinstance(meta, dict) or set(meta) != keys or type(meta['step']) is not int or meta['step'] < 0:
        raise ValueError('invalid optimizer metadata')
    for key in keys - {'step'}:
        if type(meta[key]) not in (int, float) or not np.isfinite(meta[key]):
            raise ValueError('nonfinite optimizer setting')
    if not (meta['rate'] > 0 and meta['epsilon'] > 0 and 0 <= meta['beta1'] < 1 and 0 <= meta['beta2'] < 1):
        raise ValueError('invalid Adam hyperparameters')


def validate_arrays(arrays, shapes):
    expected = {prefix + key for prefix in ('param__', 'adam_m__', 'adam_v__') for key in shapes}
    if set(arrays) != expected:
        raise ValueError('checkpoint array key mismatch')
    for prefix in ('param__', 'adam_m__', 'adam_v__'):
        for key, shape in shapes.items():
            array = arrays[prefix + key]
            if array.shape != shape or array.dtype != np.float64 or not np.isfinite(array).all():
                raise ValueError('invalid array shape/dtype/value:' + prefix + key)
            if prefix == 'adam_v__' and np.any(array < 0):
                raise ValueError('negative Adam second moment')


def save_checkpoint(path, model, optimizer, progress):
    progress_valid(progress)
    config = {k: getattr(model, k) for k in ('embedding', 'hidden', 'head', 'max_text_bytes', 'max_question_bytes')}
    shapes = config_shapes(config)
    if set(model.params) != set(shapes) or set(optimizer.m) != set(shapes) or set(optimizer.v) != set(shapes):
        raise ValueError('model/optimizer parameter key mismatch')
    opt = {k: getattr(optimizer, k) for k in ('rate', 'beta1', 'beta2', 'epsilon', 'step')}
    optimizer_valid(opt)
    arrays = {prefix + k: v.copy() for prefix, values in
              (('param__', model.params), ('adam_m__', optimizer.m), ('adam_v__', optimizer.v))
              for k, v in values.items()}
    validate_arrays(arrays, shapes)
    meta = dict(version=VERSION, config=config, optimizer=opt, progress=dict(progress),
                source_sha256=source_hashes(), numpy_version=np.__version__,
                stochastic_state='none_in_current_forward_or_optimizer')
    path = Path(path)
    # One snapshot and one rename avoid mixed model/optimizer files. Single writer only.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name + '.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            np.savez(stream, metadata=json.dumps(meta, sort_keys=True), **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path, expected_stream_sha256):
    with np.load(path, allow_pickle=False) as archive:
        if 'metadata' not in archive.files or len(archive.files) != len(set(archive.files)):
            raise ValueError('missing metadata or duplicate archive keys')
        metadata = archive['metadata']
        if metadata.shape != () or metadata.dtype.kind not in ('U', 'S'):
            raise ValueError('invalid metadata encoding')
        meta = json.loads(str(metadata))
        expected_meta = {'version', 'config', 'optimizer', 'progress', 'source_sha256', 'numpy_version', 'stochastic_state'}
        if not isinstance(meta, dict) or set(meta) != expected_meta or type(meta['version']) is not int or meta['version'] != VERSION:
            raise ValueError('unsupported checkpoint metadata')
        if meta['source_sha256'] != source_hashes() or meta['numpy_version'] != np.__version__:
            raise ValueError('checkpoint source/environment mismatch; migration not implemented')
        if meta['stochastic_state'] != 'none_in_current_forward_or_optimizer':
            raise ValueError('unsupported stochastic state')
        progress_valid(meta['progress'])
        if meta['progress']['stream_sha256'] != expected_stream_sha256:
            raise ValueError('ordered stream fingerprint mismatch')
        optimizer_valid(meta['optimizer'])
        shapes = config_shapes(meta['config'])
        arrays = {key: archive[key].copy() for key in archive.files if key != 'metadata'}
        validate_arrays(arrays, shapes)
    model = H1aSpan(seed=0, **meta['config'])
    model.params = {key: arrays['param__' + key] for key in shapes}
    opt_meta = dict(meta['optimizer'])
    step = opt_meta.pop('step')
    optimizer = AdamUpdates(model.params, **opt_meta)
    optimizer.step = step
    optimizer.m = {key: arrays['adam_m__' + key] for key in shapes}
    optimizer.v = {key: arrays['adam_v__' + key] for key in shapes}
    return model, optimizer, dict(meta['progress'])
