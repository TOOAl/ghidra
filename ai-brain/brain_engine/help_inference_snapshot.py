"""Strict local inference-only NPZ snapshots. No Adam state or training resume."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from .help_comparison_model import HelpComparisonModel
from .help_film_model import HelpFilmModel
from .help_meanq_film_model import HelpMeanQFilmModel
from .help_role_token_film_model import HelpRoleTokenFilmModel

ROOT=Path(__file__).resolve().parents[1]
SOURCES=('brain_engine/h1a_span.py','brain_engine/single_help_model.py',
         'brain_engine/help_comparison_model.py','brain_engine/help_film_model.py',
         'brain_engine/help_meanq_film_model.py','brain_engine/help_role_token_film_model.py',
         'brain_engine/help_inference_snapshot.py')


def _sources():return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES}


def save_snapshot(path,model,*,provenance):
    path=Path(path)
    if not isinstance(provenance,dict):raise ValueError('provenance object required')
    config=model.snapshot_config()
    if config.get('architecture')=='film':
        expected=HelpFilmModel(**{k:v for k,v in config.items() if k!='architecture'})
    elif config.get('architecture')=='role_token_meanq_film':
        expected=HelpRoleTokenFilmModel(**{k:v for k,v in config.items() if k!='architecture'})
    elif config.get('architecture')=='meanq_film':
        expected=HelpMeanQFilmModel(**{k:v for k,v in config.items() if k!='architecture'})
    else:
        expected=HelpComparisonModel(**config)
    if set(expected.params)!=set(model.params):raise ValueError('parameter inventory mismatch')
    for k,v in model.params.items():
        if v.shape!=expected.params[k].shape or v.dtype!=np.float64 or not np.isfinite(v).all():
            raise ValueError('invalid snapshot parameter: '+k)
    meta={'format':'help_inference_snapshot_v1','purpose':'inference_only_not_training_resume',
          'config':config,'numpy':np.__version__,'source_sha256':_sources(),'provenance':provenance}
    # Encode before touching disk; serialization errors cannot destroy a prior file.
    metadata=json.dumps(meta,ensure_ascii=False,sort_keys=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix='.help-snapshot-',suffix='.npz',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            np.savez(f,metadata=np.array(metadata),**model.params);f.flush();os.fsync(f.fileno())
        # Atomic exclusive publication: never overwrite an existing artifact.
        os.link(temp,path)
    finally:
        os.unlink(temp)


def load_snapshot(path):
    with np.load(path,allow_pickle=False) as archive:
        meta=json.loads(str(archive['metadata']))
        if set(meta)!={'format','purpose','config','numpy','source_sha256','provenance'}:raise ValueError('metadata fields mismatch')
        if meta['format']!='help_inference_snapshot_v1' or meta['purpose']!='inference_only_not_training_resume':raise ValueError('not an inference snapshot')
        if meta['numpy']!=np.__version__ or meta['source_sha256']!=_sources():raise ValueError('source or NumPy mismatch; no automatic migration')
        if meta['config'].get('architecture')=='film':
            model=HelpFilmModel(**{k:v for k,v in meta['config'].items() if k!='architecture'})
        elif meta['config'].get('architecture')=='role_token_meanq_film':
            model=HelpRoleTokenFilmModel(**{k:v for k,v in meta['config'].items() if k!='architecture'})
        elif meta['config'].get('architecture')=='meanq_film':
            model=HelpMeanQFilmModel(**{k:v for k,v in meta['config'].items() if k!='architecture'})
        else:
            model=HelpComparisonModel(**meta['config'])
        expected={'metadata',*model.params}
        if set(archive.files)!=expected or len(archive.files)!=len(expected):raise ValueError('archive inventory mismatch')
        for key,param in model.params.items():
            value=archive[key]
            if value.shape!=param.shape or value.dtype!=param.dtype or not np.isfinite(value).all():raise ValueError('invalid parameter: '+key)
            model.params[key]=value.copy()
    return model,meta
