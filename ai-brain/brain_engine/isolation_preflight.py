"""Offline file-integrity preflight for an explicitly supplied research candidate.

Never fetches files, grants rights, authenticates a publisher, or loads weights.
"""
import hashlib
import re
from pathlib import Path

SHA_RE=re.compile(r'^[0-9a-f]{64}$')


def inspect_files(directory,manifest):
    """Return integrity observations only; no permission to execute or deploy."""
    if not isinstance(directory,(str,Path)) or not isinstance(manifest,dict):
        raise ValueError('directory and manifest required')
    if set(manifest)!={'files','source_url','revision','license_reference'} or any(
            type(manifest[k]) is not str or not manifest[k].strip()
            for k in ('source_url','revision','license_reference')):
        raise ValueError('fixed provenance fields required')
    specs=manifest['files']
    if not isinstance(specs,dict) or not 1<=len(specs)<=20:
        raise ValueError('bounded file inventory required')
    if Path(directory).is_symlink():raise ValueError('linked directory rejected')
    root=Path(directory).resolve(strict=True)
    if not root.is_dir():raise ValueError('directory required')
    digests={};total=0
    for name,spec in specs.items():
        if (type(name) is not str or not name or Path(name).name!=name or
                not isinstance(spec,dict) or set(spec)!={'sha256','bytes'} or
                type(spec['sha256']) is not str or not SHA_RE.fullmatch(spec['sha256']) or
                type(spec['bytes']) is not int or not 0<spec['bytes']<=10_000_000_000):
            raise ValueError('exact basenames, sizes and hashes required')
        path=root/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size!=spec['bytes']:
            raise ValueError('missing, linked, or size-mismatched file')
        digest=hashlib.sha256()
        with path.open('rb') as f:
            while block:=f.read(1024*1024):digest.update(block)
        if digest.hexdigest()!=spec['sha256']:raise ValueError('hash mismatch')
        digests[name]=digest.hexdigest();total+=spec['bytes']
    if {p.name for p in root.iterdir()}!=set(specs):
        raise ValueError('unlisted files in candidate directory')
    return {'integrity_matches_supplied_manifest':True,'observed_sha256':digests,
            'total_bytes':total,'publisher_authenticated':False,
            'license_certified':False,'safe_to_execute':False,
            'may_install_weights':False}
