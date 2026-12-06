#!/usr/bin/env python3
"""Bind review responses to a verified packet. Structural integrity, not truth."""
import argparse
import hashlib
import json
from pathlib import Path
from prepare_h1a_semantic_review import validate_responses


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def load_packet(directory):
    directory=Path(directory)
    manifest_path=directory/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    hashes=manifest.get('file_sha256',{})
    required={'prompts.json','author_key.json','responses_template.json','validation.json'}
    if not required.issubset(hashes):raise ValueError('packet manifest lacks required files')
    for name,sha in hashes.items():
        # Packet hashes may name direct children only, never external files.
        if not isinstance(name,str) or '/' in name or '\\' in name or name in {'.','..'}:
            raise ValueError('unsafe packet filename')
        if (directory/name).is_symlink():raise ValueError('symlink packet member not supported')
        if digest(directory/name)!=sha:raise ValueError('packet file hash mismatch: '+name)
    prompts=json.loads((directory/'prompts.json').read_text())
    if not isinstance(prompts,list) or not prompts:raise ValueError('packet must contain prompts')
    for p in prompts:
        if set(p)!={'review_id','text','question'} or any(not isinstance(v,str) or not v for v in p.values()):
            raise ValueError('invalid public prompt')
    template=json.loads((directory/'responses_template.json').read_text())
    summary=validate_responses(prompts,template)
    if summary['counts']['pending']!=len(prompts):raise ValueError('template must be entirely pending')
    return prompts,template,digest(manifest_path)


def make_bound_response(directory):
    prompts,template,manifest_sha=load_packet(directory)
    return {'packet_manifest_sha256':manifest_sha,'review':template}


def validate_bound_response(directory,envelope):
    prompts,template,manifest_sha=load_packet(directory)
    if set(envelope)!={'packet_manifest_sha256','review'}:raise ValueError('response envelope fields invalid')
    if envelope['packet_manifest_sha256']!=manifest_sha:raise ValueError('response belongs to a different packet')
    result=validate_responses(prompts,envelope['review'])
    result.update(packet_manifest_sha256=manifest_sha,packet_rows=len(prompts),
                  integrity_scope='packet member hashes and response binding only; not authenticity or semantic correctness')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet',required=True,type=Path)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--init-response',type=Path)
    group.add_argument('--responses',type=Path)
    args=parser.parse_args()
    try:
        if args.init_response is not None:
            # Exclusive creation protects an existing review from accidental reset.
            response=make_bound_response(args.packet)
            with args.init_response.open('x') as f:
                f.write(json.dumps(response,ensure_ascii=False,indent=2)+'\n')
            print('Created pending response: '+str(args.init_response))
        else:
            print(json.dumps(validate_bound_response(args.packet,json.loads(args.responses.read_text())),ensure_ascii=False,indent=2))
    except (ValueError,KeyError,TypeError,OSError) as exc:
        parser.exit(2,'Review packet rejected: '+str(exc)+'\n')


if __name__=='__main__':main()
