"""Fail-closed checklist for proposed external evaluation corpora.

An unchecked claim or a caller-created 'yes' is not a legal review or license.
This function NEVER authorizes a download, training, or weight installation.
"""

REQUIRED=('primary_source_rights','derived_distribution_rights',
          'attribution_obligations','privacy_review','task_fit',
          'independent_label_plan','exposure_split_plan')


def assess_candidate(evidence):
    if not isinstance(evidence,dict) or set(evidence)-set(REQUIRED):
        raise ValueError('known evidence mapping required')
    missing=[]
    for key in REQUIRED:
        item=evidence.get(key)
        if item is None:
            missing.append(key)
        elif (not isinstance(item,dict) or set(item)!={'status','reference'} or
              type(item['status']) is not str or
              item['status'] not in ('unreviewed','blocked','reviewed') or
              not isinstance(item['reference'],str) or not item['reference'].strip()):
            raise ValueError('structured evidence and reference required: '+key)
        elif item['status']!='reviewed':
            missing.append(key)
    return {'decision':'blocked_missing_review' if missing else 'manual_external_review_required',
            'unresolved':missing,'may_download':False,'may_train':False,
            'may_install_weights':False,'rights_certified':False}
