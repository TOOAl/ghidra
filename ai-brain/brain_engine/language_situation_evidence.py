"""Development-only typed situation inventory; no natural-language interpretation.

Separates supplied statements from confirmed world facts. A conflicting source is
not silently overwritten by the last one. This is infrastructure for assessing
context recognition, not a learned model or identity verification.
"""

ALLOWED=('speaker','listener','condition_met','actual_help_occurred','utterance_attribution')


def reconcile_situation(claims):
    """Return each variable's asserted value or unresolved reason with sources."""
    if not isinstance(claims,list):raise ValueError('claim list required')
    slots={key:[] for key in ALLOWED}
    seen=set()
    for item in claims:
        if not isinstance(item,dict) or set(item)!={'variable','value','source'}:
            raise ValueError('variable, value and source required')
        key,value,source=item['variable'],item['value'],item['source']
        if key not in slots or not isinstance(source,str) or not source.strip():
            raise ValueError('unsupported variable or untraceable source')
        if key in ('speaker','listener'):
            if not isinstance(value,str) or not value.strip():
                raise ValueError('person label must be nonempty text')
        elif key=='utterance_attribution':
            if value not in ('direct','quoted','unknown') or type(value) is not str:
                raise ValueError('unsupported attribution type')
        elif type(value) is not bool:
            raise ValueError('condition and event claims must be boolean')
        if (key,source) in seen:
            raise ValueError('duplicate source for variable')
        seen.add((key,source))
        slots[key].append((value,source))
    result={}
    for key,values in slots.items():
        if not values:
            result[key]={'status':'missing','value':None,'sources':[]}
        elif any(v!=values[0][0] for v,_ in values[1:]):
            result[key]={'status':'conflict','value':None,'sources':[s for _,s in values]}
        else:
            result[key]={'status':'asserted_not_world_verified','value':values[0][0],
                         'sources':[s for _,s in values]}
    return result
