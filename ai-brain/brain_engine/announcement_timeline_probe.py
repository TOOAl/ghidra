"""Narrow, abstaining research probe for explicit Korean month/day announcements.

Extracts only dated notices in a known surface template. Never infers that an
announced plan actually happened; never interprets other event families.
"""
import re
from datetime import date, timedelta

DATE=r'(\d{1,2})월\s*(\d{1,2})일'
FIRST=re.compile(rf'^{DATE}에\s+"{DATE}부터\s+([^"\n]+)"이라는\s+안내문이\s+붙었고,\s*')
SECOND=re.compile(rf'{DATE}에\s+"{DATE}로\s+(일주일|\d+일)\s+미루겠다"는\s+추가\s+공지가\s+떴으며,\s*')
THIRD=re.compile(rf'{DATE}에\s+"내일부터\s+바로\s+시행한다"는\s+문자가\s+왔다\.\s*$')


def _day(month, day):
    if not 1 <= int(month) <= 12: raise ValueError('invalid month')
    # Year is a calculation convention only; no real year supplied by text.
    return date(2025, int(month), int(day))


def probe(text):
    def held(reason):
        return {'status':'held','reason':reason,'notices':[],
                'actual_implementation_verified':False}
    if not isinstance(text,str) or len(text)>1000:return held('invalid_input')
    one=FIRST.match(text)
    if not one:return held('unsupported_first_notice')
    two=SECOND.match(text,one.end())
    if not two:return held('unsupported_revision')
    three=THIRD.match(text,two.end())
    if not three:return held('unsupported_final_notice')
    try:
        publish1, plan1 = _day(*one.group(1,2)),_day(*one.group(3,4))
        publish2, plan2 = _day(*two.group(1,2)),_day(*two.group(3,4))
        publish3=_day(*three.group(1,2))
        if not (publish1<publish2<publish3 and publish1<=plan1 and publish2<=plan2):
            return held('date_order_unresolved')
        # Reject year crossover rather than invent a year.
        if publish1.month>publish3.month or plan1.month<publish1.month or plan2.month<plan1.month:
            return held('year_boundary_unresolved')
    except ValueError:
        return held('invalid_date')
    claimed=7 if two.group(5)=='일주일' else int(two.group(5)[:-1])
    if claimed>366:return held('unbounded_shift')
    actual=(plan2-plan1).days
    implied=publish3+timedelta(days=1)
    return {'status':'notice_claims_only','reason':None,
            'notices':[{'published':str(publish1)[5:],'planned_start':str(plan1)[5:]},
                       {'published':str(publish2)[5:],'planned_start':str(plan2)[5:],
                        'claimed_shift_days':claimed,'date_shift_days':actual},
                       {'published':str(publish3)[5:],'implied_planned_start':str(implied)[5:]}],
            'inconsistency':claimed!=actual or plan2!=implied,
            'inconsistency_reasons':(['stated_shift_vs_calendar' ] if claimed!=actual else [])+
              (['revision_vs_final_notice'] if plan2!=implied else []),
            'actual_implementation_verified':False,'year_verified':False,
            'question_target_interpreted':False}
