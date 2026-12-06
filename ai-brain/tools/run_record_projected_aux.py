#!/usr/bin/env python3
import argparse,copy,json,hashlib
from pathlib import Path
import numpy as np
from run_record_auxiliary import ROOT,fresh,RecordSetLearner,AdamUpdates,encode,take,sha,draw,blend,breakdown
from run_record_single_focus import single_confusion
from run_auxiliary_gradient_diagnostics import geometry,summarize
from brain_engine.auxiliary_projection import project_auxiliary

ENCODER=['embedding','w','b']
HEAD=['out','bias']


def setup(main,arm):
    if arm=='shared_head':return main,main.params
    if arm not in ['split_heads','split_detached','aux_projected']:raise ValueError('unknown arm')
    auxiliary=copy.deepcopy(main)
    for k in ENCODER:auxiliary.params[k]=main.params[k]
    params={k:main.params[k] for k in ENCODER}
    for k in HEAD:params['main_'+k]=main.params[k];params['aux_'+k]=auxiliary.params[k]
    return auxiliary,params


def combine(g,h,arm):
    if arm=='shared_head':return blend(g,h)
    if arm not in ['split_heads','split_detached','aux_projected']:raise ValueError('unknown arm')
    projected,_=project_auxiliary(g,h,ENCODER)
    result={k:(g[k]+(projected[k] if arm=='aux_projected' else h[k]))/2 if arm!='split_detached' else g[k]/2 for k in ENCODER}
    for k in HEAD:result['main_'+k]=g[k]/2;result['aux_'+k]=h[k]/2
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/record_projected_aux01');args=ap.parse_args();out=args.output
    if out.exists():raise SystemExit('Output exists')
    pp=ROOT/'evaluation/record_projected_aux_protocol.json';protocol=json.loads(pp.read_text());cp=ROOT/'state/text_weight_pilot/record_pair_split01/cases.json';axp=ROOT/'state/text_weight_pilot/record_auxiliary01/auxiliary_cases.json';cases=json.loads(cp.read_text());aux=json.loads(axp.read_text());second_rows=aux+[copy.deepcopy(r) for r in cases['train'] if r['label']==3]
    vocab=['<UNK>']+sorted({c for r in cases['train'] for f in ['premise','claim'] for c in r[f]})
    result={'protocol':protocol,'runs':[],'provenance':{'protocol':sha(pp),'runner':sha(__file__),'cases':sha(cp),'auxiliary':sha(axp),'model':sha(ROOT/'brain_engine/record_set_learner.py'),'projection':sha(ROOT/'brain_engine/auxiliary_projection.py'),'optimizer':sha(ROOT/'brain_engine/gradient_updates.py'),'numpy':np.__version__}}
    out.mkdir(parents=True)
    for seed in protocol['seeds']:
        for arm in protocol['arms']:
            m=RecordSetLearner(fresh(vocab,seed));a,params=setup(m,arm);train=encode(m,cases['train']);dev=encode(m,cases['development']);ax=encode(a,aux);second=encode(a,second_rows)
            initial_equal=bool(np.array_equal(m.forward(train[0])[2],a.forward(train[0])[2]));assert initial_equal
            m.save(out/f'{seed}_{arm}_main_initial.npz');a.save(out/f'{seed}_{arm}_aux_initial.npz')
            def measure():
                d=m.measure(*dev)
                return {'train':m.measure(*train),'auxiliary_head_fit':a.measure(*ax),'main_head_on_auxiliary':m.measure(*ax),'development':d,'single_development':single_confusion(cases['development'],d),'breakdown':breakdown(cases['development'],d)}
            before=measure();opt=AdamUpdates(params,rate=protocol['rate']);rng=np.random.default_rng(seed+8700);other=np.random.default_rng(seed+9700);digest=hashlib.sha256();counts=np.zeros(len(train[1]),dtype=int);scounts=np.zeros(len(second[1]),dtype=int);logs=[];projection_count=0;post_negative_count=0
            for step in range(1,protocol['steps']+1):
                ids=draw(rng,train[1]);jds=draw(other,second[1]);digest.update(ids.tobytes());digest.update(jds.tobytes());np.add.at(counts,ids,1);np.add.at(scounts,jds,1)
                loss,g=m.gradients(take(train[0],ids),train[1][ids]);aloss,h=a.gradients(take(second[0],jds),second[1][jds])
                projected,info=project_auxiliary(g,h,ENCODER)
                projection_count+=int(info['projection_applied'])
                post_negative_count+=int(info['after_dot'] < -1e-12*max(1.,abs(info['before_dot'])))
                sampled=step==1 or step%100==0
                if sampled:old_main={k:v.copy() for k,v in m.params.items()}
                combined=combine(g,h,arm)
                opt.apply(params,combined);m.updates+=1
                if sampled:
                    displacement_dot=sum(float(np.sum(g[k]*(m.params[k]-old_main[k]))) for k in m.params)
                    raw_descent_dot=sum(float(np.sum(g[k]*combined[k])) for k in ENCODER)+sum(float(np.sum(g[k]*combined['main_'+k])) for k in HEAD)
                    logs.append({'step_before_update':step,'main_loss':loss,'auxiliary_stream_loss':aloss,'encoder':geometry(g,h,ENCODER),'candidate_projection':info,'raw_main_descent_dot':raw_descent_dot,'adam_displacement_dot_main_gradient':displacement_dot})
                if a is not m:a.updates+=1
            after=measure();mp=out/f'{seed}_{arm}_main.npz';apath=out/f'{seed}_{arm}_aux.npz';m.save(mp);a.save(apath);opt.save(out/f'{seed}_{arm}_optimizer.npz')
            result['runs'].append({'seed':seed,'arm':arm,'before':before,'after':after,'parameters':sum(v.size for v in params.values()),'initial_heads_function_equal':initial_equal,'sample_schedule_sha256':digest.hexdigest(),'main_exposures_per_row':counts.tolist(),'second_exposures_per_row':scounts.tolist(),'class_exposures':[int(counts[train[1]==c].sum()+scounts[second[1]==c].sum()) for c in range(4)],'projection_candidate_steps':projection_count,'candidate_projection_negative_beyond_tolerance':post_negative_count,'gradient_log':logs,'gradient_sample_summary':summarize([v['encoder'] for v in logs]),'main_sha256':sha(mp),'auxiliary_sha256':sha(apath),'updates':m.updates,'adam_step':opt.step})
            print(seed,arm,'dev',round(after['development']['accuracy'],4),'single',round(after['single_development']['accuracy'],4),'false_conflict',round(after['single_development']['false_conflict_fraction'],4),'aux',round(after['auxiliary_head_fit']['accuracy'],4),flush=True)
    for seed in protocol['seeds']:assert len({r['sample_schedule_sha256'] for r in result['runs'] if r['seed']==seed})==1
    result['sources_unchanged']=sha(cp)==result['provenance']['cases'] and sha(axp)==result['provenance']['auxiliary'];assert result['sources_unchanged']
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
