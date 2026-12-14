"""Explicit, bounded developmental training job; never installs weights.

No heartbeat path calls this class. Only the local UI's explicit action may start
it. Experiment data are authored and already exposed, so completion != promotion.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import uuid


def validate_receipt(root, folder, data):
    """Check local artifact integrity, not independent accuracy or rights."""
    root=Path(root);folder=Path(folder)
    try:
        if (data['status']!='complete' or data['promotion_eligible'] is not False or
                data['independent_evaluation_proven'] is not False or
                data['config']['updates_per_condition']!=80 or
                data['config']['batch_size']!=4):
            return False
        sources=((root/'state/language_understanding/single_help_trial02/cases.json',data['cases_sha256']),
                 (root/'evaluation/language_forge_counterfactual_dev_20261108.json',data['probe_sha256']))
        if any(not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest
               for p,digest in sources):return False
        conditions=data['conditions']
        # This workshop always invokes --include-projected: exactly four arms.
        # Older three-arm receipts are not evidence for its four-arm UI.
        if not isinstance(conditions,list) or len(conditions)!=4:return False
        expected={(0.3,False,False),(1.0,False,False),
                  (1.0,True,False),(1.0,False,True)}
        if any(type(item['state_weight']) not in (float,int) or
               type(item['stop_state_encoder']) is not bool or
               type(item['project_conflict']) is not bool for item in conditions):
            return False
        identities={(item['state_weight'],item['stop_state_encoder'],item['project_conflict'])
                    for item in conditions}
        if identities!=expected:return False
        for item in conditions:
            if (item['status']!='complete' or item['training']['updates_completed']!=80 or
                    item['training']['training_text_exposures']!=320):return False
            name=item['snapshot']['filename']
            if not isinstance(name,str) or Path(name).name!=name or not name.endswith('.npz'):
                return False
            path=folder/name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=item['snapshot']['sha256']:
                return False
            if len(conditions)==4:
                if (item['snapshot'].get('probe_predictions_replayed') is not True or
                        item['snapshot'].get('development_metrics_replayed') is not True):
                    return False
                counts=item['training']['after']['development']['counts']['all']
                total=counts['total']
                probe=item['probe']
                predictions=item['training']['after']['development']['predictions']
                dev={c['case_id']:c for c in json.loads(sources[0][0].read_text())
                     if c['split']=='observed_development'}
                if (len(dev)!=24 or not isinstance(predictions,list) or len(predictions)!=24 or
                        {p['case_id'] for p in predictions}!=set(dev)):
                    return False
                hits={key:0 for key in ('helper','recipient','state','joint')}
                for p in predictions:
                    c=dev[p['case_id']]
                    flags={key:p[key]==c[key] for key in ('helper','recipient')}
                    flags['state']=p['state']==c['clause_state']
                    for key in ('helper','recipient','state'):
                        hits[key]+=flags[key]
                    hits['joint']+=all(flags.values())
                probe_predictions=probe['predictions']
                probe_cases={c['id']:c for c in json.loads(sources[1][0].read_text())['cases']}
                if (len(probe_cases)!=6 or not isinstance(probe_predictions,list) or
                        len(probe_predictions)!=6 or
                        {p['id'] for p in probe_predictions}!=set(probe_cases)):
                    return False
                probe_joint=0
                for p in probe_predictions:
                    c=probe_cases[p['id']]
                    role=p['helper']==c['helper'] and p['recipient']==c['recipient']
                    state=p['state']==c['state']
                    if p['role_pair_exact'] is not role or p['state_exact'] is not state:
                        return False
                    probe_joint+=role and state
                if probe_joint!=probe['joint_exact']:
                    return False
                if (type(total) is not int or total!=24 or
                        any(counts[k]!=hits[k] for k in hits) or
                        any(type(counts[key]) is not int or not 0<=counts[key]<=total
                            for key in ('helper','recipient','state','joint')) or
                        counts['joint']>min(counts['helper'],counts['recipient'],counts['state']) or
                        type(probe['total']) is not int or probe['total']!=6 or
                        type(probe['joint_exact']) is not int or
                        not 0<=probe['joint_exact']<=probe['total']):
                    return False
        return True
    except (KeyError,TypeError,ValueError,OSError):
        return False


class LanguageWorkshop:
    def __init__(self, root):
        self.root=Path(root)
        self._lock=threading.Lock()
        self._job=None
        self._worker=None
        self._stopping=False
        # A completed receipt stays visible after a server restart. Never
        # resume an interrupted subprocess or treat its folder as success.
        runs=self.root/'state/language_understanding/workshop_runs'
        if runs.is_dir():
            completed=[]
            for folder in runs.iterdir():
                if not folder.is_dir():continue
                report=folder/'result.json'
                try:
                    if validate_receipt(self.root,folder,json.loads(report.read_text())):
                        completed.append((report.stat().st_mtime,folder))
                except (OSError,ValueError,TypeError):
                    continue
            if completed:
                _,folder=max(completed)
                self._job={'id':folder.name,'status':'complete','output':str(folder),
                           'promotion_eligible':False,'model_installed':False,
                           'restored_receipt':True}

    def _python(self):
        # Prefer a prepared per-platform CPU environment (which includes NumPy),
        # then a bundled runtime and sibling venv. Windows uses Scripts/python.exe;
        # POSIX uses bin/python. Never install packages or download weights on a UI request.
        from .cpu_dependencies import cpu_environment_python
        prepared_cpu=cpu_environment_python(self.root)
        bundled=self.root/'runtime'/'python'
        sibling_venv=self.root.parent/'.venv'
        if sys.platform == 'win32':
            candidates=((prepared_cpu,) if prepared_cpu else ()) + (
                bundled/'python.exe',sibling_venv/'Scripts'/'python.exe')
        else:
            candidates=((prepared_cpu,) if prepared_cpu else ()) + (
                bundled/'bin'/'python3',bundled/'bin'/'python',sibling_venv/'bin'/'python')
        return next((candidate for candidate in candidates if candidate.is_file()),
                    Path(sys.executable))

    def start(self):
        with self._lock:
            if self._stopping:raise RuntimeError('server stopping')
            if self._job and self._job['status']=='running':raise RuntimeError('experiment already running')
        try:
            check=subprocess.run([str(self._python()),'-c','import numpy'],
                                 stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5)
        except (OSError,subprocess.TimeoutExpired) as exc:
            raise RuntimeError('optional NumPy training environment unavailable') from exc
        if check.returncode!=0:
            raise RuntimeError('optional NumPy training environment unavailable')
        with self._lock:
            if self._stopping:raise RuntimeError('server stopping')
            if self._job and self._job['status']=='running':raise RuntimeError('experiment already running')
            runs=self.root/'state/language_understanding/workshop_runs'
            runs.mkdir(parents=True,exist_ok=True)
            # Never delete old evidence automatically. A bounded local budget
            # prevents repeated UI clicks from silently filling the disk.
            if sum(p.is_dir() for p in runs.iterdir())>=10:
                raise RuntimeError('local experiment budget reached; archive old runs deliberately')
            run_id=uuid.uuid4().hex
            output=runs/run_id
            self._job={'id':run_id,'status':'running','output':str(output),
                       'promotion_eligible':False,'model_installed':False}
            self._worker=threading.Thread(target=self._run,args=(run_id,output),daemon=True)
            self._worker.start()
        return self.status()

    def _run(self,run_id,output):
        with self._lock:
            if self._stopping:
                if self._job and self._job['id']==run_id:self._job['status']='stopped'
                return
        command=[str(self._python()),str(self.root/'tools/run_language_forge_state_weight_dev.py'),
                 '--execute-development-only','--include-projected','--output',str(output)]
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        try:
            proc=subprocess.Popen(command,cwd=self.root,env=env,stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True)
            with self._lock:
                stopping=self._stopping
                if self._job and self._job['id']==run_id:self._job['process']=proc
            if stopping:
                proc.terminate()
            try:
                stdout,_=proc.communicate(timeout=180)
                rc=proc.returncode
            except subprocess.TimeoutExpired:
                proc.kill();stdout,_=proc.communicate();rc=-1
            receipt_ok=False
            if rc==0:
                try:
                    receipt_ok=validate_receipt(self.root,output,json.loads((output/'result.json').read_text()))
                except (OSError,ValueError,TypeError):
                    pass
            with self._lock:
                if self._job and self._job['id']==run_id:
                    self._job['status']='stopped' if self._stopping else 'complete' if rc==0 and receipt_ok else 'failed'
                    if rc==0 and not receipt_ok:self._job['receipt_status']='invalid_artifact_or_provenance'
                    self._job['exit_code']=rc
                    self._job['log_tail']=stdout[-1500:]
                    self._job.pop('process',None)
        except (OSError,ValueError) as exc:
            with self._lock:
                if self._job and self._job['id']==run_id:
                    self._job.update(status='failed',error=type(exc).__name__)
                    self._job.pop('process',None)

    def status(self):
        with self._lock:
            if self._job is None:
                return {'status':'idle','promotion_eligible':False,'model_installed':False}
            job={k:v for k,v in self._job.items() if k!='process' and k!='output'}
            output=Path(self._job['output'])
        result=output/'result.json'
        if job['status']=='complete' and not result.is_file():
            job['status']='failed'
            job['receipt_status']='missing_artifact'
            return job
        if result.is_file():
            try:
                data=json.loads(result.read_text())
                if data.get('status')=='complete' and not validate_receipt(self.root,output,data):
                    job['status']='failed'
                    job['receipt_status']='invalid_artifact_or_provenance'
                    return job
                job['progress']=[{'state_weight':r['state_weight'],
                                  'stop_state_encoder':r['stop_state_encoder'],
                                  'project_conflict':r.get('project_conflict',False),
                                  'updates':r.get('training',{}).get('updates_completed',0),
                                  'status':r['status']}
                                 for r in data.get('conditions',[])]
                if job['status']=='complete' and data.get('status')=='complete':
                    job['development_results']=[{'state_weight':r['state_weight'],
                        'stop_state_encoder':r['stop_state_encoder'],
                        'project_conflict':r.get('project_conflict',False),
                        'dev_joint':r['training']['after']['development']['counts']['all']['joint'],
                        'dev_total':r['training']['after']['development']['counts']['all']['total'],
                        'probe_joint':r['probe']['joint_exact'], 'probe_total':r['probe']['total'],
                        'policy_decision':next((x['policy']['decision'] for x in data.get('candidate_reviews',[])
                            if x['state_weight']==r['state_weight'] and
                               x['stop_state_encoder']==r['stop_state_encoder'] and
                               x.get('project_conflict',False)==r.get('project_conflict',False)), 'baseline_only')}
                        for r in data['conditions']]
            except (OSError,ValueError,KeyError,TypeError):
                job['receipt_status']='unreadable'
                if job['status']=='complete':job['status']='failed'
        return job

    def stop(self):
        with self._lock:
            self._stopping=True
            process=self._job.get('process') if self._job else None
            worker=self._worker
        if process is not None and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
        if worker is not None:worker.join(timeout=10)
