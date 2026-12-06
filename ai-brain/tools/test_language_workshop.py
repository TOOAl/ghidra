import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import subprocess
import json
import threading
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.language_workshop import LanguageWorkshop, validate_receipt


class WorkshopTests(unittest.TestCase):
    def test_idle_and_explicit_single_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            workshop=LanguageWorkshop(Path(tmp))
            self.assertEqual(workshop.status()['status'],'idle')
            with patch.object(workshop,'_run',lambda *args:None), patch(
                    'brain_engine.language_workshop.subprocess.run',
                    return_value=subprocess.CompletedProcess([],0)):
                started=workshop.start()
                self.assertEqual(started['status'],'running')
                self.assertFalse(started['model_installed'])
                with self.assertRaises(RuntimeError):workshop.start()
            workshop.stop()
            with self.assertRaises(RuntimeError):workshop.start()

    def test_fake_complete_receipt_does_not_survive_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'state/language_understanding/workshop_runs/run1'
            folder.mkdir(parents=True)
            fake={'status':'complete','conditions':[]}
            (folder/'result.json').write_text(json.dumps(fake))
            self.assertFalse(validate_receipt(Path(tmp),folder,fake))
            self.assertEqual(LanguageWorkshop(Path(tmp)).status()['status'],'idle')

    def test_interrupted_receipt_is_not_resumed_or_reported_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/'state/language_understanding/workshop_runs/interrupted'
            folder.mkdir(parents=True)
            (folder/'result.json').write_text(json.dumps({'status':'incomplete','conditions':[
                {'state_weight':0.3,'stop_state_encoder':False,'status':'incomplete',
                 'training':{'updates_completed':30}}]}))
            workshop=LanguageWorkshop(root)
            self.assertEqual(workshop.status()['status'],'idle')
            self.assertFalse(workshop.status()['promotion_eligible'])
            self.assertTrue((folder/'result.json').exists())

    def test_four_arm_receipt_requires_both_replay_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/'state/language_understanding/workshop_runs/run'
            folder.mkdir(parents=True)
            train=root/'state/language_understanding/single_help_trial02/cases.json'
            train.parent.mkdir(parents=True)
            cases=[{'case_id':str(i),'split':'observed_development','helper':[0,1],
                    'recipient':[2,3],'clause_state':'affirmed'} for i in range(24)]
            train.write_text(json.dumps(cases))
            probe=root/'evaluation/language_forge_counterfactual_dev_20261108.json'
            probe.parent.mkdir(parents=True)
            probe.write_text(json.dumps({'cases':[{'id':str(i),'helper':'A',
                'recipient':'B','state':'affirmed'} for i in range(6)]}))
            import hashlib
            snapshot=folder/'model.npz'
            snapshot.write_bytes(b'weights')
            item={'status':'complete','training':{'updates_completed':80,'training_text_exposures':320,
                  'after':{'development':{'counts':{'all':{'total':24,'helper':24,
                  'recipient':24,'state':24,'joint':24}},
                  'predictions':[{'case_id':str(i),'helper':[0,1],
                  'recipient':[2,3],'state':'affirmed'} for i in range(24)]}}},
                  'probe':{'total':6,'joint_exact':0,'predictions':[
                      {'id':str(i),'helper':'X','recipient':'B','state':'affirmed',
                       'role_pair_exact':False,'state_exact':True} for i in range(6)]},
                  'snapshot':{'filename':'model.npz','sha256':hashlib.sha256(b'weights').hexdigest(),
                              'probe_predictions_replayed':True}}
            record={'status':'complete','promotion_eligible':False,
                    'independent_evaluation_proven':False,
                    'config':{'updates_per_condition':80,'batch_size':4},
                    'cases_sha256':hashlib.sha256(train.read_bytes()).hexdigest(),
                    'probe_sha256':hashlib.sha256(probe.read_bytes()).hexdigest(),
                    'conditions':[dict(item,state_weight=w,stop_state_encoder=s,
                        project_conflict=p) for w,s,p in [(0.3,False,False),(1.0,False,False),
                            (1.0,True,False),(1.0,False,True)]]}
            self.assertFalse(validate_receipt(root,folder,record))
            item['snapshot']['development_metrics_replayed']=True
            self.assertTrue(validate_receipt(root,folder,record))
            removed=record['conditions'].pop()
            self.assertFalse(validate_receipt(root,folder,record))
            record['conditions'].append(removed)
            removed['state_weight']=0.3
            self.assertFalse(validate_receipt(root,folder,record))
            removed['state_weight']=1.0
            self.assertTrue(validate_receipt(root,folder,record))
            removed['state_weight']=True  # True == 1.0 in Python, but not a weight.
            self.assertFalse(validate_receipt(root,folder,record))
            removed['state_weight']=1.0
            removed['project_conflict']=1  # 1 == True, but not a boolean flag.
            self.assertFalse(validate_receipt(root,folder,record))
            removed['project_conflict']=True
            item['training']['after']['development']['counts']['all']['joint']=999
            self.assertFalse(validate_receipt(root,folder,record))
            item['training']['after']['development']['counts']['all']['joint']=24
            item['training']['after']['development']['counts']['all']['helper']=23
            self.assertFalse(validate_receipt(root,folder,record))
            item['training']['after']['development']['counts']['all']['helper']=24
            item['probe']['joint_exact']=1
            self.assertFalse(validate_receipt(root,folder,record))
            item['probe']['joint_exact']=7
            self.assertFalse(validate_receipt(root,folder,record))
            item['probe']['joint_exact']=0
            item['probe']['predictions'][0]['role_pair_exact']=True
            self.assertFalse(validate_receipt(root,folder,record))

    def test_real_local_receipt_reloads_if_available(self):
        root=Path(__file__).resolve().parents[1]
        runs=root/'state/language_understanding/workshop_runs'
        if not runs.is_dir():self.skipTest('optional local run unavailable')
        status=LanguageWorkshop(root).status()
        if status['status']=='idle':
            self.skipTest('no current receipt with development replay marker')
        self.assertEqual(status['status'],'complete')
        self.assertTrue(status['restored_receipt'])
        self.assertFalse(status['model_installed'])
        folder=runs/status['id']
        data=json.loads((folder/'result.json').read_text())
        self.assertTrue(validate_receipt(root,folder,data))
        data['conditions'][0]['snapshot']['sha256']='0'*64
        self.assertFalse(validate_receipt(root,folder,data))

    def test_shutdown_during_spawn_terminates_late_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            workshop=LanguageWorkshop(Path(tmp))
            spawning=threading.Event()
            release=threading.Event()
            class FakeProcess:
                returncode=None
                terminated=False
                def terminate(self):self.terminated=True;self.returncode=-15
                def poll(self):return self.returncode
                def wait(self,timeout=None):return self.returncode
                def communicate(self,timeout=None):return ('',None)
            process=FakeProcess()
            def spawn(*args,**kwargs):
                spawning.set()
                if not release.wait(timeout=5):raise RuntimeError('test timed out')
                return process
            with patch('brain_engine.language_workshop.subprocess.Popen',side_effect=spawn):
                workshop._job={'id':'id','status':'running','output':str(Path(tmp)/'output'),
                               'promotion_eligible':False,'model_installed':False}
                worker=threading.Thread(target=workshop._run,args=('id',Path(tmp)/'output'))
                workshop._worker=worker
                worker.start()
                self.assertTrue(spawning.wait(timeout=2))
                stopper=threading.Thread(target=workshop.stop)
                stopper.start();release.set()
                stopper.join(timeout=4);worker.join(timeout=4)
                self.assertFalse(worker.is_alive())
                self.assertTrue(process.terminated)
                self.assertEqual(workshop.status()['status'],'stopped')

    def test_two_simultaneous_starts_only_one_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            workshop=LanguageWorkshop(Path(tmp))
            gate=threading.Barrier(3)
            outcomes=[]
            def request():
                gate.wait(timeout=3)
                try:outcomes.append(workshop.start()['status'])
                except RuntimeError:outcomes.append('rejected')
            with patch.object(workshop,'_run',lambda *args:None), patch(
                    'brain_engine.language_workshop.subprocess.run',
                    return_value=subprocess.CompletedProcess([],0)):
                workers=[threading.Thread(target=request) for _ in range(2)]
                for worker in workers:worker.start()
                gate.wait(timeout=3)
                for worker in workers:worker.join(timeout=3)
            self.assertCountEqual(outcomes,['running','rejected'])
            workshop.stop()

    def test_real_child_is_stopped_on_shutdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            script=root/'tools/run_language_forge_state_weight_dev.py'
            script.parent.mkdir()
            script.write_text('import time\ntime.sleep(20)\n')
            workshop=LanguageWorkshop(root)
            output=root/'state/language_understanding/workshop_runs/test'
            workshop._job={'id':'test','status':'running','output':str(output),
                           'promotion_eligible':False,'model_installed':False}
            spawned=threading.Event()
            actual_popen=subprocess.Popen
            children=[]
            def spawn(*args,**kwargs):
                process=actual_popen(*args,**kwargs)
                children.append(process)
                spawned.set()
                return process
            with patch('brain_engine.language_workshop.subprocess.Popen',side_effect=spawn):
                worker=threading.Thread(target=workshop._run,args=('test',output))
                workshop._worker=worker
                worker.start()
                self.assertTrue(spawned.wait(timeout=3))
                workshop.stop()
                worker.join(timeout=3)
            self.assertFalse(worker.is_alive())
            self.assertIsNotNone(children[0].poll())
            self.assertEqual(workshop.status()['status'],'stopped')

    def test_receipt_removed_or_corrupted_after_completion_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/'state/language_understanding/workshop_runs/test'
            folder.mkdir(parents=True)
            workshop=LanguageWorkshop(root)
            workshop._job={'id':'test','status':'complete','output':str(folder),
                           'exit_code':0,'promotion_eligible':False,'model_installed':False}
            missing=workshop.status()
            self.assertEqual((missing['status'],missing['receipt_status']),
                             ('failed','missing_artifact'))
            (folder/'result.json').write_text('{broken')
            malformed=workshop.status()
            self.assertEqual((malformed['status'],malformed['receipt_status']),
                             ('failed','unreadable'))
            self.assertNotIn('development_results',malformed)
            self.assertFalse(malformed['model_installed'])

    def test_zero_exit_without_receipt_is_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            script=root/'tools/run_language_forge_state_weight_dev.py'
            script.parent.mkdir()
            script.write_text('pass\n')
            workshop=LanguageWorkshop(root)
            output=root/'state/language_understanding/workshop_runs/test'
            workshop._job={'id':'test','status':'running','output':str(output),
                           'promotion_eligible':False,'model_installed':False}
            workshop._run('test',output)
            status=workshop.status()
            self.assertEqual(status['status'],'failed')
            self.assertEqual(status['exit_code'],0)
            self.assertEqual(status['receipt_status'],'invalid_artifact_or_provenance')

    def test_real_failed_child_partial_receipt_never_becomes_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            script=root/'tools/run_language_forge_state_weight_dev.py'
            script.parent.mkdir()
            script.write_text('import sys,json\nfrom pathlib import Path\n'
                              'folder=Path(sys.argv[sys.argv.index("--output")+1])\n'
                              'folder.mkdir(parents=True)\n'
                              '(folder/"result.json").write_text(json.dumps({' 
                              '"status":"incomplete","conditions":[]}))\n'
                              'sys.exit(2)\n')
            workshop=LanguageWorkshop(root)
            output=root/'state/language_understanding/workshop_runs/test'
            workshop._job={'id':'test','status':'running','output':str(output),
                           'promotion_eligible':False,'model_installed':False}
            workshop._run('test',output)
            status=workshop.status()
            self.assertEqual((status['status'],status['exit_code']),('failed',2))
            self.assertNotIn('development_results',status)
            self.assertEqual(LanguageWorkshop(root).status()['status'],'idle')

    def test_missing_numpy_fails_before_new_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            workshop=LanguageWorkshop(Path(tmp))
            with patch('brain_engine.language_workshop.subprocess.run',
                       return_value=subprocess.CompletedProcess([],1)):
                with self.assertRaisesRegex(RuntimeError,'NumPy'):
                    workshop.start()
            self.assertEqual(workshop.status()['status'],'idle')

    def test_timeout_kills_child_and_never_reports_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            workshop=LanguageWorkshop(Path(tmp))
            class TimedOut:
                returncode=-9
                killed=False
                calls=0
                def communicate(self,timeout=None):
                    self.calls+=1
                    if self.calls==1:raise subprocess.TimeoutExpired(['train'],timeout)
                    return ('timed out',None)
                def kill(self):self.killed=True
            fake=TimedOut()
            workshop._job={'id':'timed','status':'running','output':str(Path(tmp)/'run'),
                           'promotion_eligible':False,'model_installed':False}
            with patch('brain_engine.language_workshop.subprocess.Popen',return_value=fake):
                workshop._run('timed',Path(tmp)/'run')
            self.assertTrue(fake.killed)
            self.assertEqual(workshop.status()['status'],'failed')
            self.assertFalse(workshop.status()['model_installed'])

    def test_local_run_budget_refuses_without_deleting_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs=Path(tmp)/'state/language_understanding/workshop_runs'
            for i in range(10):(runs/str(i)).mkdir(parents=True)
            workshop=LanguageWorkshop(Path(tmp))
            with patch('brain_engine.language_workshop.subprocess.run',
                       return_value=subprocess.CompletedProcess([],0)):
                with self.assertRaisesRegex(RuntimeError,'budget'):
                    workshop.start()
            self.assertEqual(sum(p.is_dir() for p in runs.iterdir()),10)

    def test_no_silent_install_in_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            workshop=LanguageWorkshop(Path(tmp))
            self.assertFalse(workshop.status()['promotion_eligible'])
            self.assertFalse(workshop.status()['model_installed'])


if __name__=='__main__':unittest.main()
