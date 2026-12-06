#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.help_film_model import HelpFilmModel
from brain_engine.single_help_model import SingleHelpModel


def tiny():
    return HelpFilmModel(seed=7,embedding=1,hidden=1,head=1,helper_question='h',recipient_question='r')


class FilmTests(unittest.TestCase):
    def test_parameter_count_and_no_dead_head(self):
        full=HelpFilmModel(seed=7)
        self.assertNotIn('head_w',full.params)
        self.assertIn('film_w',full.params)
        self.assertIn('head_w_film',full.params)
        # 62534 -16384 +16384+128+8192 = 70854
        self.assertEqual(sum(v.size for v in full.params.values()),70854)

    def test_joint_finite_difference(self):
        m=tiny();eps=1e-5
        for w in [1.0,0.3]:
            _,g=m.joint_loss_grad('ab',[0,1],[1,2],'denied',state_weight=w)
            for key,param in m.params.items():
                indices=list(np.ndindex(param.shape)) if key!='embedding' else [(ord(c),0) for c in 'abhr']
                for ix in indices:
                    old=param[ix]
                    param[ix]=old+eps;plus=m.joint_loss_grad('ab',[0,1],[1,2],'denied',state_weight=w)[0]
                    param[ix]=old-eps;minus=m.joint_loss_grad('ab',[0,1],[1,2],'denied',state_weight=w)[0]
                    param[ix]=old
                    self.assertAlmostEqual((plus-minus)/(2*eps),g[key][ix],delta=2e-8)

    def test_initial_question_sensitivity_larger_than_additive(self):
        # With FiLM, swapping questions should change nonnull distribution more than additive head at init.
        # Use full-size models with same seed for fair comparison.
        film=HelpFilmModel(seed=7)
        orig=SingleHelpModel(seed=7)
        text='민수가 지수를 도왔다.'
        def nonnull_tv(model):
            a,_=model.forward(text,model.helper_question)
            b,_=model.forward(text,model.recipient_question)
            def probs(x):
                z=np.exp(x[:-1]-x[:-1].max());return z/z.sum()
            return float(.5*np.abs(probs(a)-probs(b)).sum())
        tv_film=nonnull_tv(film);tv_orig=nonnull_tv(orig)
        # FiLM has multiplicative path; initial TV still small but larger than additive.
        # Real test is learnability (training), not initial magnitude alone.
        self.assertGreater(tv_film,tv_orig,f'film {tv_film} vs orig {tv_orig}')
        self.assertGreater(tv_film,1e-7)

    def test_state_weight_scaling(self):
        m=tiny()
        loss1,g1=m.joint_loss_grad('ab',[0,1],[1,2],'denied',state_weight=1.0)
        loss03,g03=m.joint_loss_grad('ab',[0,1],[1,2],'denied',state_weight=0.3)
        # role-only baseline via loss_grad average
        hl,_=m.loss_grad('ab','h',[0,1]);rl,_=m.loss_grad('ab','r',[1,2])
        role=.5*(hl+rl)
        self.assertAlmostEqual(loss1-role,1.0*(loss1-role),delta=1e-12)
        self.assertAlmostEqual(loss03-role,0.3*(loss1-role),delta=1e-12)

    def test_invalid_inputs_rejected(self):
        m=tiny()
        with self.assertRaises(ValueError):m.joint_loss_grad('ab',None,[1,2],'denied')
        with self.assertRaises(ValueError):m.joint_loss_grad('ab',[0,1],[1,2],'denied',state_weight=-1)
        with self.assertRaises(ValueError):m.role_loss_grad('ab','other',[0,1])


if __name__=='__main__':unittest.main()
