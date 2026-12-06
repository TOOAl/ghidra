#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.help_meanq_film_model import HelpMeanQFilmModel
from brain_engine.help_film_model import HelpFilmModel


def tiny():
    return HelpMeanQFilmModel(seed=7,embedding=1,hidden=1,head=1,helper_question='h',recipient_question='r')


class MeanQFilmTests(unittest.TestCase):
    def test_joint_finite_difference(self):
        m=tiny();eps=1e-5
        _,g=m.joint_loss_grad('ab',[0,1],[1,2],'denied',state_weight=0.3)
        for key,param in m.params.items():
            indices=list(np.ndindex(param.shape)) if key!='embedding' else [(ord(c),0) for c in 'abhr']
            for ix in indices:
                old=param[ix]
                param[ix]=old+eps;plus=m.joint_loss_grad('ab',[0,1],[1,2],'denied',state_weight=0.3)[0]
                param[ix]=old-eps;minus=m.joint_loss_grad('ab',[0,1],[1,2],'denied',state_weight=0.3)[0]
                param[ix]=old
                self.assertAlmostEqual((plus-minus)/(2*eps),g[key][ix],delta=2e-8)

    def test_mean_pooling_gives_larger_question_difference(self):
        meanq=HelpMeanQFilmModel(seed=7)
        film=HelpFilmModel(seed=7)
        text='민수가 지수를 도왔다.'
        _,cm=meanq.forward(text,meanq.helper_question)
        _,crm=meanq.forward(text,meanq.recipient_question)
        _,cf=film.forward(text,film.helper_question)
        _,crf=film.forward(text,film.recipient_question)
        diff_mean=float(np.linalg.norm(cm['q']-crm['q']))
        diff_final=float(np.linalg.norm(cf['q']-crf['q']))
        self.assertGreater(diff_mean,diff_final,f'mean {diff_mean} vs final {diff_final}')
        self.assertGreater(diff_mean,0.001)

    def test_parameter_count_same_as_film(self):
        m=HelpMeanQFilmModel(seed=7)
        self.assertEqual(sum(v.size for v in m.params.values()),70854)


if __name__=='__main__':unittest.main()
