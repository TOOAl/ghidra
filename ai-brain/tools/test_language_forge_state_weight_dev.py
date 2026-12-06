import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_language_forge_state_weight_dev import (evaluate_probe, StopStateEncoderView,
    ProjectConflictingStateView, project_conflicting_state)
from run_help_role_token_v5 import FilmTrainingView
from brain_engine.help_role_token_film_model import HelpRoleTokenFilmModel
import numpy as np


class ProbeMetricTests(unittest.TestCase):
    def test_joint_requires_both_roles_and_state(self):
        class FakeModel:
            def predict_components(self,text):
                return {'helper':{'quote':'서연'},'recipient':{'quote':'도윤'},
                        'clause_state':'denied'}
        cases=[{'id':'x','text':'문장','helper':'서연','recipient':'도윤','state':'affirmed'}]
        r=evaluate_probe(FakeModel(),cases)
        self.assertEqual((r['role_pair_exact'],r['state_exact'],r['joint_exact']),(1,0,0))

    def test_conflicting_gradient_projection_nonnegative_dot(self):
        role={'x':np.array([2.,0.]), 'y':np.array([0.,1.])}
        state={'x':np.array([-3.,4.]), 'y':np.array([0.,-1.])}
        adjusted=project_conflicting_state(role,state,('x','y'))
        dot=sum(float(np.sum(role[k]*adjusted[k])) for k in role)
        self.assertAlmostEqual(dot,0,places=10)
        aligned={'x':np.array([1.,2.]),'y':np.array([0.,1.])}
        for k,v in project_conflicting_state(role,aligned,('x','y')).items():
            np.testing.assert_allclose(v,aligned[k])

    def test_projected_state_head_unchanged_and_shared_role_direction_not_opposed(self):
        model=HelpRoleTokenFilmModel(seed=7)
        text='민수가 지수를 도왔다.'
        full=FilmTrainingView(model,True,1.0).joint_loss_grad(text,[0,2],[4,6],'affirmed')[1]
        projected=ProjectConflictingStateView(model,True,1.0).joint_loss_grad(text,[0,2],[4,6],'affirmed')[1]
        for key in model.params:
            if key not in ('embedding',) and not key.startswith(('f_','b_')):
                np.testing.assert_allclose(projected[key],full[key],atol=1e-12)

    def test_stop_state_encoder_preserves_role_gradient_and_state_head(self):
        model=HelpRoleTokenFilmModel(seed=7)
        text='민수가 지수를 도왔다.'
        role_only=FilmTrainingView(model,False).joint_loss_grad(text,[0,2],[4,6],'affirmed')[1]
        full=FilmTrainingView(model,True,1.0).joint_loss_grad(text,[0,2],[4,6],'affirmed')[1]
        stopped=StopStateEncoderView(model,True,1.0).joint_loss_grad(text,[0,2],[4,6],'affirmed')[1]
        for key in model.params:
            if key=='embedding' or key.startswith(('f_','b_')):
                np.testing.assert_allclose(stopped[key],role_only[key],atol=1e-12)
            else:
                np.testing.assert_allclose(stopped[key],full[key],atol=1e-12)
        self.assertGreater(np.linalg.norm(full['embedding']-stopped['embedding']),0)


if __name__=='__main__':unittest.main()
