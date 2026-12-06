import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.language_workshop_contrastive import RoleContrastView


class ViewTests(unittest.TestCase):
    def test_relative_loss_gradient_and_equal_roles(self):
        class Fake:
            helper_question='H';recipient_question='R'
            params={'w':np.array([1.])}
            def loss_grad(self,text,question,span):
                n={('H',(0,1)):1.,('H',(2,3)):3.,
                   ('R',(2,3)):2.,('R',(0,1)):4.}[(question,tuple(span))]
                return n,{'w':np.array([n])}
            def state_loss_grad(self,text,state):return 5.,{'w':np.array([5.])}
        view=RoleContrastView(Fake())
        loss,grad=view.joint_loss_grad('x',[0,1],[2,3],'affirmed')
        self.assertAlmostEqual(loss,1.5+1.5-.5)
        self.assertAlmostEqual(grad['w'][0],loss)
        same_loss,same_grad=view.joint_loss_grad('x',[0,1],[0,1],'affirmed')
        self.assertAlmostEqual(same_loss,2.5+1.5)
        self.assertAlmostEqual(same_grad['w'][0],same_loss)

if __name__=='__main__':unittest.main()
