"""Development-only role contrast; no runtime model installation."""
import numpy as np


class RoleContrastView:
    def __init__(self, model, state_weight=0.3, contrast_weight=0.25):
        self.model=model
        self.params=model.params
        self.state_weight=state_weight
        self.contrast_weight=contrast_weight

    def predict_components(self, text):
        return self.model.predict_components(text)

    def joint_loss_grad(self, text, helper, recipient, state):
        model=self.model
        hl,hg=model.loss_grad(text,model.helper_question,helper)
        rl,rg=model.loss_grad(text,model.recipient_question,recipient)
        sl,sg=model.state_loss_grad(text,state)
        loss=.5*(hl+rl)+self.state_weight*sl
        grads={k:.5*(hg[k]+rg[k])+self.state_weight*sg[k] for k in self.params}
        if helper!=recipient:
            wrong_h,wrong_hg=model.loss_grad(text,model.helper_question,recipient)
            wrong_r,wrong_rg=model.loss_grad(text,model.recipient_question,helper)
            loss+=.5*self.contrast_weight*((hl-wrong_h)+(rl-wrong_r))
            for k in grads:
                grads[k]+=.5*self.contrast_weight*(hg[k]-wrong_hg[k]+rg[k]-wrong_rg[k])
        if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in grads.values()):
            raise FloatingPointError('nonfinite contrast loss or gradient')
        return loss,grads
