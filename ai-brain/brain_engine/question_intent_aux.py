"""Training-only intent supervision; inference remains raw question+sentences."""
import numpy as np
from brain_engine.question_focus_learner import QuestionFocusLearner


class IntentAuxLearner(QuestionFocusLearner):
    def __init__(self, seed):
        super().__init__(seed)
        rng = np.random.default_rng(seed + 45000)
        self.params['intent'] = rng.normal(0, .1, (64, 4))
        self.params['intent_bias'] = np.zeros(4)

    def intent_logp(self, questions):
        logits = (questions @ self.params['question']) @ self.params['intent'] + self.params['intent_bias']
        shifted = logits - logits.max(axis=1, keepdims=True)
        return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))

    def combined_grad(self, sentences, questions, targets, kinds, coefficient):
        main_loss, grads = super().loss_grad(sentences, questions, targets)
        logp = self.intent_logp(questions)
        aux_loss = float(-logp[np.arange(len(kinds)), kinds].mean())
        delta = np.exp(logp)
        delta[np.arange(len(kinds)), kinds] -= 1
        delta *= coefficient / len(kinds)
        projection = questions @ self.params['question']
        grads['intent'] = projection.T @ delta
        grads['intent_bias'] = delta.sum(axis=0)
        grads['question'] += questions.T @ (delta @ self.params['intent'].T)
        return main_loss + coefficient * aux_loss, grads, {'main': main_loss, 'intent': aux_loss}
