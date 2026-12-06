"""MeanQ+FiLM with a learned task token for each canonical role prompt.

This is a narrow experiment, not a general Korean question interpreter. The
role token is selected only when the question exactly matches one of the two
configured canonical prompts; paraphrases receive no role token.
"""
import numpy as np
from .help_meanq_film_model import HelpMeanQFilmModel


class HelpRoleTokenFilmModel(HelpMeanQFilmModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.params['role_context'] = np.random.default_rng(self.initial_seed + 1999).normal(
            0.0, 0.1, (2, 2 * self.hidden))

    def _role_context_index(self, question):
        if question == self.helper_question:
            return 0
        if question == self.recipient_question:
            return 1
        return None

    def predict_components(self, text):
        result = super().predict_components(text)
        result['architecture'] = 'role_token_meanq_film'
        return result

    def snapshot_config(self):
        cfg = super().snapshot_config()
        cfg['architecture'] = 'role_token_meanq_film'
        return cfg
