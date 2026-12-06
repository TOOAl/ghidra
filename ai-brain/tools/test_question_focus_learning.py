#!/usr/bin/env python3
import unittest
import numpy as np
from run_question_focus_learning import build, arrays, QuestionFocusLearner, features


class QuestionFocusTests(unittest.TestCase):
    def test_gradient_all_groups(self):
        rows, sf, qf, y = arrays(build())
        sf, qf, y = sf[:4], qf[:4], y[:4]
        model = QuestionFocusLearner(7)
        _, grads = model.loss_grad(sf, qf, y)
        for key, value in model.params.items():
            index = (0,) * value.ndim
            old = value[index]
            value[index] = old + 1e-5
            plus = model.loss_grad(sf, qf, y)[0]
            value[index] = old - 1e-5
            minus = model.loss_grad(sf, qf, y)[0]
            value[index] = old
            self.assertAlmostEqual(grads[key][index], (plus-minus)/2e-5, places=7)

    def test_data_split_and_offsets(self):
        docs = build()
        self.assertEqual(16, sum(d['split']=='train' for d in docs))
        self.assertEqual(8, sum(d['split']=='development' for d in docs))
        for d in docs:
            self.assertEqual(4, len({q['target_sentence'] for q in d['questions']}))
            for s, (a,b) in zip(d['sentences'], d['sentence_spans']):
                self.assertEqual(s, d['text'][a:b])
        train = {s for d in docs if d['split']=='train' for s in d['sentences']}
        dev = {s for d in docs if d['split']=='development' for s in d['sentences']}
        self.assertFalse(train & dev)

    def test_sentence_permutation_equivariance(self):
        _, sf, qf, _ = arrays(build())
        model = QuestionFocusLearner(11)
        permutation = [4,2,0,3,1]
        a = model.forward(sf[:4], qf[:4])[1]
        b = model.forward(sf[:4,permutation], qf[:4])[1]
        np.testing.assert_allclose(a[:,permutation], b, rtol=1e-12, atol=1e-12)

    def test_masked_cannot_answer_all_questions_of_same_doc(self):
        _, sf, qf, y = arrays(build())
        model = QuestionFocusLearner(11)
        p = model.forward(sf[:4], np.zeros_like(qf[:4]))[1].argmax(axis=1)
        self.assertEqual(1, len(set(p.tolist())))
        self.assertLessEqual(np.mean(p==y[:4]), .25)
        np.testing.assert_array_equal(features('제출 문장'), features('제출 문장'))


if __name__ == '__main__':
    unittest.main()
