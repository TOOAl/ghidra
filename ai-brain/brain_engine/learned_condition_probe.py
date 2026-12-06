"""Tiny supervised research learners. No pretrained model or language parsing.

Hypothesis space (positive conjunctions) is hand-specified. Logistic learner uses
ordinary full-batch gradient descent; its sigmoid is NOT a calibrated confidence.
Neither learner discovers real causes or missing variables automatically.
"""
from itertools import combinations, product
from math import exp, log


def state_tuple(values, width):
    if not isinstance(values, (list, tuple)) or len(values) != width or any(type(v) is not bool for v in values):
        raise ValueError('complete Boolean feature sequence required')
    return tuple(values)


class ConjunctionLearner:
    def __init__(self, width=3):
        if type(width) is not int or not 1 <= width <= 8:
            raise ValueError('width 1..8 required')
        self.width = width
        self._space = [tuple(items) for size in range(width+1) for items in combinations(range(width),size)]
        self._examples = []

    def observe(self, values, outcome):
        values = state_tuple(values,self.width)
        if type(outcome) is not bool:
            raise ValueError('Boolean outcome required')
        self._examples.append((values,outcome))

    def candidates(self):
        return [rule for rule in self._space if all(all(state[i] for i in rule)==outcome
                                                   for state,outcome in self._examples)]

    def predict(self, values):
        values=state_tuple(values,self.width)
        outputs=sorted({all(values[i] for i in rule) for rule in self.candidates()})
        return {'possible_outcomes':outputs,
                'prediction':outputs[0] if len(outputs)==1 else None,
                'status':'model_class_inconsistent' if not outputs else 'unresolved' if len(outputs)>1 else 'agrees_within_assumed_rule_class',
                'real_cause_established':False}

    def choose_query(self, allowed_states):
        candidates=self.candidates()
        scored=[]
        seen={state for state,_ in self._examples}
        for values in allowed_states:
            state=state_tuple(values,self.width)
            if state in seen:
                continue
            yes=sum(all(state[i] for i in rule) for rule in candidates)
            no=len(candidates)-yes
            if yes and no:
                scored.append((max(yes,no),state))
        return min(scored)[1] if scored else None

    def backward(self, outcome):
        if type(outcome) is not bool:
            raise ValueError('Boolean outcome required')
        return [{'required_feature_indices':list(rule), 'conditions':list(state)}
                for rule in self.candidates()
                for state in product((False,True),repeat=self.width)
                if all(state[i] for i in rule)==outcome]


class TinyLogisticLearner:
    def __init__(self, width=3):
        if type(width) is not int or not 1 <= width <= 8:
            raise ValueError('width 1..8 required')
        self.width=width
        self.weights=[0.0]*width
        self.bias=0.0

    def score(self, values):
        values=state_tuple(values,self.width)
        z=self.bias+sum(w*x for w,x in zip(self.weights,values))
        return 1/(1+exp(-max(-60.0,min(60.0,z))))

    def fit(self, examples, *, steps=1200, rate=0.4):
        if not examples or type(steps) is not int or steps<1 or not 0<rate<=1:
            raise ValueError('nonempty data, positive steps and rate <=1 required')
        checked=[]
        for values,outcome in examples:
            if type(outcome) is not bool:
                raise ValueError('Boolean outcome required')
            checked.append((state_tuple(values,self.width),outcome))
        start=self.loss(checked)
        for _ in range(steps):
            grad=[0.0]*self.width
            bias_grad=0.0
            for values,y in checked:
                error=self.score(values)-float(y)
                bias_grad+=error
                for i,x in enumerate(values):
                    grad[i]+=error*x
            for i in range(self.width):
                self.weights[i]-=rate*grad[i]/len(checked)
            self.bias-=rate*bias_grad/len(checked)
        return {'initial_training_loss':start,'final_training_loss':self.loss(checked),
                'steps':steps,'rate':rate,'weights':list(self.weights),'bias':self.bias}

    def loss(self, examples):
        return -sum(float(y)*log(max(self.score(x),1e-15))+(1-float(y))*log(max(1-self.score(x),1e-15))
                    for x,y in examples)/len(examples)
