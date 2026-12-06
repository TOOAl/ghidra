#!/usr/bin/env python3
"""Illustrative one-sided binomial bound ONLY under independent IID sampling.

Not applicable as a confidence bound to authored or adaptively exposed cases.
"""
import math


def zero_error_upper_limit(answered,alpha=.05):
    if type(answered) is not int or answered<=0 or type(alpha) not in (int,float) or not 0<alpha<1:
        raise ValueError('positive answered count and bounded alpha required')
    return -math.expm1(math.log(alpha)/answered)


def minimum_zero_error_answers(target_rate,alpha=.05):
    if type(target_rate) not in (int,float) or not 0<target_rate<1 or type(alpha) not in (int,float) or not 0<alpha<1:
        raise ValueError('bounded target and alpha required')
    return math.ceil(math.log(alpha)/math.log1p(-target_rate))


if __name__=='__main__':
    for n in (3,7,299):
        print(f'n={n}, upper_limit_if_IID={zero_error_upper_limit(n):.4%}')
    print('answers_for_1percent_if_IID=',minimum_zero_error_answers(.01))
