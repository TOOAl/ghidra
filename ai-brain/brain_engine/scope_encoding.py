"""Alternative syntax coordinates only; no grammar outputs used or computed."""
import numpy as np
from brain_engine.compositional_student import encode, VOCAB


def tree_tokens(query):
    slots = ['PAD'] * 7

    def visit(tree, index):
        if index >= len(slots):
            raise ValueError('tree exceeds declared slot capacity')
        if not isinstance(tree, (list, tuple)) or not tree:
            raise ValueError('invalid syntax tree')
        tag = tree[0]
        if tag == 'atom' and len(tree) == 2 and tree[1] in ('a', 'b'):
            slots[index] = tree[1]
        elif tag == 'repeat' and len(tree) == 2:
            slots[index] = tag
            visit(tree[1], 2 * index + 1)
        elif tag == 'pair' and len(tree) == 3:
            slots[index] = tag
            visit(tree[1], 2 * index + 1)
            visit(tree[2], 2 * index + 2)
        else:
            raise ValueError('invalid syntax tree')
    visit(query, 0)
    return slots


def decode_tree_tokens(slots):
    if len(slots) != 7:
        raise ValueError('seven syntax slots required')
    used = set()

    def visit(i):
        if i >= 7 or slots[i] == 'PAD':
            raise ValueError('missing syntax node')
        used.add(i)
        tag = slots[i]
        if tag in ('a', 'b'):
            return ['atom', tag]
        if tag == 'repeat':
            return ['repeat', visit(2 * i + 1)]
        if tag == 'pair':
            return ['pair', visit(2 * i + 1), visit(2 * i + 2)]
        raise ValueError('unknown syntax tag')
    tree = visit(0)
    if any(v != 'PAD' for i, v in enumerate(slots) if i not in used):
        raise ValueError('orphan syntax node')
    return tree


def decode_prefix_tokens(slots):
    words = list(slots)
    index = 0

    def visit():
        nonlocal index
        if index >= len(words):
            raise ValueError('incomplete prefix')
        tag = words[index]
        index += 1
        if tag in ('a', 'b'):
            return ['atom', tag]
        if tag == 'repeat':
            return ['repeat', visit()]
        if tag == 'pair':
            return ['pair', visit(), visit()]
        raise ValueError('unknown prefix tag')
    tree = visit()
    if any(x != 'PAD' for x in words[index:]):
        raise ValueError('trailing prefix nodes')
    return tree


def encode_scope(support_outputs, query, arm):
    x = encode(support_outputs, query)
    if arm == 'prefix_slots':
        return x
    if arm != 'tree_slots':
        raise ValueError('unknown encoding')
    x[144:] = np.eye(5)[[VOCAB[x] for x in tree_tokens(query)]].ravel()
    return x
