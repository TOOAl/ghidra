"""Reproduce the authored development student without requiring ignored NPZ in CI."""
import hashlib
import numpy as np
from run_language_situation_student_dev import training_rows
from run_language_situation_pointer_dev import SOURCE_SHA
from brain_engine.language_situation_student import SituationSlotStudent


def reproduce_source(root):
    student=SituationSlotStudent()
    student.fit(training_rows())
    snapshot=root/'state/language_understanding/principle_trials/context_student_seed7_v3/student.npz'
    if snapshot.exists():
        if hashlib.sha256(snapshot.read_bytes()).hexdigest()!=SOURCE_SHA:
            raise ValueError('local source snapshot differs from predeclared SHA')
        saved=SituationSlotStudent.load_development(snapshot)
        for key in ('state_w','state_b','role_w','role_b'):
            if not np.array_equal(getattr(saved,key),getattr(student,key)):
                raise ValueError('reproduced source differs from snapshot: '+key)
        if (saved.supported_mentions!=student.supported_mentions or
                saved.supported_endings!=student.supported_endings or saved.updates!=student.updates):
            raise ValueError('reproduced source metadata differs')
    return student
