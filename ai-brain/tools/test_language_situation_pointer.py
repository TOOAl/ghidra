import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from brain_engine.language_situation_student import SituationSlotStudent
from brain_engine.language_situation_pointer import TokenEvidenceStudent
from run_language_situation_student_dev import training_rows
from run_language_situation_pointer_dev import score


class PointerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=SituationSlotStudent();cls.source.fit(training_rows())
        cls.model=TokenEvidenceStudent(cls.source);cls.model.fit(training_rows())
    @staticmethod
    def claims(kind='direct'):
        return [{'variable':'speaker','value':'하린','source':'author_case_design'},
                {'variable':'listener','value':'준호','source':'author_case_design'},
                {'variable':'utterance_attribution','value':kind,'source':'author_case_design'}]

    def test_moved_evidence_and_unsupported_both_reported(self):
        self.assertEqual(self.model.predict('어제 네가 동생을 돕지 않았다.',self.claims())['referent'],'준호')
        for utterance in ('내가 아니라 네가 동생을 도왔다.',
                          '내가 동생을 도왔고 네가 선배를 도왔다.',
                          '그가 동생을 도왔다.'):
            self.assertEqual(self.model.predict(utterance,self.claims())['status'],'held')
        self.assertEqual(self.model.predict('내가 동생을 도왔다.',self.claims('quoted'))['status'],'held')
        no_speaker=[c for c in self.claims() if c['variable']!='speaker']
        self.assertEqual(self.model.predict('내가 동생을 도왔다.',no_speaker)['status'],'held')

    def test_snapshot_replay_and_exclusive_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'pointer.npz'
            self.model.save_development(path)
            restored=TokenEvidenceStudent.load_development(path,self.source)
            for text in ('어제 내가 동생을 도왔다.','내가 아니라 네가 동생을 도왔다.'):
                self.assertEqual(self.model.predict(text,self.claims()),restored.predict(text,self.claims()))
            with self.assertRaises(FileExistsError):self.model.save_development(path)

    def test_answerability_not_hidden_by_zero_error(self):
        suite=Path(__file__).resolve().parents[1]/'evaluation/language_situation_pointer_dev_v1.json'
        cases=json.loads(suite.read_text())['cases']
        result=score(cases,self.model.predict)
        self.assertEqual((result['total'],result['answered'],result['held'],
                          result['wrong_given_answered'],result['answerable_but_held']),
                         (9,4,5,0,1))
        self.assertEqual(result['unsupported_assertions'],0)
        self.assertEqual(result['world_event_assertions'],0)

if __name__=='__main__':unittest.main()
