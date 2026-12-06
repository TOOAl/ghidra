import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from brain_engine.language_situation_student import SituationSlotStudent
from run_language_situation_student_dev import training_rows


class SituationStudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=SituationSlotStudent()
        cls.model.fit(training_rows())

    def test_same_utterance_different_speaker_and_listener_slot(self):
        text='내가 친구를 도왔다.'
        def situation(speaker,listener):
            return [{'variable':'speaker','value':speaker,'source':'author_case_design'},
                    {'variable':'listener','value':listener,'source':'author_case_design'},
                    {'variable':'utterance_attribution','value':'direct','source':'author_case_design'}]
        left=self.model.predict(text,situation('민서','지훈'))
        right=self.model.predict(text,situation('지훈','민서'))
        self.assertEqual((left['status'],left['slot'],left['referent']),('answered','speaker','민서'))
        self.assertEqual((right['status'],right['slot'],right['referent']),('answered','speaker','지훈'))
        self.assertEqual(left['state'],right['state'])
        other=self.model.predict('네가 동료를 도왔다.',situation('민서','지훈'))
        self.assertEqual((other['slot'],other['referent']),('listener','지훈'))
        self.assertIsNone(other['actual_help_occurred'])

    def test_conflicting_or_unsupported_context_never_invents_referent(self):
        claims=[{'variable':'speaker','value':'민서','source':'a'},
                {'variable':'speaker','value':'지훈','source':'b'}]
        self.assertEqual(self.model.predict('내가 친구를 도왔다.',claims)['status'],'held')
        self.assertEqual(self.model.predict('내가 친구를 도왔다.',[])['status'],'held')
        reported=[{'variable':'speaker','value':'민서','source':'reporter'},
                  {'variable':'utterance_attribution','value':'quoted','source':'reporter'}]
        quoted=self.model.predict('내가 친구를 도왔다.',reported)
        self.assertEqual((quoted['status'],quoted['referent']),('held',None))
        missing=[{'variable':'speaker','value':'민서','source':'reporter'}]
        self.assertEqual(self.model.predict('내가 친구를 도왔다.',missing)['status'],'held')
        conflict=[{'variable':'speaker','value':'민서','source':'reporter'},
                  {'variable':'utterance_attribution','value':'direct','source':'a'},
                  {'variable':'utterance_attribution','value':'quoted','source':'b'}]
        self.assertEqual(self.model.predict('내가 친구를 도왔다.',conflict)['status'],'held')
        source=[{'variable':'speaker','value':'민서','source':'a'}]
        for utterance in ('그가 친구를 도왔다.','아무도 친구를 돕지 않았다.',
                          '비가 그치면 내가 친구를 돕겠다.',
                          '내가 아니라 친구를 도왔다.'):
            self.assertEqual(self.model.predict(utterance,source)['status'],'held')
        self.assertEqual(SituationSlotStudent().predict('내가 친구를 도왔다.',source)['status'],'held')

    def test_checkpoint_replays_and_does_not_overwrite(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'student.npz'
            self.model.save_development(path)
            loaded=SituationSlotStudent.load_development(path)
            claims=[{'variable':'speaker','value':'민서','source':'author_case_design'},
                    {'variable':'utterance_attribution','value':'direct','source':'author_case_design'}]
            for text in ('내가 친구를 도왔다.','그가 친구를 도왔다.'):
                self.assertEqual(self.model.predict(text,claims),loaded.predict(text,claims))
            with self.assertRaises(FileExistsError):self.model.save_development(path)

    def test_bad_setup_rejected(self):
        with self.assertRaises(ValueError):SituationSlotStudent(size=True)
        with self.assertRaises(ValueError):SituationSlotStudent().fit([],updates=400)

if __name__=='__main__':unittest.main()
