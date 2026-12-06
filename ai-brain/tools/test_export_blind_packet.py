import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.export_blind_packet import export_packet


class PacketTests(unittest.TestCase):
    def test_exports_without_internal_memo(self):
        with tempfile.TemporaryDirectory() as folder:
            src, dst = Path(folder)/'source.md', Path(folder)/'send.md'
            src.write_text('# packet\n--- 전달할 내용 시작 ---\n질문 하나\n--- 전달할 내용 끝 ---\n## 내부 관리 메모\n답은 비공개\n')
            info = export_packet(src, dst)
            self.assertEqual(dst.read_text(), '질문 하나\n')
            self.assertTrue(info['internal_notes_excluded'])
            with self.assertRaises(FileExistsError):
                export_packet(src, dst)

    def test_missing_delimiter_or_leaked_memo_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            src, dst = Path(folder)/'source.md', Path(folder)/'send.md'
            for text in ('질문\n## 내부 관리 메모',
                         '--- 전달할 내용 시작 ---\n## 내부 관리 메모\n--- 전달할 내용 끝 ---'):
                src.write_text(text)
                with self.assertRaises(ValueError):
                    export_packet(src, dst)
                self.assertFalse(dst.exists())


if __name__ == '__main__':
    unittest.main()
