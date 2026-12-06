#!/usr/bin/env python3
"""메모리 모니터링(MemoryMonitor) 단위 테스트 (P3-1).

외부 라이브러리 미사용. 순수 Python 기반 메모리 모니터링 로직을 검증한다.
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.memory_monitor import (
    MemoryMonitor,
    MemorySnapshot,
    MemoryReport,
    get_memory_monitor,
    reset_memory_monitor,
)


class MemoryMonitorTests(unittest.TestCase):
    """MemoryMonitor 클래스 테스트"""

    def setUp(self):
        reset_memory_monitor()
        self.monitor = MemoryMonitor(
            max_memory_mb=100.0,
            growth_threshold_mb_per_doc=0.1,
            sampling_interval_docs=5,
        )

    def tearDown(self):
        reset_memory_monitor()

    def test_start_stop(self):
        """모니터 시작/중지"""
        self.monitor.start()
        self.assertTrue(self.monitor._started)
        self.monitor.stop()
        self.assertFalse(self.monitor._started)

    def test_record_snapshot(self):
        """스냅샷 기록"""
        self.monitor.start()
        snapshot = self.monitor.record_snapshot(
            document_count=10,
            ekg_node_count=100,
            ekg_edge_count=200,
        )
        self.monitor.stop()
        self.assertIsInstance(snapshot, MemorySnapshot)
        self.assertEqual(snapshot.document_count, 10)
        self.assertEqual(snapshot.ekg_node_count, 100)
        self.assertEqual(snapshot.ekg_edge_count, 200)
        self.assertGreaterEqual(snapshot.current_mb, 0.0)
        self.assertGreaterEqual(snapshot.peak_mb, 0.0)

    def test_get_report_empty(self):
        """빈 모니터의 보고서"""
        report = self.monitor.get_report()
        self.assertIsInstance(report, MemoryReport)
        self.assertEqual(len(report.snapshots), 0)
        self.assertEqual(report.peak_memory_mb, 0.0)

    def test_get_report_with_snapshots(self):
        """스냅샷이 있는 보고서"""
        self.monitor.start()
        self.monitor.record_snapshot(document_count=1, ekg_node_count=10, ekg_edge_count=5)
        self.monitor.record_snapshot(document_count=2, ekg_node_count=20, ekg_edge_count=10)
        self.monitor.stop()
        report = self.monitor.get_report()
        self.assertEqual(len(report.snapshots), 2)
        self.assertGreater(report.peak_memory_mb, 0.0)

    def test_check_memory_pressure(self):
        """메모리 압력 확인"""
        self.assertFalse(self.monitor.check_memory_pressure(10.0))
        self.assertTrue(self.monitor.check_memory_pressure(200.0))  # max_memory_mb=100

    def test_singleton(self):
        """싱글톤 인스턴스"""
        m1 = get_memory_monitor()
        m2 = get_memory_monitor()
        self.assertIs(m1, m2)
        reset_memory_monitor()
        m3 = get_memory_monitor()
        self.assertIsNot(m1, m3)


class MemorySnapshotTests(unittest.TestCase):
    """MemorySnapshot 데이터 클래스 테스트"""

    def test_creation(self):
        """스냅샷 생성"""
        s = MemorySnapshot(
            timestamp=1234567890.0,
            current_mb=10.5,
            peak_mb=20.3,
            document_count=100,
            ekg_node_count=500,
            ekg_edge_count=1000,
        )
        self.assertEqual(s.current_mb, 10.5)
        self.assertEqual(s.document_count, 100)
        self.assertEqual(s.ekg_node_count, 500)
        self.assertEqual(s.ekg_edge_count, 1000)


class MemoryReportTests(unittest.TestCase):
    """MemoryReport 데이터 클래스 테스트"""

    def test_default(self):
        """기본 보고서"""
        r = MemoryReport()
        self.assertEqual(len(r.snapshots), 0)
        self.assertEqual(r.peak_memory_mb, 0.0)
        self.assertFalse(r.leak_detected)
        self.assertEqual(r.leak_warning, "")


if __name__ == '__main__':
    unittest.main()