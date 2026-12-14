#!/usr/bin/env python3
"""Host observation fixtures; OS APIs are mocked except the optional real probe.

Node evaluates only the telemetry helper/render block against a minimal DOM stub,
not the complete browser application. No runtime or model inference is tested.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine import host_probe as host  # noqa: E402


class HostObservationTests(unittest.TestCase):
    def linux(self, text):
        with patch.object(host.platform, 'system', return_value='Linux'), \
             patch.object(Path, 'exists', return_value=True), \
             patch.object(Path, 'read_text', return_value=text):
            return host._detect_memory_gb()

    def test_unsupported_has_no_fabricated_memory(self):
        with patch.object(host.platform, 'system', return_value='FixtureOS'):
            r = host._detect_memory_gb()
        self.assertEqual('unsupported', r['status'])
        self.assertIsNone(r['total_gb'])
        self.assertIsNone(r['available_gb'])

    def test_linux_valid_observation(self):
        r = self.linux('MemTotal: 4194304 kB\nMemAvailable: 2097152 kB\n')
        self.assertEqual('measured', r['status'])
        self.assertEqual(4, r['total_gb'])
        self.assertEqual(2, r['available_gb'])
        self.assertFalse(r['runtime_verified'])

    def test_cgroup_headroom_caps_host_memory_for_model_selection(self):
        observed = host._validated_memory(8 * 1024**3, 6 * 1024**3, 'proc_meminfo')
        with patch.object(host, '_cgroup_memory_observation', return_value={
                'memory_limit_bytes': 4 * 1024**3,
                'memory_headroom_bytes': 1 * 1024**3,
                'source': 'cgroup_v2'}):
            result = host._apply_linux_cgroup_memory(observed)
        self.assertEqual(4, result['total_gb'])
        self.assertEqual(1, result['available_gb'])
        self.assertEqual('proc_meminfo_and_cgroup_limit', result['availability_basis'])
        self.assertFalse(result['runtime_verified'])

    def test_cgroup_limit_without_usage_makes_ram_unknown(self):
        observed = host._validated_memory(8 * 1024**3, 6 * 1024**3, 'proc_meminfo')
        with patch.object(host, '_cgroup_memory_observation', return_value={
                'memory_limit_bytes': 4 * 1024**3,
                'memory_headroom_bytes': None,
                'source': 'cgroup_v2'}):
            result = host._apply_linux_cgroup_memory(observed)
        self.assertEqual('unknown', result['status'])
        self.assertIsNone(result['available_gb'])

    def test_cgroup_reader_uses_tightest_visible_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'cgroup'
            child = root / 'nested'
            child.mkdir(parents=True)
            (root / 'memory.max').write_text('1000')
            (root / 'memory.current').write_text('400')
            (child / 'memory.max').write_text('800')
            (child / 'memory.current').write_text('700')
            membership = Path(tmp) / 'membership'
            membership.write_text('0::/nested')
            result = host._cgroup_memory_observation(root, membership)
        self.assertEqual(800, result['memory_limit_bytes'])
        self.assertEqual(100, result['memory_headroom_bytes'])
        self.assertEqual('cgroup_v2', result['source'])

    def test_zero_available_is_not_missing(self):
        r = self.linux('MemTotal: 4194304 kB\nMemAvailable: 0 kB\n')
        self.assertEqual('measured', r['status'])
        self.assertEqual(0, r['available_bytes'])

    def test_memfree_not_substituted(self):
        r = self.linux('MemTotal: 4194304 kB\nMemFree: 1000 kB\n')
        self.assertEqual('unknown', r['status'])
        self.assertIsNone(r['available_gb'])

    def test_invalid_values_not_measured(self):
        r = self.linux('MemTotal: 100 kB\nMemAvailable: 200 kB\n')
        self.assertEqual('error', r['status'])
        self.assertIsNone(r['available_gb'])

    def test_unknown_units_not_assumed(self):
        self.assertEqual('unknown', self.linux('MemTotal: 100 MB\nMemAvailable: 20 MB\n')['status'])

    def test_missing_proc_file(self):
        with patch.object(host.platform, 'system', return_value='Linux'), \
             patch.object(Path, 'exists', return_value=False):
            self.assertEqual('unknown', host._detect_memory_gb()['status'])

    def test_read_error_not_default(self):
        with patch.object(host.platform, 'system', return_value='Linux'), \
             patch.object(Path, 'exists', return_value=True), \
             patch.object(Path, 'read_text', side_effect=PermissionError('fixture')):
            r = host._detect_memory_gb()
        self.assertEqual('error', r['status'])
        self.assertEqual('PermissionError', r['reason'])
        self.assertIsNone(r['total_gb'])

    def test_darwin_counts_free_and_reclaimable_pages(self):
        vm_stat = (
            b'Mach Virtual Memory Statistics: (page size of 16384 bytes)\n'
            b'Pages free: 100.\n'
            b'Pages inactive: 300.\n'
            b'Pages speculative: 50.\n'
        )
        with patch.object(host.platform, 'system', return_value='Darwin'), \
             patch.object(host.subprocess, 'check_output', side_effect=[b'4294967296\n', vm_stat]):
            result = host._detect_memory_gb()
        self.assertEqual((100 + 300 + 50) * 16384, result['available_bytes'])
        self.assertEqual('sysctl_vm_stat_free_inactive_speculative_pages', result['availability_basis'])
        self.assertIn('reclaimable-page estimate', result['limitation'])
        self.assertFalse(result['runtime_verified'])

    def test_darwin_sysctl_page_counts_fallback(self):
        page_counts = {
            'hw.pagesize': 16384,
            'vm.page_free_count': 100,
            'vm.page_inactive_count': 300,
            'vm.page_speculative_count': 50,
        }
        with patch.object(host.platform, 'system', return_value='Darwin'), \
             patch.object(host.subprocess, 'check_output', side_effect=[b'4294967296', b'new vm_stat layout']), \
             patch.object(host, '_darwin_sysctl_integer', side_effect=page_counts.get):
            result = host._detect_memory_gb()
        self.assertEqual('measured', result['status'])
        self.assertEqual((100 + 300 + 50) * 16384, result['available_bytes'])
        self.assertEqual('sysctl_vm_page_counts', result['availability_basis'])

    def test_darwin_missing_inactive_pages_is_unknown(self):
        vm_stat = (
            b'Mach Virtual Memory Statistics: (page size of 16384 bytes)\n'
            b'Pages free: 100.\n'
        )
        with patch.object(host.platform, 'system', return_value='Darwin'), \
             patch.object(host.subprocess, 'check_output', side_effect=[b'4294967296\n', vm_stat]), \
             patch.object(host, '_darwin_sysctl_integer', return_value=None):
            result = host._detect_memory_gb()
        self.assertEqual('unknown', result['status'])
        self.assertIsNone(result['available_bytes'])

    def test_darwin_unknown_page_size_not_assumed(self):
        with patch.object(host.platform, 'system', return_value='Darwin'), \
             patch.object(host.subprocess, 'check_output', side_effect=[b'4294967296', b'Pages free: 100.\nPages inactive: 200.']), \
             patch.object(host, '_darwin_sysctl_integer', return_value=None):
            self.assertEqual('unknown', host._detect_memory_gb()['status'])

    def test_windows_api_failure_checked(self):
        fake = types.SimpleNamespace(kernel32=types.SimpleNamespace(GlobalMemoryStatusEx=lambda p: 0))
        with patch.object(host.platform, 'system', return_value='Windows'), \
             patch.object(host.ctypes, 'windll', fake, create=True):
            r = host._detect_memory_gb()
        self.assertEqual('error', r['status'])
        self.assertEqual('api_returned_failure', r['reason'])

    def test_windows_mock_success(self):
        def api(pointer):
            pointer._obj.ullTotalPhys = 4294967296
            pointer._obj.ullAvailPhys = 0
            return 1
        fake = types.SimpleNamespace(kernel32=types.SimpleNamespace(GlobalMemoryStatusEx=api))
        with patch.object(host.platform, 'system', return_value='Windows'), \
             patch.object(host.ctypes, 'windll', fake, create=True):
            r = host._detect_memory_gb()
        self.assertEqual('measured', r['status'])
        self.assertEqual(0, r['available_gb'])

    def test_environment_unknown_suppresses_score(self):
        r = host._evaluate_environment(None, None, 4, 10, 'cpu')
        self.assertEqual('unknown', r['grade'])
        self.assertIsNone(r['score'])
        self.assertIsNone(r['ram_free_pct'])

    def test_full_probe_unknown_avoids_blueprint_fit_claim(self):
        with patch.object(host.platform, 'system', return_value='FixtureOS'), \
             patch.object(host, '_detect_cpu_name', return_value='Fixture CPU'), \
             patch.object(host, '_detect_accelerator', return_value={'type': 'CPU candidate', 'mode': 'cpu'}):
            r = host.probe_host(ROOT)
        self.assertIsNone(r['ram_available_gb'])
        self.assertEqual('unknown', r['environment']['grade'])
        self.assertTrue(all(b['fit'] == 'unknown' for b in r['blueprints']))
        json.dumps(r, allow_nan=False)

    def test_disk_error_is_unknown_not_zero(self):
        memory = host._validated_memory(4294967296, 2147483648, 'fixture')
        with patch.object(host, '_detect_memory_gb', return_value=memory), \
             patch.object(host, '_detect_cpu_name', return_value='Fixture CPU'), \
             patch.object(host, '_detect_accelerator', return_value={'type': 'CPU', 'mode': 'cpu'}), \
             patch.object(host.shutil, 'disk_usage', side_effect=OSError('fixture')):
            r = host.probe_host(ROOT)
        self.assertIsNone(r['drive_free_gb'])
        self.assertIsNone(r['environment']['score'])

    def test_measured_environment_not_runtime_guarantee(self):
        r = host._evaluate_environment(4, 0, 2, 10, 'cpu')
        self.assertEqual(0, r['ram_free_pct'])
        self.assertFalse(r['runtime_verified'])
        self.assertNotIn('무제한', r['max_custom_tier'])

    def test_initial_html_telemetry_not_fake_measurement(self):
        html = (ROOT / 'web/index.html').read_text()
        self.assertIn('id="envRamText">미확인', html)
        self.assertNotIn('3.55 / 3.84 GB', html)
        self.assertIn('id="envBadge">환경 정보 미확인', html)

    @unittest.skipUnless(shutil.which('node'), 'Node required for DOM stub test')
    def test_both_ui_consumers_unknown_and_zero(self):
        for name in ('app.js', 'ui-v3.js'):
            text = (ROOT / 'web' / name).read_text()
            helper = text.split('// BEGIN ENVIRONMENT VIEW CONTRACT\n')[1].split('// END ENVIRONMENT VIEW CONTRACT')[0]
            block = text.split('  // Environment Telemetry Cockpit\n')[1].split('  // KPI Dock')[0]
            script = r'''
const assert = require('assert');
const code = JSON.parse(process.argv[1]);
const render = new Function('host', 'document', code);
function draw(host) {
  const nodes = {};
  const document = {getElementById(id) {
    return nodes[id] || (nodes[id] = {style:{},setAttribute(k,v){this[k]=v;}});
  }};
  render(host, document);
  return nodes;
}
let n = draw({memory:{status:'unknown'},environment:{}});
assert.equal(n.envRamText.textContent, '미확인');
assert.equal(n.envBadge.textContent, '환경 정보 미확인');
assert.equal(n.envRamBar.style.width, '0%');
assert.ok(n.envRamBar['aria-label'].includes('미확인'));
n = draw({memory:{status:'measured'},ram_total_gb:4,ram_available_gb:0,
          environment:{score:0,grade:'tight'}});
assert.equal(n.envRamText.textContent,'0 / 4 GiB');
assert.equal(n.envRamBar.style.width,'0%');
assert.ok(n.envBadge.textContent.includes('0점'));
assert.ok(!n.envBadge.textContent.includes('80'));
n = draw({ram_total_gb:4,ram_available_gb:2,environment:{score:80}});
assert.equal(n.envRamText.textContent,'미확인'); // no observation provenance
'''
            with self.subTest(file=name):
                subprocess.run(['node', '-e', script, json.dumps(helper + '\n' + block)], check=True,
                               capture_output=True, text=True, timeout=10)


if __name__ == '__main__':
    unittest.main()
