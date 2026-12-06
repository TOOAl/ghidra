import sys
import unittest
import tempfile
import threading
import json
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from launch_brain import _language_workshop_request_check,_decode_workshop_confirmation,make_handler
from brain_engine.language_workshop import LanguageWorkshop


class TrainingRequestTests(unittest.TestCase):
    def setUp(self):
        self.headers={'Origin':'https://preview.example','Host':'preview.example',
                      'Content-Type':'application/json','Content-Length':'33'}

    def test_small_same_origin_json_allowed(self):
        self.assertIsNone(_language_workshop_request_check(self.headers))
        self.assertIsNone(_language_workshop_request_check(dict(self.headers,
            **{'Content-Type':'application/json; charset=UTF-8'})))

    def test_cross_origin_or_missing_origin_rejected_before_body(self):
        for value in ('https://wrong.example','', 'null'):
            h=dict(self.headers,Origin=value)
            self.assertEqual(_language_workshop_request_check(h)[0],403)

    def test_invalid_utf8_cannot_become_valid_confirmation(self):
        with self.assertRaises(UnicodeDecodeError):
            _decode_workshop_confirmation(b'\xff{"confirm_development_only":true}')
        self.assertEqual(_decode_workshop_confirmation(b'{"confirm_development_only":true}'),
                         {'confirm_development_only':True})

    def test_http_completed_job_with_missing_or_corrupt_receipt_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/'state/language_understanding/workshop_runs/test'
            folder.mkdir(parents=True)
            workshop=LanguageWorkshop(root)
            workshop._job={'id':'test','status':'complete','output':str(folder),
                           'exit_code':0,'promotion_eligible':False,'model_installed':False}
            server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(
                SimpleNamespace(language_workshop=workshop)))
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            try:
                url=f'http://127.0.0.1:{server.server_port}/api/evo/language-workshop'
                for content,reason in ((None,'missing_artifact'),('{broken','unreadable')):
                    if content is not None:(folder/'result.json').write_text(content)
                    with urllib.request.urlopen(url,timeout=3) as response:
                        self.assertEqual(response.status,200)
                        data=json.load(response)
                    self.assertEqual((data['status'],data['receipt_status']),('failed',reason))
                    self.assertFalse(data['model_installed'])
                    self.assertNotIn('development_results',data)
            finally:
                server.shutdown();server.server_close();thread.join(timeout=3)

    def test_oversized_or_unbounded_body_rejected(self):
        for value,status in (('257',413),('1000000000',413),('missing',400),('-2',400),('0',400)):
            h=dict(self.headers,**{'Content-Length':value})
            self.assertEqual(_language_workshop_request_check(h)[0],status)
        self.assertEqual(_language_workshop_request_check(dict(self.headers,
            **{'Content-Type':'text/plain'}))[0],415)


if __name__=='__main__':unittest.main()
