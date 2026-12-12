"""Check-in setmanal i banc de veu de l'app (webapp/server.py). Escriuen en una carpeta temporal, mai a data_proc/."""
import io
import struct
import tempfile
import unittest
from pathlib import Path


def wav(n=800, sr=8000):
    data = struct.pack('<%dh' % n, *([0] * n))
    head = b'RIFF' + struct.pack('<I', 36 + len(data)) + b'WAVEfmt ' + struct.pack('<IHHIIHH', 16, 1, 1, sr, sr * 2, 2, 16)
    return head + b'data' + struct.pack('<I', len(data)) + data


class ExtraEndpoints(unittest.TestCase):
    def setUp(self):
        try:
            from fastapi.testclient import TestClient
            from webapp import server
        except ImportError as exc:
            self.skipTest(str(exc))
        self.tmp = tempfile.TemporaryDirectory()
        self.server = server
        self.old = server.CHECKIN, server.BANK, server.NOTES
        server.CHECKIN, server.BANK, server.NOTES = (Path(self.tmp.name) / k for k in ('checkin', 'bank', 'notes'))
        self.client = TestClient(server.app)
        self.answers = {k: 4 for k in server.ITEMS}

    def tearDown(self):
        self.server.CHECKIN, self.server.BANK, self.server.NOTES = self.old
        self.tmp.cleanup()

    def test_checkin_roundtrip_and_review(self):
        r = self.client.post('/api/checkin', json={'patient': 'zz_test', 'answers': {**self.answers, 'q3': 3}, 'weight_kg': 70.5,
                                                   'alarms': {'ennuegar': True}, 'message': 'hola'})
        self.assertEqual(r.status_code, 200, r.text)
        e = r.json()
        self.assertEqual(e['alarms'], {'ennuegar': True, 'cap_son': False, 'febre': False})
        hist = self.client.get('/api/checkin/zz_test').json()
        self.assertEqual([h['id'] for h in hist], [e['id']])
        self.assertFalse(hist[0]['reviewed'])
        self.client.post('/api/checkin/review', json={'patient': 'zz_test', 'id': e['id']})
        self.assertTrue(self.client.get('/api/checkin/zz_test').json()[0]['reviewed'])

    def test_voice_rejects_identical_recordings(self):
        # Vuit còpies del mateix fitxer: es rebutgen abans d'analitzar-les i no es guarda res.
        old = self.server.STORE
        self.server.STORE = Path(self.tmp.name) / 'voice'
        try:
            tasks = ['phonationA', 'phonationE', 'phonationI', 'phonationO', 'phonationU', 'rhythmPA', 'rhythmTA', 'rhythmKA']
            files = {t: (f'{t}.wav', io.BytesIO(wav()), 'audio/wav') for t in tasks}
            r = self.client.post('/api/voice', data={'patient': 'zz_test'}, files=files)
            self.assertEqual(r.status_code, 422, r.text)
            self.assertIn('idèntiques', r.json()['detail'])
            self.assertFalse(self.server.STORE.exists())
        finally:
            self.server.STORE = old

    def test_checkin_rejects_bad_input(self):
        bad = [{'patient': '../x', 'answers': self.answers},
               {'patient': 'zz_test', 'answers': {**self.answers, 'q1': 5}},
               {'patient': 'zz_test', 'answers': {k: v for k, v in self.answers.items() if k != 'r3'}},
               {'patient': 'zz_test', 'answers': self.answers, 'weight_kg': 900}]
        for body in bad:
            self.assertEqual(self.client.post('/api/checkin', json=body).status_code, 400, body)
        self.assertEqual(self.client.get('/api/checkin/zz_test').json(), [])

    def test_voicebank_saves_replaces_and_serves(self):
        def add(phrase, data=None):
            return self.client.post('/api/voicebank', data={'patient': 'zz_test', 'phrase': phrase},
                                    files={'audio': ('f.wav', io.BytesIO(data or wav()), 'audio/wav')})
        a = add('Gràcies').json()
        add('T\'estimo')
        b = add('Gràcies').json()  # tornar a gravar la mateixa frase la substitueix
        lst = self.client.get('/api/voicebank/zz_test').json()
        self.assertEqual(sorted(x['phrase'] for x in lst), ['Gràcies', 'T\'estimo'])
        self.assertNotEqual(a['id'], b['id'])
        r = self.client.get(f"/api/voicebank/zz_test/{b['id']}")
        self.assertEqual((r.status_code, r.content[:4]), (200, b'RIFF'))
        self.assertEqual(add('x', b'not a wav').status_code, 400)
        self.assertEqual(self.client.get('/api/voicebank/zz_test/..%2Fx').status_code, 404)

    def test_notes_topics_and_plan(self):
        self.assertEqual(self.client.get('/api/notes/topics/zz_test').json()['items'], [])
        r = self.client.post('/api/notes/topics/zz_test', json={'items': ['Vull parlar de la sonda', '  ']})
        self.assertEqual(r.json()['items'], ['Vull parlar de la sonda'])
        self.client.post('/api/notes/plan/zz_test', json={'items': ['Revisarem com t’empasses']})
        self.assertEqual(self.client.get('/api/notes/plan/zz_test').json()['items'], ['Revisarem com t’empasses'])
        self.assertEqual(self.client.get('/api/notes/altres/zz_test').status_code, 400)
        self.assertEqual(self.client.post('/api/notes/plan/zz_test', json={'items': 'no'}).status_code, 400)

    def test_caregiver_and_voice_note(self):
        e = self.client.post('/api/checkin', json={'patient': 'zz_test', 'answers': self.answers, 'by': 'caregiver'}).json()
        self.assertEqual((e['by'], e['voice_note']), ('caregiver', False))
        r = self.client.post('/api/checkin/voicenote', data={'patient': 'zz_test', 'id': e['id']},
                             files={'audio': ('n.wav', io.BytesIO(wav()), 'audio/wav')})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(self.client.get('/api/checkin/zz_test').json()[0]['voice_note'])
        self.assertEqual(self.client.get(f"/api/checkin/voicenote/zz_test/{e['id']}").content[:4], b'RIFF')
        bad = self.client.post('/api/checkin/voicenote', data={'patient': 'zz_test', 'id': 'no-existeix'},
                               files={'audio': ('n.wav', io.BytesIO(wav()), 'audio/wav')})
        self.assertEqual(bad.status_code, 404)

    def test_pin_gate(self):
        old = self.server.PIN
        self.server.PIN = '4321'
        try:
            self.assertEqual(self.client.get('/api/health').json()['pin'], True)
            self.assertEqual(self.client.get('/api/checkin/zz_test').status_code, 401)
            self.assertEqual(self.client.get('/api/checkin/zz_test', headers={'X-Ale-Pin': '0000'}).status_code, 401)
            self.assertEqual(self.client.get('/api/checkin/zz_test', headers={'X-Ale-Pin': '4321'}).status_code, 200)
            self.assertEqual(self.client.get('/api/checkin/zz_test?pin=4321').status_code, 200)
            self.assertEqual(self.client.get('/').status_code, 200)  # la pàgina és pública: no conté dades
        finally:
            self.server.PIN = old


if __name__ == '__main__':
    unittest.main()
