import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.io import wavfile

from src.audio_quality import inspect_wav, match_source_band
from src.inference import predict_voice, vf


class AudioChecks(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.wav = Path(folder.name)/'test.wav'

    def test_silence_or_dc(self):
        for v in [0.,.2,np.nan]:
            wavfile.write(self.wav,8000,np.full(8000,v,dtype='f'))
            with self.assertRaises(ValueError):
                inspect_wav(self.wav)

    def test_warnings(self):
        tone = np.sin(np.arange(16000)*np.pi/8)
        wavfile.write(self.wav,16000,(.0005*tone).astype('f'))
        self.assertIn('low_level',inspect_wav(self.wav)['warnings'])
        wavfile.write(self.wav,16000,np.sign(tone).astype('f'))
        self.assertIn('clipped',inspect_wav(self.wav)['warnings'])

    def test_bandwidth(self):
        t = np.arange(16000)/16000
        high = np.sin(2*np.pi*6000*t)
        low = np.sin(2*np.pi*250*t)
        np.testing.assert_array_equal(match_source_band(low,8000),low)
        self.assertLess(match_source_band(high,48000).std(),.01)
        self.assertGreater(match_source_band(low,48000).std(),.68)

    def test_same_file(self):
        with self.assertRaises(ValueError):
            predict_voice({task:self.wav for task in vf.VOWEL_TASKS+vf.DDK_TASKS},robust=True)
