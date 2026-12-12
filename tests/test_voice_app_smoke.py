import unittest
from pathlib import Path
import joblib
import numpy as np
from src.inference import MODELS, predict_voice, vf


class VoiceSmoke(unittest.TestCase):
    @unittest.skipUnless((MODELS/'voice_aug.joblib').exists() and Path('data').exists(),'àudio i models locals')
    def test_inference_agrees_with_training_extractor(self):
        directory = next(Path('data').rglob('PZ*_phonationA.wav')).parent
        sid = sorted(directory.glob('PZ*_phonationA.wav'))[0].stem.split('_')[0]
        paths = {task:directory/f'{sid}_{task}.wav' for task in vf.VOWEL_TASKS+vf.DDK_TASKS}
        for robust,mode in [(False,'V0'),(True,'V5')]:
            import pandas as pd
            features = pd.read_pickle('data_proc/pilot/audio_stress/V0_clean.pkl').set_index('ID')
            bundle = joblib.load(MODELS/('voice_aug.joblib' if robust else 'voice.joblib'))
            prediction = predict_voice(paths, robust=robust)
            self.assertEqual(len(prediction['quality']),8)
            self.assertEqual(prediction['model'],mode)
            expected = bundle['model'].predict_proba(features.loc[[sid],bundle['cols']].to_numpy(float))[0,1]
            np.testing.assert_allclose(prediction['current_q3_le_2_score'],expected)
