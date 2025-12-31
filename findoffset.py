import wave
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
import audalign as ad
from matplotlib.colors import LogNorm

file1 = 'perfectsteps.wav'
file2 = '5mm.wav'

correlation_rec = ad.CorrelationRecognizer()
cor_spec_rec = ad.CorrelationSpectrogramRecognizer()

results = ad.align_files(
    file1,
    file2,
    recognizer=correlation_rec
)
fine_results = ad.fine_align(
    results,
    recognizer=cor_spec_rec,
)

print(results['match_info'])
print(fine_results['match_info'][file1]['match_info'][file2].keys())
print(fine_results['match_info'][file1]['match_info'][file2]['sample_rate'])
a = fine_results['match_info'][file1]['match_info'][file2]['offset_seconds']
print(a[0]) # positive = file 2 ahead