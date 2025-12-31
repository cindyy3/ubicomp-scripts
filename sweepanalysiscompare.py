import wave
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
import audalign as ad
from matplotlib.colors import LogNorm

def loadWav(wav_file, debug=True):
  with wave.open(wav_file, 'rb') as wav_file:
    # Get basic information
    n_channels = wav_file.getnchannels()
    sample_width = wav_file.getsampwidth()
    frame_rate = wav_file.getframerate()
    n_frames = wav_file.getnframes()

    # Read audio frames
    frames = wav_file.readframes(n_frames)

    print(f"Channels: {n_channels}")
    print(f"Sample Width: {sample_width} bytes")
    print(f"Frame Rate: {frame_rate} Hz")
    print(f"Number of Frames: {n_frames}")
    print(f"Recording length: {n_frames / frame_rate} seconds")

    return np.frombuffer(frames, dtype=np.int16)
  

signals = {
  'none': loadWav('/Users/cindyyang/Downloads/nogrates.wav'),
  '5mm': loadWav('/Users/cindyyang/Downloads/5mm.wav'),
  '11mm': loadWav('/Users/cindyyang/Downloads/11mm.wav'),
  'perfect': loadWav('/Users/cindyyang/Downloads/perfectsteps_tri.wav'),
  '7mm': loadWav('/Users/cindyyang/Downloads/7mm.wav'),
  '8mm': loadWav('/Users/cindyyang/Downloads/8mm.wav'),
  '9mm': loadWav('/Users/cindyyang/Downloads/9mm.wav'),
  '10mm': loadWav('/Users/cindyyang/Downloads/10mm.wav'),
  #'t11mm': loadWav('/Users/cindyyang/Downloads/11mmtriangle.wav'),
  #'t5mm': loadWav('/Users/cindyyang/Downloads/5mmtriangle.wav'),
  'trial1_5mm': loadWav('/Users/cindyyang/Downloads/triangle_trial1_5mm.wav'),
  'trial1_11mm': loadWav('/Users/cindyyang/Downloads/triangle_trial1_11mm.wav'),
}

fig, ax = plt.subplots(3, sharex=True, sharey=True, figsize=(8, 10))

nfft = 1024
noverlap = 512
'''
num_offset_5mm = int(2.15775 * 44100)
num_offset_11mm = int(2.016375 * 44100)
num_offset_none = int(1.63525 * 44100)
num_offset_7mm = int(1.055125 * 44100)
num_offset_8mm = int(0.831625 * 44100)
num_offset_9mm = int(0.886625 * 44100)
num_offset_10mm = int(0.967 * 44100)
num_offset_t11mm = int(1.094375 * 44100)
num_offset_t5mm = int(0.78375 * 44100)
'''
num_offset_trial1_5mm = int(1.92475 * 44100)
num_offset_trial1_11mm = int(1.92825 * 44100)

target = len(signals['perfect'])

'''
aligned_5mm = signals['5mm'][num_offset_5mm:target+num_offset_5mm]
aligned_none = signals['none'][num_offset_none:target+num_offset_none]
aligned_11mm = signals['11mm'][num_offset_11mm:target+num_offset_11mm]

aligned_7mm = signals['7mm'][num_offset_7mm:target+num_offset_7mm]
aligned_8mm = signals['8mm'][num_offset_8mm:target+num_offset_8mm]
aligned_9mm = signals['9mm'][num_offset_9mm:target+num_offset_9mm]
aligned_10mm = signals['10mm'][num_offset_10mm:target+num_offset_10mm]
aligned_t11mm = signals['t11mm'][num_offset_t11mm:target+num_offset_t11mm]
aligned_t5mm = signals['t5mm'][num_offset_t5mm:target+num_offset_t5mm]
'''
aligned_trial1_5mm = signals['trial1_5mm'][num_offset_trial1_5mm:target+num_offset_trial1_5mm]
aligned_trial1_11mm = signals['trial1_11mm'][num_offset_trial1_11mm:target+num_offset_trial1_11mm]

'''
ax[0].specgram(aligned_none, Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis', norm=LogNorm())
ax[1].specgram(aligned_11mm_signal, Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis', norm=LogNorm())
ax[2].specgram(signals['5mm'], Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis', norm=LogNorm())
ax[0].specgram(aligned_none, Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis')
ax[1].specgram(aligned_5mm, Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis')
ax[2].specgram(aligned_11mm, Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis')
ax[3].specgram(signals['perfect'], Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis')
ax[0].specgram(aligned_7mm, Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis')
ax[1].specgram(aligned_8mm, Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis')
ax[2].specgram(aligned_9mm, Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis')
ax[3].specgram(aligned_10mm, Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis')
ax[0].specgram(aligned_t5mm, Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis')
ax[1].specgram(aligned_t11mm, Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis')
'''
ax[0].specgram(aligned_trial1_5mm, Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis')
ax[1].specgram(aligned_trial1_11mm, Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis')
ax[2].specgram(signals['perfect'], Fs=44100, NFFT=nfft, noverlap=noverlap, cmap='viridis')

#plt.xlim(((target/44100)-60, (target/44100)+5))
#plt.ylim((20000, 22050))
plt.xlim(((target/44100)-60, (target/44100)+5))
plt.ylim((6000, 8000))
plt.tight_layout()
plt.show()

'''
wavfile.write('aligned_5mm.wav', 44100, aligned_5mm)
wavfile.write('aligned_11mm.wav', 44100, aligned_11mm)
wavfile.write('aligned_none.wav', 44100, aligned_none)
wavfile.write('aligned_7mm.wav', 44100, aligned_7mm)
wavfile.write('aligned_8mm.wav', 44100, aligned_8mm)
wavfile.write('aligned_9mm.wav', 44100, aligned_9mm)
wavfile.write('aligned_10mm.wav', 44100, aligned_10mm)
wavfile.write('aligned_t5mm.wav', 44100, aligned_t5mm)
wavfile.write('aligned_t11mm.wav', 44100, aligned_t11mm)
'''
wavfile.write('aligned_trial1_5mm.wav', 44100, aligned_trial1_5mm)
wavfile.write('aligned_trial1_11mm.wav', 44100, aligned_trial1_11mm)

print('done')


# this shows each recording starts at different times

# 0 to 24000Hz, 10Hz step increment, 0.2 sec step duration, 0 pause
