
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import spectrogram

file_path = '/Users/cindyyang/Library/Android/sdk/platform-tools/files/audio_1756245613785.pcm'
sampling_rate = 48000 
dtype = np.int16     

with open(file_path, 'rb') as f:
    raw_data = f.read()

audio_data = np.frombuffer(raw_data, dtype=dtype)


left_channel_data = audio_data[0::2]

frequencies, times, Sxx = spectrogram(left_channel_data, fs=sampling_rate, nperseg=1024, noverlap=512)


plt.figure(figsize=(10, 6))
#plt.plot(left_channel_data)
plt.pcolormesh(times, frequencies, 10 * np.log10(Sxx), shading='auto')
plt.ylabel('Frequency (Hz)')
plt.xlabel('Time (s)')
plt.title('Spectrogram')
plt.colorbar(label='Intensity [dB]')
#plt.ylim([20820, 22820])
plt.ylim([0, 24000])
plt.show()