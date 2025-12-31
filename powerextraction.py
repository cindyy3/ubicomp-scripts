import wave
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
import audalign as ad
from matplotlib.colors import LogNorm

def loadWav(wav_file, debug=True):
  with wave.open(wav_file, 'rb') as wav_file:
    n_channels = wav_file.getnchannels()
    sample_width = wav_file.getsampwidth()
    frame_rate = wav_file.getframerate()
    n_frames = wav_file.getnframes()

    frames = wav_file.readframes(n_frames)

    '''
    print(f"Channels: {n_channels}")
    print(f"Sample Width: {sample_width} bytes")
    print(f"Frame Rate: {frame_rate} Hz")
    print(f"Number of Frames: {n_frames}")
    print(f"Recording length: {n_frames / frame_rate} seconds")
    '''

    return np.frombuffer(frames, dtype=np.int16)
  

signals = {
  # 'none': loadWav('aligned_none.wav'),
  '5mm': loadWav('aligned_5mm.wav'),
  '7mm': loadWav('aligned_7mm.wav'),
  '8mm': loadWav('aligned_8mm.wav'),
  '9mm': loadWav('aligned_9mm.wav'),
  '10mm': loadWav('aligned_10mm.wav'),
  '11mm': loadWav('aligned_11mm.wav'),
  't11mm': loadWav('aligned_t11mm.wav'),
  't5mm': loadWav('aligned_11mm.wav'),
  'trial1_5mm': loadWav('aligned_trial1_5mm.wav'),
  'trial1_11mm': loadWav('aligned_trial1_11mm.wav')
}

aligned_signals = {
    # 'none': signals['none'],
    #'7mm': signals['7mm'],
    #'8mm': signals['8mm'],
    #'9mm': signals['9mm'],
    #'10mm': signals['10mm'],
    #'11mm': signals['11mm'],
    #'5mm': signals['5mm'],
    #'t11mm': signals['t11mm'],
    #'t5mm': signals['t5mm'],
    'trial1_5mm': signals['trial1_5mm'],
    'trial1_11mm': signals['trial1_11mm']
}

fig, ax = plt.subplots(4, sharex=True, sharey=True, figsize=(8, 10))
nfft = 1024
noverlap = 512
sampling_rate = 44100

'''
ax[0].specgram(signals['none'], Fs=sampling_rate, NFFT=nfft, noverlap=noverlap, cmap='viridis')
ax[1].specgram(signals['5mm'], Fs=sampling_rate, NFFT=nfft, noverlap=noverlap, cmap='viridis')
ax[2].specgram(signals['11mm'], Fs=sampling_rate, NFFT=nfft, noverlap=noverlap, cmap='viridis')

plt.xlim((0, len(signals['5mm'])/sampling_rate))
plt.ylim((0, 22050))
#plt.show()
'''


start_freq = 0
end_freq = 8000
step_increment = 10
step_duration = 0.2
pause_duration = 0

fig, ax = plt.subplots(2, sharex=True, sharey=True, figsize=(6, 15))
fig.suptitle('Power')

for i, (name,signal_data) in enumerate(aligned_signals.items()):
    
    fig_temp, ax_temp = plt.subplots()
    spectrum, freqs, t, im = ax_temp.specgram(signal_data, Fs=sampling_rate, NFFT=nfft, noverlap=noverlap)
    plt.close(fig_temp)

    extracted_powers = []
    calculated_times = []
    frequencies = []
    
    for j, cur_freq in enumerate(range(start_freq, end_freq, step_increment)):
        time_sec = j * (step_duration + pause_duration)
        
        time_index = np.argmin(np.abs(t - time_sec)) # finds closest column for calculated time point
        freq_index = np.argmin(np.abs(freqs - cur_freq)) # finds closest row based on available frequency bins
        
        power_value = spectrum[freq_index, time_index]
        if cur_freq == 15590:
           print(power_value)
        
        extracted_powers.append(power_value)
        calculated_times.append(time_sec)
        frequencies.append(cur_freq)

    ax[i].plot(frequencies, extracted_powers)
    ax[i].set_title(f'{name}')
    #ax[i].set_xlabel('Time (seconds)')
    ax[i].set_xlabel('Frequency (Hz)')
    #ax[i].set_ylabel('Maximum Amplitude')
    ax[i].set_yscale('log')

plt.tight_layout()
plt.show()
