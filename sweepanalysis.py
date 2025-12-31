import wave
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal

plt.ion()

# Open the WAV file
# wav_file = 'sweep-no_attachment-chamber.wav'
# wav_file = 'sweep-3mm_attachment-chamber.wav'
# wav_file = 'sweep-7mm_attachment-chamber.wav'
# wav_file = 'sweep-9mm_attachment-chamber.wav'
wav_file = 'aligned_11mm.wav'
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


signal = np.frombuffer(frames, dtype=np.int16)

def butter_highpass(cutoff, fs, order=5):
  nyq = 0.5 * fs
  normal_cutoff = cutoff / nyq
  b, a = scipy.signal.butter(order, normal_cutoff, btype='high', analog=False)
  return b, a

def butter_highpass_filter(data, cutoff, fs, order=5):
  b, a = butter_highpass(cutoff, fs, order=order)
  y = scipy.signal.filtfilt(b, a, data)
  return y


filtered_signal = butter_highpass_filter(signal, 2000, frame_rate, order=5)

spectrum, frequencies, times, image = plt.specgram(signal, Fs=frame_rate, NFFT=2048, noverlap=1024, cmap='viridis')
plt.title("Spectrogram")
plt.xlabel("Time [s]")
plt.ylabel("Frequency [Hz]")
plt.colorbar(label="Intensity [dB]")
plt.show()

# spectrum, frequencies, times, image = plt.specgram(filtered_signal, Fs=frame_rate, NFFT=2048, noverlap=1024, cmap='viridis')
# plt.title("Spectrogram")
# plt.xlabel("Time [s]")
# plt.ylabel("Frequency [Hz]")
# plt.colorbar(label="Intensity [dB]")
# plt.show()


print(spectrum.shape, frequencies.shape, times.shape)

peaks = []
peak_bins = []
for time in range(len(times)):
  peaks.append(spectrum[:, time].max())
  peak_bins.append(spectrum[:, time].argmax())

fig, ax = plt.subplots(2)
# ax2 = ax.twinx()
ax, ax2 = ax

ax.plot(times, peaks, color='red')
ax2.plot(times, frequencies[peak_bins], color='blue')

ax.set_title('Maximum power across frequency bins')
ax.set_xlabel('Time (seconds)')
ax.set_yscale('log')
ax.set_ylabel('Max amplitude')
ax2.set_ylabel('Frequency bin (Hz) of max amp')
plt.ioff()
plt.show()