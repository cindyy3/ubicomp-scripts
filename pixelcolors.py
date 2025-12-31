import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import spectrogram

def plot_brightness_distribution(fs, data, interval_start_s, interval_end_s, y_start_hz, y_end_hz):

    start_sample = int(interval_start_s * fs)
    end_sample = int(interval_end_s * fs)
    chunk_data = data[start_sample:end_sample]

    frequencies, times, Sxx = spectrogram(chunk_data, fs=fs, nperseg=256, noverlap=128, window='hann')

    freq_indices = np.where((frequencies >= y_start_hz) & (frequencies <= y_end_hz))[0]

    Sxx_filtered = Sxx[freq_indices, :]

    Sxx_db = 10 * np.log10(Sxx_filtered + 1e-9)
    
    min_val = np.min(Sxx_db)
    max_val = np.max(Sxx_db)
    if max_val == min_val:
        Sxx_normalized = np.zeros_like(Sxx_db)
    else:
        Sxx_normalized = (Sxx_db - min_val) / (max_val - min_val)

    brightness_values = Sxx_normalized * 255

    flattened_values = brightness_values.flatten()

    hist, bins = np.histogram(flattened_values, bins=256, range=(0, 255))
    bin_centers = (bins[:-1] + bins[1:]) / 2

    plt.figure()
    plt.bar(bin_centers, hist, width=1)
    plt.title(f'Spectrogram Brightness Distribution: Time {interval_start_s}s-{interval_end_s}s')
    plt.xlabel('Brightness Value')
    plt.ylabel('Number of Pixels (Count)')
    plt.xlim(0, 255)
    plt.ylim(0, 170)
    plt.show()


audio_file_path = '/Users/cindyyang/Downloads/bothfreqs_11mmleft.wav'

time_and_freq_intervals = [
    (0.512, 3.012, 17680, 19680),  
    (3.512, 6.012, 17680, 19680), 
    (6.415, 8.915, 17680, 19680) 
]

fs, data = wavfile.read(audio_file_path)

if data.ndim > 1:
    data = np.mean(data, axis=1)

for start_s, end_s, start_hz, end_hz in time_and_freq_intervals:
    plot_brightness_distribution(fs, data, start_s, end_s, start_hz, end_hz)

