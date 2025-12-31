import numpy as np
from scipy.io import wavfile

startFreq = 0
endFreq = 24000
stepIncrement = 10
stepDuration = 0.2
pauseDuration = 0

audios = []

cur = startFreq
while cur <= endFreq:
    t = np.linspace(0, stepDuration, int(44100*stepDuration), endpoint=False)
    sinWave = 0.5 * np.sin(2 * np.pi * cur * t)
    audios.append(sinWave)

    pause = np.zeros(int(44100 * pauseDuration))
    audios.append(pause)

    cur += stepIncrement

final = np.concatenate(audios)
final = (final * 32767).astype(np.int16)
wavfile.write('perfectsteps.wav', 44100, final)