
import numpy as np
import soundfile as sf


def read_wav(path):
    """Read WAV audio and return mono float64 samples and sample rate."""

    audio, sr = sf.read(path, dtype="float64", always_2d=True)

    # Convert stereo/multichannel audio to mono
    audio = audio.mean(axis=1)

    return audio, sr


def write_wav(path, samples, sr):
    """Write mono audio as 16-bit PCM WAV."""

    samples = np.asarray(samples, dtype=np.float64)

    if samples.ndim != 1:
        raise ValueError("Audio samples must be a 1D array.")

    if not np.all(np.isfinite(samples)):
        raise ValueError("Audio samples must be finite.")

    if np.max(np.abs(samples), initial=0) > 1.0:
        raise ValueError("Audio samples exceed the [-1, 1] range.")

    sf.write(path, samples, sr, subtype="PCM_16")
