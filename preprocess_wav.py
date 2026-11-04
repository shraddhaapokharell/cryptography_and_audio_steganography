from pathlib import Path
from math import gcd
import sys

import soundfile as sf
import numpy as np
from scipy.signal import resample_poly
from config import target_sr

def preprocess_wav(input_file, output_file=None):
    
    #if output_file is not provided, create a default output file name
    if output_file is None: 
        p = Path(input_file)
        output_file = str(p.with_name(f"{p.stem}_resampled{p.suffix}"))

    info = sf.info(input_file)
    
    #if the input file is not a 16-bit PCM WAV file, exit with an error message
    if info.format != "WAV" or info.subtype != "PCM_16":
        sys.exit(f"Expected 16-bit PCM WAV, got {info.format}/{info.subtype}")

    audio, sr = sf.read(input_file, always_2d=True)  # shape (n, channels)
    audio = audio.mean(axis=1) 

    #resample the audio if the sample rate is not equal to the target sample rate
    if sr != target_sr:
        common = gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // common, sr // common, axis=0)
        print("Resampled from {} to {}".format(sr, target_sr))
    
    audio= np.clip(audio, -1.0, 1.0)  # Ensure audio is in the range [-1, 1]
    
    sf.write(output_file, audio, target_sr, subtype="PCM_16")
    print("File is ready.")

if __name__ == "__main__":
    preprocess_wav("data/music/music_4.wav")