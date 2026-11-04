import numpy as np

import config as cfg
from audio_io import read_wav, write_wav
from crypto import encrypt, derive_pn_seed
from bitutils import build_header, bytes_to_bits
from dsss import make_pn, capacity_bits,alpha_from_snr, spread

def embed(cover_path, out_path, message, password, L=cfg.L, SNR_DB=cfg.SNR_DB):
    
    if not isinstance(message, bytes):
        raise TypeError("Message must be bytes.")

    cover, sr = read_wav(cover_path)
    if sr != cfg.target_sr:
        raise ValueError(f"Sample rate of cover audio must be {cfg.target_sr} Hz, got {sr} Hz. Use preprocess_wav.py to resample the audio.")
    
    n_sample = len(cover)
    
    blob = encrypt(message, password)
    frame = build_header(len(blob)) + blob
    bits = bytes_to_bits(frame)

    capacity = capacity_bits(n_sample, L)
    if len(bits) > capacity:
        raise ValueError(f"Message is too long to embed in the cover audio. Capacity: {capacity//8} bytes, Message: {len(bits)//8} bytes.")

    pn_sequence = make_pn(derive_pn_seed(password), n_sample)  # Generate PN sequence for embedding
    alpha = alpha_from_snr(cover, SNR_DB)   
    sp = spread(bits, pn_sequence , L ,alpha )
    stego = cover.copy()
    stego[:len(sp)] += sp 

    if np.max(np.abs(stego)) > (1- (1/32768)):
        raise ValueError(f"Max value is {np.max(np.abs(stego))} which exceeds the range. Use the same audio normalised to lower peak or use Higher SNR")
    
    write_wav(out_path, stego, sr)
    measured_snr = 20 * np.log10(np.sqrt(np.mean(cover[:len(sp)]**2)) / np.sqrt(np.mean(sp**2)))
    return {
        "alpha": alpha,
        "n_bits" : len(bits),
        "bytes_used" : len(frame),
        "capacity_bits": capacity,
        "measured_snr" : measured_snr
    }
