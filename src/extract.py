import config as cfg
from src.crypto import  derive_pn_seed, decrypt, BLOB_LEN
from src.audio_io import read_wav
from src.dsss import make_pn, capacity_bits, despread
from src.bitutils import  bits_to_bytes, parse_header


def extract(stego_path, password, L=cfg.L):
   
    stego, sr = read_wav(stego_path)
    if sr != cfg.TARGET_SR:
        raise ValueError(f"Sample rate is {sr} it should be {cfg.TARGET_SR}")

    pn_sequence = make_pn(derive_pn_seed(password), len(stego))

    capacity = capacity_bits(len(stego), L)

    if not capacity >= cfg.ST_HEADER_LEN * 8:
        raise ValueError(f"The audio can hold {capacity} bits which is less than required {cfg.ST_HEADER_LEN *8 } length for header")

    try:
        header_bits = despread(stego, pn_sequence, L, cfg.ST_HEADER_LEN * 8 ) #taking only header
        header_bytes = bits_to_bytes(header_bits)
        payload_len = parse_header(header_bytes)
    except ValueError:
        raise ValueError("No valid message found: wrong password, wrong L, or not a stego file") from None

    if payload_len < BLOB_LEN:
        raise ValueError(f"Payload len is {payload_len}, which is too small to contain AES blob")

    if (cfg.ST_HEADER_LEN + payload_len )*8 > capacity:
        raise ValueError("This audio doesn't contain required length of data")

    bits = despread(stego, pn_sequence, L, (cfg.ST_HEADER_LEN + payload_len) * 8)
    data_bits = bits[cfg.ST_HEADER_LEN *8:]
    blob = bits_to_bytes(data_bits)
    decrypted_text = decrypt(blob, password)

    return decrypted_text
    

    
    
