import numpy as np
import struct
import operator

from cryptography_and_audio_stagenography.config import MAGIC, ST_HEADER_LEN, L


def bytes_to_bits(data):
    "input bytes or bytearray, output numpy array of 0s and 1s"
    
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("Input data must be bytes, bytearray, or memoryview.")
    
    data_arr = np.frombuffer(data, dtype=np.uint8)
    data_bin = np.unpackbits(data_arr, bitorder='big')
   
    return data_bin


def bits_to_bytes(bits):
    "input numpy array of 0s and 1s, output bytes"
    bits = np.asarray(bits)
    
    if bits.ndim != 1 or bits.shape[0] %L !=0:
        raise ValueError("Input array must have shape (any multiple of L(chip length),) for conversion to bytes.")

    if not np.isin(bits, [0, 1]).all():
        raise ValueError("Input must be a numpy array of 0s and 1s.")

    bits = bits.astype(np.uint8)
    data = np.packbits(bits, bitorder='big').tobytes()
    
    return data


def build_header(payload_length):
    "Build a header for the payload length."

    payload_length = operator.index(payload_length)
    
    if payload_length < 0 or payload_length > 0xFFFF:
        raise ValueError("Payload length must be a non-negative integer less than 65535.")
    
    header = struct.pack('>2sH', MAGIC, payload_length)
    
    return header

def parse_header(header):
    "Parse the header and return the payload length."

    if len(header) != ST_HEADER_LEN:
        raise ValueError(f"Header must be exactly {ST_HEADER_LEN} bytes long.")
    
    magic, payload_length = struct.unpack('>2sH', header)
    
    if magic != MAGIC:
        raise ValueError("Invalid magic number in header.")
    
    return payload_length
