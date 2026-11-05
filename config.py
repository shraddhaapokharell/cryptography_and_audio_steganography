import struct

MAGIC = b'ST'
ST_HEADER_FMT = '>2sH'  # Format for struct packing/unpacking: 2-byte magic, 2-byte payload length
ST_HEADER_LEN = struct.calcsize(ST_HEADER_FMT) #header length in bytes
L = 1024  # Chip length for DSSS
SNR_DB = 20  # Signal-to-noise ratio in decibels for DSSS
TARGET_SR = 16000  # Target sample rate for audio processing

DATA_DIR = "data"
RAW_DATA_DIR = "data/raw"
STEGO_DATA_DIR = "data/stego"