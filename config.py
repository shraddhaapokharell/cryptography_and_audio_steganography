import struct

MAGIC = b'ST'
HEADER_FMT = '>2sH'  # Format for struct packing/unpacking: 2-byte magic, 2-byte payload length
ST_HEADER_LEN = struct.calcsize(HEADER_FMT) #header length in bytes
L = 1024  # Chip length for DSSS
SNR_DB = 20  # Signal-to-noise ratio in decibels for DSSS
target_sr = 16000  # Target sample rate for audio processing
BLOB_OVERHEAD = 49 #hardcoding for now