import unicodedata, os, struct
from cryptography.hazmat.primitives import hashes
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

VERSION = 1
NONCE_LEN = 12
SALT_LEN = 16
KEY_LEN = 32 #in bytes
TAG_LEN = 16
ITERATIONS = 600_000
MAX_ITERATIONS = 5_000_000
PN_SALT = b"PN_salt_V1"



def derive_key(password, salt, iterations):
    check_password(password)
    if not isinstance(salt, bytes):
        raise TypeError("Salt must be bytes")
    if len(salt) != SALT_LEN:
        raise ValueError(f"Salt must be {SALT_LEN} bytes long")
    if not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("Iterations must be a positive integer")   
    
    norm_password = unicodedata.normalize("NFKC", password).encode("utf-8")
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=KEY_LEN,
        salt=salt,
        iterations=iterations
        )
    key = kdf.derive(norm_password)

    return key


def encrypt(plaintext, password):
    
    if not isinstance(plaintext, bytes):
        raise TypeError("Plaintext must be bytes")
    check_password(password)
    
    salt = os.urandom(SALT_LEN)
    nonce = os.urandom(NONCE_LEN)
    header = struct.pack(">BI", VERSION, ITERATIONS) + salt + nonce
    derived_key = derive_key(password, salt, ITERATIONS)
    cipher = AESGCM(derived_key).encrypt(nonce, plaintext, header)
    
    return header + cipher


def decrypt(ciphertext, password):
    
    if not isinstance(ciphertext, bytes):
        raise TypeError("Ciphertext must be bytes")
    check_password(password)
    
    HEADER_LEN = 1 + 4 + SALT_LEN + NONCE_LEN

    if len(ciphertext) < HEADER_LEN + TAG_LEN: #49 in our case here
        raise ValueError("Ciphertext is too short to contain a valid header and tag")

    header = ciphertext[:HEADER_LEN]          # 33 bytes, fixed size
    ciphertext = ciphertext[HEADER_LEN:]

    version, iterations = struct.unpack(">BI", header[:5])

    if version != VERSION:
        raise ValueError(f"Unsupported version: {version}") 
    if iterations <= 0 or iterations > MAX_ITERATIONS:
        raise ValueError(f"Invalid number of iterations: {iterations}") 
    
    salt = header[5:5 + SALT_LEN]               # 16 bytes
    nonce = header[5 + SALT_LEN:5 + SALT_LEN + NONCE_LEN]  # 12 bytes
        
    key = derive_key(password, salt, iterations)

    try:
        plaintext = AESGCM(key).decrypt(nonce, ciphertext, header)
    except InvalidTag:
        raise ValueError("Decryption failed. Possible reasons: incorrect password or corrupted ciphertext.")
    
    return plaintext


def derive_pn_seed(password):
    check_password(password)
    
    norm_password = unicodedata.normalize("NFKC", password).encode("utf-8")
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=16,
        salt=PN_SALT,
        iterations=ITERATIONS
    )
    seed_bytes = kdf.derive(norm_password)
    seed_int = int.from_bytes(seed_bytes, byteorder='big')
    
    return seed_int


def check_password(password):
    
    if not isinstance(password, str):
        raise TypeError("Password must be a string")
    if password == "":
        raise ValueError("Password cannot be empty")
