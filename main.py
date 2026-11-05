import getpass, os
from src.embed import embed
from src.extract import extract
from pathlib import Path

OUTDIR = Path("processed_audio")
INDIR = Path("data")

def do_embed():

    print("Let's start adding text in audio")
    inp= input("Enter file which you want to embed: ")
    input_file = INDIR / f"{inp}.wav"
    
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"File does not exist: {input_file}")

    plaintext = input("Enter plain text: ").encode("utf-8")
    password = getpass.getpass("Enter password: ")

    out= input("Enter name of output file: ")
    output_file = OUTDIR/ f"{out}.wav"

    info = embed(input_file, output_file, plaintext, password)

    print(f"\nDone! Saved to {output_file}")
    print(f"Used {info['bytes_used']} of {info['capacity_bits'] // 8} bytes, "
          f"SNR {info['measured_snr']:.1f} dB")

def do_extract():

    print("Let's start decrypting text")
    
    out= input("Enter file which you want to extract: ")
    output_file = OUTDIR / f"{out}.wav"

    if not os.path.exists(output_file):
        raise FileNotFoundError(f"File does not exist: {output_file}")
    
    password = getpass.getpass("Password: ")
    data = extract(output_file, password)

    print("\nHidden message:", data.decode("utf-8", errors="replace"))


def main():
    do_embed()
    do_extract()
    

if __name__ == "__main__":
    main()
