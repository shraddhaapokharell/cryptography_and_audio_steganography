import numpy as np
from pathlib import Path
import pandas as pd

import config as cfg
from src.audio_io import read_wav, write_wav
from src.dsss import make_pn, capacity_bits, alpha_from_snr, spread, despread

PN_SEED = 12345


def measure_ber(cover_path, snr_db, L, msg_len_bytes, seed=0, tmp_dir="experiments/data"):
    
    cover_unnormalized, sr = read_wav(cover_path)
    cover = cover_unnormalized*0.7/np.max(np.abs(cover_unnormalized))

    # frame size mimics a real frame: header + AES overhead + message
    n_bits = (cfg.ST_HEADER_LEN + 49 + msg_len_bytes) * 8
    if n_bits > capacity_bits(len(cover), L):
        raise ValueError("Frame does not fit in this cover")

    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, n_bits).astype(np.uint8)

    pn = make_pn(PN_SEED, len(cover))
    alpha = alpha_from_snr(cover, snr_db)
    stego = cover.copy()
    stego[: n_bits * L] += spread(bits, pn, L, alpha)

    clipped = bool(np.max(np.abs(stego)) > 1 - 1 / 32768)
    if clipped:
        return {"ber": np.nan, "clipped": True}

    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    file_name = Path(cover_path).stem
    out = Path(tmp_dir) / f"{file_name}_{snr_db}DB_L{L}_{msg_len_bytes}bytes.wav"      # reused, not one file per run
    write_wav(out, stego, sr)
    rx_audio, _ = read_wav(out)

    rx = despread(rx_audio, pn, L, n_bits)
    errors = int(np.count_nonzero(bits != rx))
    return {"ber": errors / n_bits, "errors": errors, "n_bits": n_bits, "clipped": False}




if __name__ == "__main__":

    results = []

    for file in Path("data/raw").glob("*.wav"):
        cover, sr = read_wav(file)

        for L in [4096, 1024, 2048, 512]:

            max_msg_len = (capacity_bits(len(cover), L) // 8 - cfg.ST_HEADER_LEN - 49)

            msg_lengths = [10, 50, 100, max_msg_len]

            for msg_len in msg_lengths:

                if msg_len <= 0 or msg_len > max_msg_len:
                    continue

                for snr in [5, 10, 15, 20, 25, 30]:

                    result = measure_ber(file, snr, L, msg_len)

                    results.append({
                        "file": file.name,
                        "SNR": snr,
                        "L": L,
                        "message_length_bytes": msg_len,
                        **result
                    })

                    print(file.name, "SNR:", snr, "L:", L, "Message:", msg_len, "BER:", result["ber"])

    pd.DataFrame(results).to_csv("experiments/ber_results.csv", index=False)

    print("Results saved to experiments/ber_results.csv")
