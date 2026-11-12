import numpy as np

def make_pn(seed : int, n_sample :int): 
    """n_sample: length of the pseudo-random sequence
    seed: seed for the random number generator"""
    
    if not isinstance(n_sample, (int, np.integer)):
        raise TypeError("Length value must be an integer.")
    if n_sample <= 0:
        raise ValueError("Length must be a positive integer.")
    if not isinstance(seed, (int, np.integer)):
        raise TypeError("Seed value must be an integer.")
    if seed < 0:
        raise ValueError("Seed must be a non-negative integer.")

    rng = np.random.default_rng(seed)
    pn_unipolar = rng.integers(0, 2, size=n_sample)
    pn_sequence = 2 * pn_unipolar.astype(np.float64) - 1 #making it bipolar
    
    return pn_sequence


def capacity_bits(n_sample :int , L :int): 
    #divide length of audio with chip sequence to know how much data the audio can hold
    
    if not isinstance(n_sample, (int, np.integer)):
        raise TypeError("Length of audio must be an integer.")
    if n_sample <= 0:
        raise ValueError("Length of audio must be a positive integer.")
    
    if not isinstance(L, (int, np.integer)):
        raise TypeError("L value must be an integer.")
    if L <= 0:
        raise ValueError("L must be a positive integer.")

    return n_sample // L


def alpha_from_snr(cover, SNR_DB : int):

    """ Calculate alpha from SNR 
    SNR = 20 log10( rms(audio)/ rms(noise) )
    rms(noise)= alpha
    so, SNR = 20 log10( rms(audio)/ alpha )"""

    cover = np.asarray(cover, dtype=np.float64)
    
    if cover.ndim != 1:
        raise ValueError("Cover audio must be a 1D array.")
    if len(cover) == 0:
        raise ValueError("Cover audio cannot be empty.")
    if SNR_DB <= 0:
        raise ValueError("SNR_DB must be a positive value.")

    rms_cover = np.sqrt(np.mean(cover ** 2))

    if rms_cover == 0 or rms_cover < 1e-6:
        raise ValueError("Cover audio has too low RMS value for reliable alpha calculation.")

    alpha = float(rms_cover * (10 ** (-SNR_DB / 20)))

    return alpha


def spread(bits, pn_sequence, L:int, alpha):
    #bits : input array that conatins amplitude of audio signal
  
    if bits.ndim != 1:
        raise ValueError("Input array must have shape one dimensional")
    if not np.isin(bits, [0, 1]).all():
        raise ValueError("Input must be a numpy array of 0s and 1s.")
    if L <= 0:
        raise ValueError("L must be a positive integer.")  
    if alpha <= 0:
        raise ValueError("Alpha must be a positive value.")
    
    n_bits=len(bits)
    
    if n_bits <= 0:
        raise ValueError("Number of bits must be a positive integer.")
    if len(pn_sequence) < n_bits * L:
        raise ValueError("PN sequence length must be at least n_bits * L.")

    bits_bipolar = 2 * bits.astype(np.float64) - 1 #making bits bipolar

    bits_repeated= np.repeat(bits_bipolar, L) #reapating bits for length of chip i.e a bit will be repeated L times
    return bits_repeated * pn_sequence[:n_bits * L] * alpha #multiplying audio signal by (pn sequence * alpha)


def correlate(signal, pn_sequence, L, n_bits):
    #correlate the signal 
    
    if signal.ndim != 1:
        raise ValueError("Signal must be a 1D array.")
    if len(signal) < n_bits * L:
        raise ValueError("Signal length must be at least n_bits * L.")
    if len(pn_sequence) < n_bits * L:
        raise ValueError("PN sequence length must be at least n_bits * L.")
    if L <= 0:
        raise ValueError("L must be a positive integer.")  
    if n_bits <= 0:
        raise ValueError("n_bits must be a positive integer.")
    
    signal = signal.astype(np.float64)
    product = signal[:n_bits * L] * pn_sequence[:n_bits * L]
    blocks = product.reshape(n_bits, L) # organize in rows and column of n_bits*L
    correlations = blocks.sum(axis=1) #sum of each block is taken and we have n_bits length 1-D matrix
    
    return correlations


def despread(signal, pn_sequence, L, n_bits):
    #despread the signal using correlation
    #n_bits : no of bits in texxt that needs to be extracted
    
    corr = correlate(signal, pn_sequence, L, n_bits)
    bits = (corr > 0).astype(np.uint8) # converting boolean value into integer array containing 0's and 1's

    return bits
    