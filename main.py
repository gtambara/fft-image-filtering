import numpy as np
import cv2
import os

# Cria pasta de resultados
os.makedirs('results/spatial', exist_ok=True)
os.makedirs('results/frequency', exist_ok=True)

# Carrega imagem monocromática 8-bit
img = cv2.imread('target.png', cv2.IMREAD_GRAYSCALE)
h, w = img.shape
assert h >= 512 and w >= 512, "A imagem deve ter ao menos 512x512 pixels"

# Helpers para salvar
def save_img(path, arr):
    cv2.imwrite(path, np.clip(arr, 0, 255).astype(np.uint8))

def save_spectrum(path, spec):
    spec_norm = cv2.normalize(spec, None, 0, 255, cv2.NORM_MINMAX)
    cv2.imwrite(path, spec_norm.astype(np.uint8))

# 1. Filtro passa-baixas espacial 3x3 médio
def mean_filter(img, k):
    kernel = np.ones((k, k), dtype=np.float32) / (k * k)
    return cv2.filter2D(img, -1, kernel)

# 3/4. Passa-altas = original - passa-baixas + offset
def highpass_from_lowpass(original, low, offset=128):
    high = original.astype(np.int16) - low.astype(np.int16)
    high = high + offset
    return np.clip(high, 0, 255).astype(np.uint8)

# Implementação otimizada de FFT 1D (Cooley-Tukey)
def fft1d(x):
    N = x.shape[0]
    if N <= 1:
        return x.astype(np.complex128)
    if N % 2 != 0:
        return np.array([np.sum(x * np.exp(-2j * np.pi * k * np.arange(N)/N)) for k in range(N)])
    even = fft1d(x[::2])
    odd = fft1d(x[1::2])
    factor = np.exp(-2j * np.pi * np.arange(N) / N)
    return np.concatenate([even + factor[:N//2] * odd,
                           even + factor[N//2:] * odd])

def ifft1d(X):
    x_conj = np.conjugate(X)
    x_time = fft1d(x_conj)
    return np.conjugate(x_time) / X.shape[0]

# FFT 2D separável usando FFT 1D
def fft2d(image):
    temp = np.array([fft1d(row) for row in image], dtype=np.complex128)
    return np.array([fft1d(col) for col in temp.T], dtype=np.complex128).T

def ifft2d(F):
    temp = np.array([ifft1d(col) for col in F.T], dtype=np.complex128).T
    return np.array([ifft1d(row) for row in temp], dtype=np.complex128)

# FFT shift e ifftshift otimizado com np.roll

def fftshift2d(F):
    return np.roll(np.roll(F, F.shape[0]//2, axis=0), F.shape[1]//2, axis=1)

def ifftshift2d(F):
    return np.roll(np.roll(F, -F.shape[0]//2, axis=0), -F.shape[1]//2, axis=1)

# Filtros no domínio DFT usando FFT manual otimizada
def dft_filter_fft(img, cutoff, highpass=False, horiz=True, vert=True):
    F = fft2d(img)
    Fshift = fftshift2d(F)
    M, N = img.shape
    u = np.arange(-M//2, M//2)
    v = np.arange(-N//2, N//2)
    U, V = np.meshgrid(u, v, indexing='ij')

    Du = np.abs((U / M) * 2 * np.pi)
    Dv = np.abs((V / N) * 2 * np.pi)

    # Geração da máscara (OR entre direções)
    mask = np.zeros_like(img, dtype=bool)
    if horiz:
        mask |= (Du <= cutoff)
    if vert:
        mask |= (Dv <= cutoff)

    # Passa-altas como complemento
    if highpass:
        mask = ~mask

    # Aplicação do filtro
    G = Fshift * mask
    spec = 20 * np.log(np.abs(G) + 1)
    G_ishift = ifftshift2d(G)
    g = ifft2d(G_ishift)
    g = np.real(g)
    return g, spec, mask.astype(np.float32)


# Execução dos 10 processamentos
low3 = mean_filter(img, 3)
save_img('results/spatial/01_mean3.png', low3)
low7 = mean_filter(img, 7)
save_img('results/spatial/02_mean7.png', low7)
hp3 = highpass_from_lowpass(img, low3)
save_img('results/spatial/03_high3.png', hp3)
hp7 = highpass_from_lowpass(img, low7)
save_img('results/spatial/04_high7.png', hp7)

def process_and_save_fft(idx, img, cutoff, highpass=False, horiz=True, vert=True):
    mode = 'hp' if highpass else 'lp'
    hv = 'hv' if horiz and vert else 'h' if horiz else 'v'
    g, spec, mask = dft_filter_fft(img, cutoff, highpass, horiz, vert)
    save_img(f'results/frequency/{idx:02d}_{mode}_fft_{hv}_{cutoff:.2f}_img.png', g)
    save_spectrum(f'results/frequency/{idx:02d}_{mode}_fft_{hv}_{cutoff:.2f}_spec.png', spec)
    save_img(f'results/frequency/{idx:02d}_{mode}_fft_{hv}_{cutoff:.2f}_mask.png', mask*255)

process_and_save_fft(5, img, np.pi/2, highpass=False, horiz=True, vert=True)
process_and_save_fft(6, img, np.pi/4, highpass=False, horiz=True, vert=True)
process_and_save_fft(7, img, np.pi/2, highpass=True, horiz=True, vert=True)
process_and_save_fft(8, img, np.pi/4, highpass=True, horiz=True, vert=True)
process_and_save_fft(9, img, np.pi/8, highpass=False, horiz=True, vert=False)
process_and_save_fft(10, img, np.pi/8, highpass=True, horiz=True, vert=False)

print("Processamento otimizado concluído. Imagens salvas em 'results/'")