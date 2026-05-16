import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

CAMINHO_IMAGEM = "imagem_baixo_contraste.png"

img_original = cv2.imread(CAMINHO_IMAGEM, cv2.IMREAD_GRAYSCALE)

if img_original is None:
    raise FileNotFoundError(f"Imagem nao encontrada: {CAMINHO_IMAGEM}")

print("=" * 60)
print("  EQUALIZACAO DE HISTOGRAMA – OpenCV (Visao Computacional)")
print("=" * 60)
print(f"\nImagem carregada  : {CAMINHO_IMAGEM}")
print(f"Dimensoes         : {img_original.shape[1]}x{img_original.shape[0]} px")
print(f"Pixel min/max     : {img_original.min()} / {img_original.max()}")
print(f"Contraste inicial : {img_original.max() - img_original.min()} niveis")

img_eq = cv2.equalizeHist(img_original)

print(f"\nApos equalizeHist (global):")
print(f"   Pixel min/max     : {img_eq.min()} / {img_eq.max()}")
print(f"   Contraste         : {img_eq.max() - img_eq.min()} niveis")

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
img_clahe = clahe.apply(img_original)

print(f"\nApos CLAHE (adaptativo, clipLimit=2.0, tile=8x8):")
print(f"   Pixel min/max     : {img_clahe.min()} / {img_clahe.max()}")
print(f"   Contraste         : {img_clahe.max() - img_clahe.min()} niveis")


def calc_hist(img):
    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    return hist.flatten() / hist.sum()


hist_orig = calc_hist(img_original)
hist_eq = calc_hist(img_eq)
hist_clahe = calc_hist(img_clahe)

cdf_orig = np.cumsum(hist_orig)
cdf_eq = np.cumsum(hist_eq)
cdf_clahe = np.cumsum(hist_clahe)


def entropia(img):
    hist = cv2.calcHist([img], [0], None, [256], [0, 256]).flatten()
    hist = hist[hist > 0] / hist.sum()
    return -np.sum(hist * np.log2(hist))


def contraste_rms(img):
    return float(np.std(img.astype(np.float64)))


print(f"\n{'Metrica':<25} {'Original':>12} {'equalizeHist':>14} {'CLAHE':>10}")
print("-" * 65)
print(
    f"{'Entropia (bits)':<25} {entropia(img_original):>12.4f} {entropia(img_eq):>14.4f} {entropia(img_clahe):>10.4f}"
)
print(
    f"{'Contraste RMS (sigma)':<25} {contraste_rms(img_original):>12.4f} {contraste_rms(img_eq):>14.4f} {contraste_rms(img_clahe):>10.4f}"
)
print(
    f"{'Media de pixels':<25} {img_original.mean():>12.2f} {img_eq.mean():>14.2f} {img_clahe.mean():>10.2f}"
)

fig = plt.figure(figsize=(16, 10))
fig.suptitle(
    "Equalizacao de Histograma – OpenCV (Visao Computacional)",
    fontsize=14,
    fontweight="bold",
    y=1.01,
)

gs = gridspec.GridSpec(3, 3, hspace=0.55, wspace=0.35)

titulos = [
    "Original\n(baixo contraste)",
    "equalizeHist\n(global)",
    "CLAHE\n(adaptativo)",
]
imagens = [img_original, img_eq, img_clahe]
histogramas = [hist_orig, hist_eq, hist_clahe]
cdfs = [cdf_orig, cdf_eq, cdf_clahe]
cores_hist = ["#2196F3", "#4CAF50", "#FF9800"]

for col in range(3):
    ax_img = fig.add_subplot(gs[0, col])
    ax_img.imshow(imagens[col], cmap="gray", vmin=0, vmax=255)
    ax_img.set_title(titulos[col], fontsize=11, fontweight="bold")
    ax_img.axis("off")
    stats = (
        f"min={imagens[col].min()}  max={imagens[col].max()}\n"
        f"sigma={contraste_rms(imagens[col]):.1f}  H={entropia(imagens[col]):.2f} bits"
    )
    ax_img.set_xlabel(stats, fontsize=8, labelpad=4)

    ax_h = fig.add_subplot(gs[1, col])
    ax_h.bar(range(256), histogramas[col], color=cores_hist[col], alpha=0.75, width=1)
    ax_h.set_xlim(0, 255)
    ax_h.set_xlabel("Nivel de cinza (0–255)", fontsize=8)
    ax_h.set_ylabel("Freq. relativa", fontsize=8)
    ax_h.set_title("Histograma", fontsize=10)
    ax_h.tick_params(labelsize=8)

    ax_c = fig.add_subplot(gs[2, col])
    ax_c.plot(cdfs[col], color=cores_hist[col], linewidth=2)
    ax_c.set_xlim(0, 255)
    ax_c.set_ylim(0, 1.05)
    ax_c.set_xlabel("Nivel de cinza (0–255)", fontsize=8)
    ax_c.set_ylabel("CDF (acumulado)", fontsize=8)
    ax_c.set_title("CDF", fontsize=10)
    ax_c.tick_params(labelsize=8)
    ax_c.grid(alpha=0.3)
    ax_c.plot([0, 255], [0, 1], "k--", alpha=0.4, linewidth=1, label="ideal")
    ax_c.legend(fontsize=7)

plt.tight_layout()
plt.savefig("resultado_equalizacao.png", dpi=150, bbox_inches="tight")
print("\nGrafico salvo em: resultado_equalizacao.png")
plt.close()

print("\nExecucao concluida com sucesso!")
print("\nCONCLUSAO:")
print("  - equalizeHist amplia o contraste GLOBALMENTE (toda a imagem).")
print("  - CLAHE faz o mesmo localmente em blocos, evitando amplificar ruido.")
print("  - Ambas redistribuem os pixels para ocupar toda a faixa 0–255.")
