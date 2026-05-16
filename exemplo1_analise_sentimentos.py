from textblob import TextBlob
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

reviews = [
    "This product is absolutely fantastic! I love it.",
    "Terrible experience. The item broke after one day.",
    "The delivery was okay, nothing special.",
    "Amazing quality! Best purchase I've made this year.",
    "I'm very disappointed. It didn't work at all.",
    "It's a decent product, does what it promises.",
    "Horrible customer service. I will never buy again.",
    "Pretty good, but could be improved.",
    "Outstanding performance. Highly recommended!",
    "Average product. Not bad, not great.",
]

print("=" * 65)
print("  ANALISE DE SENTIMENTOS – TextBlob (PLN / NLP)")
print("=" * 65)
print(f"\n{'#':<4} {'Sentimento':<12} {'Polaridade':>12} {'Subjetividade':>14}  Texto")
print("-" * 65)

resultados = []

for i, texto in enumerate(reviews, start=1):
    blob = TextBlob(texto)
    pol = blob.sentiment.polarity
    subj = blob.sentiment.subjectivity

    if pol > 0.1:
        sentimento = "POSITIVO"
        cor = "green"
    elif pol < -0.1:
        sentimento = "NEGATIVO"
        cor = "red"
    else:
        sentimento = "NEUTRO"
        cor = "gray"

    resultados.append(
        {
            "texto": texto[:55] + ("…" if len(texto) > 55 else ""),
            "sentimento": sentimento,
            "polaridade": pol,
            "subj": subj,
            "cor": cor,
        }
    )

    print(f"{i:<4} {sentimento:<18} {pol:>+.4f}       {subj:.4f}   {texto[:40]}…")

print("-" * 65)

positivos = sum(1 for r in resultados if "POSITIVO" in r["sentimento"])
negativos = sum(1 for r in resultados if "NEGATIVO" in r["sentimento"])
neutros = sum(1 for r in resultados if "NEUTRO" in r["sentimento"])
media_pol = np.mean([r["polaridade"] for r in resultados])

print(f"\nRESUMO DO CORPUS")
print(f"   Total de avaliacoes : {len(reviews)}")
print(f"   Positivas           : {positivos}")
print(f"   Negativas           : {negativos}")
print(f"   Neutras             : {neutros}")
print(f"   Polaridade media    : {media_pol:+.4f}")

cores = [r["cor"] for r in resultados]
pols = [r["polaridade"] for r in resultados]
rotulos = [f"#{i+1}" for i in range(len(resultados))]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Analise de Sentimentos – TextBlob (PLN)", fontsize=14, fontweight="bold")

ax1 = axes[0]
bars = ax1.bar(rotulos, pols, color=cores, edgecolor="black", linewidth=0.6)
ax1.axhline(0, color="black", linewidth=1.2, linestyle="--", alpha=0.6)
ax1.set_ylim(-1.1, 1.1)
ax1.set_xlabel("Avaliacao")
ax1.set_ylabel("Polaridade  (−1 = neg  |  +1 = pos)")
ax1.set_title("Polaridade por Avaliacao")
ax1.tick_params(axis="x", labelsize=9)

legenda = [
    mpatches.Patch(color="green", label="Positivo"),
    mpatches.Patch(color="red", label="Negativo"),
    mpatches.Patch(color="gray", label="Neutro"),
]
ax1.legend(handles=legenda, loc="upper right", fontsize=9)

for bar, val in zip(bars, pols):
    ypos = bar.get_height() + 0.04 if val >= 0 else bar.get_height() - 0.08
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        ypos,
        f"{val:+.2f}",
        ha="center",
        va="bottom",
        fontsize=8,
    )

ax2 = axes[1]
contagens = [positivos, negativos, neutros]
labels = [
    f"Positivo\n({positivos})",
    f"Negativo\n({negativos})",
    f"Neutro\n({neutros})",
]
explode = (0.05, 0.05, 0.05)
pie_cores = ["#4CAF50", "#F44336", "#9E9E9E"]

wedges, texts, autotexts = ax2.pie(
    contagens,
    labels=labels,
    colors=pie_cores,
    explode=explode,
    autopct="%1.0f%%",
    startangle=140,
    textprops={"fontsize": 11},
)
for at in autotexts:
    at.set_fontweight("bold")

ax2.set_title("Distribuicao dos Sentimentos")

plt.tight_layout()
plt.savefig("resultado_sentimentos.png", dpi=150, bbox_inches="tight")
print("\nGrafico salvo em: resultado_sentimentos.png")
plt.close()

print("\nExecucao concluida com sucesso!")
