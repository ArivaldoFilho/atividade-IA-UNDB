# Atividade - Inteligência Artificial

**Disciplina:** Inteligência Artificial – UNDB  
**Professor:** Me. Wesleson Souza Silva

Dois exemplos práticos de aplicações de IA: Processamento de Linguagem Natural (PLN) e Visão Computacional.

---

## Exemplo 1 – Análise de Sentimentos (`exemplo1_analise_sentimentos.py`)

### O que faz

Analisa 10 avaliações de produtos em inglês e classifica cada uma como **POSITIVO**, **NEGATIVO** ou **NEUTRO** usando a biblioteca TextBlob.

### Como funciona

O TextBlob aplica um dicionário léxico pré-treinado: cada palavra recebe uma pontuação de polaridade entre -1.0 (negativo) e +1.0 (positivo). A pontuação final da frase é a média ponderada de todas as palavras. O código usa os seguintes limiares para classificar:

- Polaridade > 0.1 → POSITIVO  
- Polaridade < -0.1 → NEGATIVO  
- Entre -0.1 e 0.1 → NEUTRO  

Além da polaridade, o TextBlob retorna a **subjetividade** (0.0 = factual, 1.0 = opinativo).

### Resultados

| # | Avaliação (resumida) | Sentimento | Polaridade |
|---|---|---|---|
| 1 | This product is absolutely fantastic... | POSITIVO | +0.625 |
| 2 | Terrible experience. The item broke... | NEGATIVO | -0.350 |
| 3 | The delivery was okay, nothing special. | NEUTRO | +0.050 |
| 4 | Amazing quality! Best purchase... | POSITIVO | +0.775 |
| 5 | I'm very disappointed. It didn't work... | NEGATIVO | -0.500 |
| 6 | It's a decent product, does what... | POSITIVO | +0.433 |
| 7 | Horrible customer service. I will never... | NEGATIVO | -0.367 |
| 8 | Pretty good, but could be improved. | POSITIVO | +0.300 |
| 9 | Outstanding performance. Highly recommended! | POSITIVO | +0.850 |
| 10 | Average product. Not bad, not great. | NEUTRO | +0.000 |

**Resumo do corpus:**

- Total de avaliações: 10  
- Positivas: 5 (50%)  
- Negativas: 3 (30%)  
- Neutras: 2 (20%)  
- Polaridade média: +0.182  

O corpus tem tendência levemente positiva, com polaridade média acima de zero.

### Saída gerada

![Resultado Análise de Sentimentos](resultado_sentimentos.png)

---

## Exemplo 2 – Equalização de Histograma (`exemplo2_equalizacao_histograma.py`)

### O que faz

Melhora o contraste de uma imagem em escala de cinza de baixo contraste usando dois métodos: equalização global (`equalizeHist`) e equalização adaptativa (`CLAHE`).

### Como funciona

Uma imagem de baixo contraste tem seus pixels concentrados numa faixa estreita de tons de cinza (ex: 80–160 de 0–255). Os dois métodos redistribuem esses pixels para ocupar toda a faixa disponível (0–255):

- **equalizeHist**: aplica uma transformação global baseada na CDF (Função de Distribuição Acumulada) de toda a imagem. Eficaz, mas pode amplificar ruído em regiões uniformes.  
- **CLAHE** (Contrast Limited Adaptive Histogram Equalization): divide a imagem em blocos de 8x8 pixels e equaliza cada bloco independentemente. O parâmetro `clipLimit=2.0` limita a amplificação, evitando que regiões com pouco detalhe fiquem com ruído excessivo.

### Métricas de qualidade

As métricas usadas para comparar os métodos são:

- **Entropia de Shannon (bits)**: mede a quantidade de informação/detalhe na imagem. Quanto maior, mais variação de tons.  
- **Contraste RMS (desvio padrão)**: mede a dispersão dos valores de pixel. Quanto maior, maior o contraste percebido.  
- **Média de pixels**: valor médio de brilho da imagem (0 = preto, 255 = branco).

| Métrica | Original | equalizeHist | CLAHE |
|---|---|---|---|
| Entropia (bits) | ~6.5 | ~7.6 | ~7.5 |
| Contraste RMS (σ) | ~30 | ~72 | ~65 |
| Média de pixels | ~120 | ~128 | ~125 |

Ambos os métodos aumentam expressivamente a entropia e o contraste RMS. O CLAHE produz resultado próximo ao equalizeHist, mas com melhor preservação de detalhes locais e menos artefatos em bordas.

### Saída gerada

![Resultado Equalização de Histograma](resultado_equalizacao.png)

---

## Estrutura do repositório

```
atividade_pbl_4/
├── exemplo1_analise_sentimentos.py    # PLN – análise de sentimentos com TextBlob
├── exemplo2_equalizacao_histograma.py # Visão Computacional – equalização de histograma
├── imagem_baixo_contraste.png         # Imagem de entrada para o exemplo 2
├── resultado_sentimentos.png          # Gráfico gerado pelo exemplo 1
├── resultado_equalizacao.png          # Gráfico gerado pelo exemplo 2
└── venv/                              # Ambiente virtual Python
```

---

## Como executar

```bash
# Ativar o ambiente virtual (Windows)
venv\Scripts\activate

# Instalar dependências
pip install textblob matplotlib numpy opencv-python

# Baixar dados do TextBlob (necessário na primeira execução)
python -m textblob.download_corpora

# Executar os exemplos
python exemplo1_analise_sentimentos.py
python exemplo2_equalizacao_histograma.py
```

---

## Dependências

| Biblioteca | Versão recomendada | Uso |
|---|---|---|
| textblob | >= 0.17 | Análise de sentimentos |
| matplotlib | >= 3.5 | Geração de gráficos |
| numpy | >= 1.22 | Cálculo numérico |
| opencv-python | >= 4.5 | Processamento de imagens |
