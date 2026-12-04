# Poda de Redes Neurais Pequenas

Uma análise do impacto da esparsidade no desempenho de classificação e na reinicialização dos pesos.

Projeto desenvolvido para a disciplina de Inteligência Artificial do curso de Bacharelado em Ciência da Computação do Instituto Federal de Educação, Ciência e Tecnologia do Ceará (IFCE) – Campus Aracati, 2026.

## Notebooks do projeto

| Notebook | Executar no Google Colab |
|---|---|
| Implementação experimental | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RuanCarlosDaSilvaLima/poda-de-redes-neurais-pequenas/blob/main/01_experimentos_poda_mlp.ipynb) |
| Geração das tabelas e do quadro | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RuanCarlosDaSilvaLima/poda-de-redes-neurais-pequenas/blob/main/02_geracao_tabelas.ipynb) |

## Sobre o projeto

Esta pesquisa experimental, quantitativa e exploratória investiga o comportamento de uma rede neural do tipo Perceptron Multicamadas (MLP) de pequeno porte submetida à poda iterativa por magnitude.

O objetivo é compreender como a redução progressiva das conexões e diferentes estratégias de recuperação dos pesos influenciam o desempenho de classificação, o esforço de retreinamento e a variabilidade dos resultados.

O estudo é parcialmente fundamentado na Hipótese do Bilhete de Loteria (*Lottery Ticket Hypothesis*).

## Objetivos

- Investigar os impactos da esparsidade no desempenho de classificação.
- Avaliar a existência de conexões redundantes em redes neurais pequenas.
- Comparar diferentes estratégias de retreinamento e reinicialização dos pesos.
- Analisar o esforço necessário para a recuperação do desempenho.
- Investigar a variabilidade dos resultados entre diferentes execuções.

## Metodologia

O conjunto de dados utilizado foi o Breast Cancer Wisconsin (Diagnostic), disponibilizado pelo UCI Machine Learning Repository.

### Distribuição dos dados

| Conjunto | Benignas | Malignas | Total |
|---|---:|---:|---:|
| Treinamento | 214 | 127 | 341 |
| Validação | 71 | 43 | 114 |
| Teste | 72 | 42 | 114 |
| **Total** | **357** | **212** | **569** |

### Arquitetura da rede neural

A arquitetura utilizada consiste em uma rede MLP com duas camadas ocultas.

```text
Entrada (30 características)
            |
Camada oculta (64 neurônios + ReLU)
            |
Camada oculta (32 neurônios + ReLU)
            |
Saída (1 neurônio)
            |
Sigmoide para classificação
```

| Camada | Pesos | Vieses | Total |
|---|---:|---:|---:|
| Primeira oculta | 1.920 | 64 | 1.984 |
| Segunda oculta | 2.048 | 32 | 2.080 |
| Saída | 32 | 1 | 33 |
| **Total** | **4.000** | **97** | **4.097** |

### Configurações experimentais

| Configuração | Valor |
|---|---|
| Arquitetura | 30 → 64 → 32 → 1 |
| Otimizador | Adam |
| Taxa de aprendizagem | 0,001 |
| Tamanho dos lotes | 32 |
| Função de perda | BCEWithLogitsLoss |
| Função de ativação | ReLU |
| Limiar de classificação | 0,5 |
| Épocas de treinamento original | 100 |
| Épocas de retreinamento por etapa | 100 |
| Semente do modelo original | 42 |
| Sementes das trajetórias | 1, 2, 3, 4 e 5 |
| Tolerância de recuperação | 2 pontos percentuais |
| Tolerância de encerramento | 5 pontos percentuais |
| Total de retreinamentos | 90 |

## Procedimento de poda

Foi utilizada a poda iterativa, local, não estruturada e baseada na magnitude absoluta dos pesos.

As conexões de menor magnitude foram progressivamente desativadas por meio de máscaras binárias, impedindo sua reativação durante o retreinamento.

Os vieses não foram submetidos à poda.

### Níveis de esparsidade

| Esparsidade | Pesos ativos | Pesos desativados |
|---|---:|---:|
| 0% | 4.000 | 0 |
| 25% | 3.000 | 1.000 |
| 50% | 2.000 | 2.000 |
| 75% | 1.000 | 3.000 |
| 90% | 400 | 3.600 |
| 95% | 200 | 3.800 |
| 97% | 120 | 3.880 |

### Estratégias avaliadas

#### 1. Continuação do treinamento

Preservação dos valores dos pesos e vieses aprendidos anteriormente, seguida pelo retreinamento das conexões remanescentes.

#### 2. Restauração dos pesos iniciais

Restauração dos pesos sobreviventes e dos vieses aos respectivos valores anteriores ao treinamento da rede original.

#### 3. Reinicialização aleatória

Atribuição de novos valores aleatórios aos pesos preservados pela máscara de poda, mantendo os vieses iniciais.

As três estratégias utilizaram a mesma máscara de poda em cada trajetória e nível de esparsidade, permitindo uma comparação controlada.

A estratégia de continuação do treinamento foi utilizada para determinar o avanço da poda iterativa.

## Principais resultados

### Desempenho da rede original

| Métrica | Resultado |
|---|---:|
| Melhor época | 11 |
| Acurácia no treinamento | 98,24% |
| Acurácia na validação | 98,25% |
| F1-score na validação | 0,9767 |
| Acurácia no teste | 99,12% |
| F1-score no teste | 0,9880 |

A meta de recuperação foi estabelecida considerando uma perda máxima de dois pontos percentuais em relação à acurácia original na validação, correspondendo a aproximadamente 96,25%.

### Comparação das estratégias com 97% de esparsidade

| Métrica | Continuação | Restauração | Reinicialização aleatória |
|---|---:|---:|---:|
| Acurácia média na validação | 96,49% | 96,14% | 95,44% |
| Acurácia média no teste | 97,37% | 97,37% | 96,49% |
| F1-score médio no teste | 0,9630 | 0,9630 | 0,9521 |
| Média de épocas para recuperação | 46,6 | 94,0 | 72,0 |
| Taxa de recuperação | 100% | 60% | 60% |
| Pesos ativos | 120 | 120 | 120 |

> As métricas de desempenho referem-se aos melhores checkpoints selecionados pelo desempenho no conjunto de validação. A média de épocas para recuperação considera exclusivamente as execuções bem-sucedidas.

### Taxa de recuperação

| Esparsidade | Continuação | Restauração | Reinicialização aleatória |
|---|---:|---:|---:|
| 25% | 100% | 100% | 100% |
| 50% | 100% | 100% | 100% |
| 75% | 100% | 100% | 100% |
| 90% | 100% | 100% | 80% |
| 95% | 100% | 100% | 60% |
| 97% | 100% | 60% | 60% |

## Visualização dos resultados experimentais

### Evolução da acurácia da rede original

![Acurácia da rede original](figuras/acuracia_modelo_original.png)

O gráfico apresenta a evolução da acurácia nos conjuntos de treinamento e validação durante as 100 épocas de treinamento da rede original.

### Desempenho no conjunto de validação

![Acurácia na validação](figuras/acuracia_validacao.png)

Comparação das médias das melhores acurácias de validação obtidas pelas três estratégias de recuperação em diferentes níveis de esparsidade.

### Desempenho no conjunto de teste

![Acurácia no teste](figuras/acuracia_teste.png)

Mesmo com 97% de esparsidade, as estratégias de continuação e restauração dos pesos iniciais alcançaram acurácia média de 97,37%.

### Épocas necessárias para recuperação

![Épocas para recuperação](figuras/epocas_recuperacao.png)

O esforço necessário para recuperação do desempenho não apresentou uma relação necessariamente proporcional ao aumento da esparsidade.

A média considera exclusivamente as execuções que atingiram a meta de recuperação.

### Taxa de recuperação

![Taxa de recuperação](figuras/taxa_recuperacao.png)

A estratégia de continuação do treinamento atingiu a meta de recuperação em todas as suas 30 execuções experimentais.

### Curvas de recuperação com 90% de esparsidade

![Recuperação com 90% de esparsidade](figuras/curva_recuperacao_90.png)

Evolução da acurácia média das três estratégias durante o retreinamento, mantendo apenas 400 pesos ativos.

### Curvas de recuperação com 97% de esparsidade

![Recuperação com 97% de esparsidade](figuras/curva_recuperacao_97.png)

Com apenas 120 pesos ativos, as estratégias apresentaram diferenças na velocidade de aprendizagem, na capacidade de recuperação e na variabilidade dos resultados.

---

*Fonte dos gráficos: elaborados pelos autores a partir dos resultados experimentais (2026).*

## Principais descobertas

- Foi possível desativar 97% dos pesos da rede, mantendo somente 120 dos 4.000 pesos originais, além dos 97 vieses.
- As estratégias de continuação e restauração alcançaram acurácia média de 97,37% no teste, com uma redução de aproximadamente 1,75 ponto percentual em relação à rede original.
- A estratégia de continuação atingiu a meta de recuperação em todas as suas 30 execuções.
- O esforço necessário para recuperação não aumentou proporcionalmente à esparsidade.
- A reinicialização aleatória apresentou maior variabilidade nos resultados em níveis elevados de esparsidade.
- O prolongamento do retreinamento nem sempre favoreceu a capacidade de generalização.
- Os resultados apresentam convergência parcial com a Hipótese do Bilhete de Loteria.

## Tecnologias utilizadas

- Python
- PyTorch
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Google Colab
- GitHub

## Estrutura do repositório

```text
poda-de-redes-neurais-pequenas/
│
├── README.md
├── 01_experimentos_poda_mlp.ipynb
├── 02_geracao_tabelas.ipynb
├── resultados_poda_mlp.zip
│
└── figuras/
    ├── acuracia_modelo_original.png
    ├── acuracia_validacao.png
    ├── acuracia_teste.png
    ├── epocas_recuperacao.png
    ├── taxa_recuperacao.png
    ├── curva_recuperacao_90.png
    └── curva_recuperacao_97.png
```

| Arquivo ou diretório | Descrição |
|---|---|
| `01_experimentos_poda_mlp.ipynb` | Implementação da rede neural, pré-processamento, poda, retreinamento, avaliação e geração dos gráficos experimentais. |
| `02_geracao_tabelas.ipynb` | Implementação da geração das quatro tabelas e do quadro utilizados no artigo científico. |
| `resultados_poda_mlp.zip` | Arquivos CSV, históricos de treinamento, checkpoints e figuras produzidos durante os experimentos. |
| `figuras/` | Gráficos experimentais disponibilizados para visualização direta no README. |
| `README.md` | Documentação geral do projeto. |
## Como executar

Os notebooks foram desenvolvidos no Google Colab, utilizando exclusivamente processamento em CPU.

### Executar os experimentos

1. Acesse o [Google Colab](https://colab.research.google.com/).
2. Abra o notebook `01_experimentos_poda_mlp.ipynb`.
3. Configure o ambiente de execução para CPU.
4. Execute as células sequencialmente.
5. Aguarde a conclusão dos experimentos.
6. Baixe o arquivo `resultados_poda_mlp.zip` gerado ao final da execução.

### Gerar as tabelas e o quadro

1. Abra o notebook `02_geracao_tabelas.ipynb` no Google Colab.
2. Execute as células na ordem apresentada.
3. Quando solicitado, carregue o arquivo `resultados_poda_mlp.zip`.
4. As tabelas e o quadro serão gerados na pasta `tabelas/`.
5. Baixe as imagens produzidas em formato PNG, com resolução de 600 DPI.

Caso o arquivo ZIP dos resultados originais esteja disponível, não será necessário executar novamente os experimentos para gerar as tabelas de resultados.

## Limitações da pesquisa

- Utilização de uma única arquitetura de rede neural.
- Utilização de um único conjunto de dados.
- Compartilhamento do modelo original entre as trajetórias experimentais.
- Quantidade reduzida de amostras nos conjuntos de validação e teste.
- Utilização exclusiva da poda não estruturada.
- Limite experimental de 97% de esparsidade.

A redução da quantidade de pesos ativos não implica necessariamente ganhos efetivos de memória, armazenamento ou tempo de inferência, uma vez que esses aspectos não foram mensurados.

Os resultados também não representam uma comprovação integral da Hipótese do Bilhete de Loteria.

## Trabalhos futuros

- Investigar níveis de esparsidade superiores a 97%.
- Avaliar diferentes arquiteturas e conjuntos de dados.
- Investigar diferentes inicializações independentes do modelo original.
- Comparar técnicas de poda estruturada e não estruturada.
- Avaliar ganhos efetivos de memória e tempo de inferência.
- Investigar métodos de poda fundamentados em inteligência artificial explicável, como o DeepLIFT.
- Comparar redes podadas com arquiteturas originalmente menores.

## Referências bibliográficas

- DOUZANDEH ZENOOZI et al. (2026). [Inference and training efficiency in pruned multilayer perceptron networks](https://doi.org/10.1371/journal.pcsy.0000095).

- FRANKLE, J.; CARBIN, M. (2019). [The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks](https://arxiv.org/abs/1803.03635).

- GOODFELLOW, I.; BENGIO, Y.; COURVILLE, A. (2016). [Deep Learning](https://www.deeplearningbook.org/).

- HAN et al. (2015). [Learning both Weights and Connections for Efficient Neural Network](https://arxiv.org/abs/1506.02626).

- MAGALHÃES, W. F. (2021). [Poda estruturada de redes neurais convolucionais e a hipótese do bilhete de loteria](https://dspace.sti.ufcg.edu.br/handle/riufcg/25035).

- RENDA, A.; FRANKLE, J.; CARBIN, M. (2020). [Comparing Rewinding and Fine-tuning in Neural Network Pruning](https://arxiv.org/abs/2003.02389).

- WOLBERG et al. (1993). [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B).

## Considerações finais

Os resultados obtidos fornecem evidências experimentais sobre a existência de redundância em redes neurais de pequeno porte e demonstram a importância das estratégias de retreinamento e inicialização dos pesos na recuperação do desempenho.

O projeto possui caráter acadêmico, experimental e exploratório.

---

**Instituto Federal de Educação, Ciência e Tecnologia do Ceará — IFCE**

**Campus Aracati | Bacharelado em Ciência da Computação**

**Disciplina de Inteligência Artificial — 2026**
