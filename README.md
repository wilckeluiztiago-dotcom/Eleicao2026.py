# Previsão Lula 2026

## Sobre o Projeto

**Previsão Lula 2026** é um sistema de software avançado e complexo desenvolvido para prever a probabilidade de vitória do candidato Luiz Inácio Lula da Silva nas eleições presidenciais de 2026.

Este projeto utiliza uma abordagem multidisciplinar, combinando **Inteligência Artificial**, **Simulação de Monte Carlo** e **Análise Estatística Rigorosa** para processar dados econômicos, sociais e de pesquisas eleitorais.

O sistema foi construído sobre uma biblioteca de redes neurais personalizada, implementada do zero, demonstrando capacidade técnica avançada em Machine Learning e Engenharia de Software.

## Autor

**Luiz Tiago Wilcke**

---

## Funcionalidades Principais

### 1. Inteligência Artificial Avançada
O núcleo do sistema é composto por modelos de Deep Learning personalizados:
- **LSTM (Long Short-Term Memory)**: Para capturar dependências temporais em séries históricas de dados.
- **Mecanismo de Atenção (Attention Mechanism)**: Para focar nos indicadores mais relevantes (PIB, Inflação, Aprovação).
- **Redes Densas (Dense Networks)**: Para processamento e combinação de features complexas.

### 2. Simulação de Monte Carlo
Para ir além de uma simples estimativa pontual, o sistema executa **10.000 simulações de Monte Carlo**. Isso permite:
- Gerar uma distribuição de probabilidades robusta.
- Calcular intervalos de confiança de 95%.
- Avaliar cenários de "pior caso" e "melhor caso".

### 3. Análise Estatística de Alta Precisão
Todos os cálculos são realizados com precisão de 8 casas decimais, garantindo confiabilidade matemática. O módulo estatístico fornece:
- Média, Mediana e Desvio Padrão.
- Intervalos de Confiança.
- Análise de Distribuição.

### 4. Relatórios Automatizados
O sistema gera automaticamente um **Relatório PDF Completo**, contendo:
- Resumo executivo das previsões.
- Gráficos de alta resolução (Histogramas, Evolução do Treinamento).
- Dados técnicos detalhados.

## Estrutura do Projeto

O projeto é altamente modular, organizado da seguinte forma:

```
PrevisaoLula2026/
├── bibliotecas/            # Biblioteca de Redes Neurais Customizada
│   ├── ativacoes.py        # Funções de ativação (ReLU, Sigmoid, Tanh)
│   ├── camadas_densas.py   # Implementação de camadas densas
│   ├── camadas_recorrentes.py # Implementação de camadas LSTM/RNN
│   └── otimizadores.py     # Otimizadores (Adam, SGD)
├── dados/                  # Diretório de dados brutos e processados
├── saida/                  # Resultados gerados (PDFs, Gráficos)
├── analise_estatistica.py  # Módulo de estatística avançada
├── config.py               # Configurações globais e hiperparâmetros
├── main.py                 # Ponto de entrada principal do sistema
├── modelo_lstm.py          # Definição da arquitetura LSTM
├── modelo_atencao.py       # Definição do mecanismo de atenção
├── simulacao_monte_carlo.py# Motor de simulação estocástica
├── visualizacao_graficos.py# Gerador de gráficos (Matplotlib/Seaborn)
└── relatorio_pdf.py        # Gerador de relatórios PDF
```

## Instalação e Requisitos

O projeto requer **Python 3.8+** e as seguintes bibliotecas:

```bash
pip install numpy matplotlib seaborn reportlab
```

## Como Executar

Para iniciar a simulação completa, treinar as redes neurais e gerar o relatório, execute o arquivo principal:

```bash
python main.py
```

Após a execução, o relatório final estará disponível na pasta `saida/` como `Relatorio_Previsao_Lula_2026.pdf`.

---
*Desenvolvido por Luiz Tiago Wilcke - 2025*
