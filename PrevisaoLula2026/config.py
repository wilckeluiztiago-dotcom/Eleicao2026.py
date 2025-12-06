import os

# Configurações Gerais
PROJETO_NOME = "PrevisaoLula2026"
AUTOR = "Luiz Tiago Wilcke"
VERSAO = "1.0.0"

# Caminhos
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'dados')
OUTPUT_DIR = os.path.join(BASE_DIR, 'saida')

# Hiperparâmetros da Rede Neural
LEARNING_RATE = 0.001
EPOCHS = 100
BATCH_SIZE = 32
HIDDEN_DIM = 64
EMBEDDING_DIM = 32

# Simulação
NUM_SIMULACOES_MONTE_CARLO = 10000
PRECISAO_DECIMAIS = 8

# Datas
DATA_ELEICAO = "2026-10-04"
