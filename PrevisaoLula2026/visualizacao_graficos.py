import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
from config import OUTPUT_DIR
from utils import log_info

class Visualizador:
    def __init__(self):
        sns.set_theme(style="whitegrid")
        
    def plotar_distribuicao_monte_carlo(self, dados, filename='distribuicao_vitoria.png'):
        """Plota histograma e KDE da distribuição de probabilidades."""
        plt.figure(figsize=(10, 6))
        sns.histplot(dados, kde=True, color='darkred', bins=50)
        plt.axvline(0.5, color='black', linestyle='--', label='Limiar de Vitória (50%)')
        plt.axvline(np.mean(dados), color='blue', linestyle='-', label=f'Média ({np.mean(dados):.2f})')
        
        plt.title('Distribuição de Probabilidade de Vitória - Lula 2026 (Monte Carlo)', fontsize=14)
        plt.xlabel('Probabilidade de Vitória', fontsize=12)
        plt.ylabel('Frequência', fontsize=12)
        plt.legend()
        
        path = os.path.join(OUTPUT_DIR, filename)
        plt.savefig(path, dpi=300)
        plt.close()
        log_info(f"Gráfico salvo: {path}")
        return path
        
    def plotar_evolucao_treinamento(self, historico, filename='evolucao_treino.png'):
        """Plota a perda ao longo das épocas."""
        plt.figure(figsize=(10, 6))
        for modelo, losses in historico.items():
            plt.plot(losses, label=f'Loss {modelo.upper()}')
            
        plt.title('Evolução do Treinamento das Redes Neurais', fontsize=14)
        plt.xlabel('Épocas', fontsize=12)
        plt.ylabel('Loss (Erro)', fontsize=12)
        plt.yscale('log')
        plt.legend()
        
        path = os.path.join(OUTPUT_DIR, filename)
        plt.savefig(path, dpi=300)
        plt.close()
        log_info(f"Gráfico salvo: {path}")
        return path
