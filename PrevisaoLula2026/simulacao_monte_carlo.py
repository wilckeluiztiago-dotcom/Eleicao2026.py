import numpy as np
from config import NUM_SIMULACOES_MONTE_CARLO
from utils import log_info

class SimulacaoMonteCarlo:
    def __init__(self, previsor):
        self.previsor = previsor
        
    def executar(self, dados_base):
        """
        Executa milhares de simulações perturbando os dados de entrada.
        Retorna array com probabilidades de vitória em cada cenário.
        """
        log_info(f"Iniciando {NUM_SIMULACOES_MONTE_CARLO} simulações de Monte Carlo...")
        
        resultados = []
        
        # Dados base
        X_eco = dados_base['eco']
        X_factors = dados_base['factors']
        X_demo = dados_base['demo']
        
        for i in range(NUM_SIMULACOES_MONTE_CARLO):
            # Perturbação Estocástica (Ruído)
            # Simula incerteza nos dados econômicos e pesquisas
            ruido_eco = np.random.normal(0, 0.05, X_eco.shape)
            ruido_pol = np.random.normal(0, 0.08, X_factors.shape) # Maior incerteza política
            
            X_eco_sim = X_eco + ruido_eco
            X_factors_sim = X_factors + ruido_pol
            # Demografia varia menos
            X_demo_sim = X_demo + np.random.normal(0, 0.01, X_demo.shape)
            
            dados_sim = {
                'eco': X_eco_sim,
                'factors': X_factors_sim,
                'demo': X_demo_sim
            }
            
            prob = self.previsor.prever_probabilidade_lula(dados_sim)
            resultados.append(prob)
            
        return np.array(resultados)
