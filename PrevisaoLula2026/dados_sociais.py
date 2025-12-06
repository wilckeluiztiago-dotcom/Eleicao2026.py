import numpy as np
from utils import log_info

class DadosSociais:
    def __init__(self):
        self.dados = {}
        
    def carregar_indicadores_sociais(self):
        """
        Carrega indicadores sociais relevantes.
        """
        log_info("Carregando indicadores sociais...")
        
        meses = 300
        
        # Taxa de Desemprego (simulada, tendência de queda recente)
        desemprego_base = np.linspace(0.12, 0.08, meses) # De 12% para 8%
        ruido = np.random.normal(0, 0.005, meses)
        self.dados['desemprego'] = desemprego_base + ruido
        
        # Cobertura Bolsa Família (normalizada 0-1)
        bolsa_familia = np.linspace(0.6, 0.9, meses) # Aumento de cobertura
        self.dados['bolsa_familia'] = bolsa_familia
        
        return self.dados
