import numpy as np
from utils import log_info

class DadosEconomia:
    def __init__(self):
        self.dados = {}
        
    def carregar_dados_historicos(self):
        """
        Simula o carregamento de dados históricos de 2000 a 2025.
        Retorna arrays numpy com dados mensais.
        """
        log_info("Carregando dados econômicos históricos...")
        
        # Simulação de dados (meses de 2000 a 2025 = 25 * 12 = 300 meses)
        meses = 300
        
        # PIB (crescimento mensal simulado)
        self.dados['pib'] = np.random.normal(0.002, 0.01, meses) # Média 0.2% ao mês
        
        # Inflação (IPCA mensal simulado)
        self.dados['inflacao'] = np.random.normal(0.005, 0.002, meses) # Média 0.5% ao mês
        
        # Dólar (Variação mensal simulada)
        self.dados['dolar'] = np.random.normal(0.0, 0.02, meses) # Variação em torno de 0
        
        return self.dados

    def obter_projecoes_2026(self):
        """Gera projeções baseadas em tendências para 2026."""
        log_info("Gerando projeções econômicas para 2026...")
        meses_futuros = 12 # Até a eleição
        
        projecoes = {
            'pib': np.random.normal(0.002, 0.01, meses_futuros),
            'inflacao': np.random.normal(0.004, 0.001, meses_futuros),
            'dolar': np.random.normal(0.001, 0.015, meses_futuros)
        }
        return projecoes
