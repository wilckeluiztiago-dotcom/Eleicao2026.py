import numpy as np
from utils import log_info

class DadosPesquisas:
    def __init__(self):
        self.historico_pesquisas = []
        
    def carregar_pesquisas(self):
        """
        Carrega histórico de pesquisas eleitorais (simulado).
        Foca na aprovação do governo como proxy para intenção de voto antes da campanha.
        """
        log_info("Carregando dados de pesquisas eleitorais...")
        
        # Simula aprovação do governo Lula III (jan/2023 a dez/2025) -> 36 meses
        meses = 36
        # Tendência base + ruído
        tendencia = np.linspace(0.48, 0.45, meses) # Começa 48%, cai levemente
        ruido = np.random.normal(0, 0.02, meses)
        aprovacao = tendencia + ruido
        
        self.historico_pesquisas = aprovacao
        return aprovacao

    def simular_cenarios_2026(self):
        """Simula cenários de intenção de voto para 2026."""
        # Cenário Base: Lula vs Oposição
        # Lula: ~40-45%, Oposição: ~35-40%, Indecisos/Brancos: Resto
        lula_base = 0.42
        oposicao_base = 0.38
        
        return {
            'lula': lula_base,
            'oposicao': oposicao_base
        }
