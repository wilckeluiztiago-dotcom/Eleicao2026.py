import numpy as np
from utils import log_info

class PrevisorEleitoral:
    def __init__(self, modelos):
        self.modelos = modelos # dict com instâncias dos modelos
        
    def prever_probabilidade_lula(self, dados_input):
        """
        Gera uma probabilidade base combinando os modelos.
        dados_input: {'eco': X_eco, 'factors': X_factors, 'demo': X_demo}
        """
        # Previsão Econômica (LSTM)
        # Assume que o modelo prevê um índice de favorabilidade econômica (0-1)
        pred_eco = self.modelos['lstm'].forward(dados_input['eco'])
        fator_eco = np.mean(pred_eco)
        
        # Previsão baseada em Fatores (Atenção)
        pred_factors = self.modelos['atencao'].forward(dados_input['factors'])
        fator_pol = np.mean(pred_factors)
        
        # Previsão Demográfica (Denso)
        pred_demo = self.modelos['denso'].forward(dados_input['demo'])
        fator_soc = np.mean(pred_demo)
        
        # Combinação ponderada (Ensemble simples)
        # Pesos podem ser aprendidos ou definidos por especialistas
        w_eco = 0.4
        w_pol = 0.4
        w_soc = 0.2
        
        prob_final = (w_eco * fator_eco) + (w_pol * fator_pol) + (w_soc * fator_soc)
        
        # Garantir intervalo [0, 1]
        return np.clip(prob_final, 0, 1)
