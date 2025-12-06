import numpy as np
from scipy import stats
from utils import formatar_numero

class AnaliseEstatistica:
    def __init__(self):
        pass
        
    def analisar_distribuicao(self, dados):
        """
        Calcula estatísticas descritivas com alta precisão.
        dados: array de probabilidades (Monte Carlo)
        """
        media = np.mean(dados)
        mediana = np.median(dados)
        desvio_padrao = np.std(dados)
        minimo = np.min(dados)
        maximo = np.max(dados)
        
        # Intervalo de Confiança 95%
        ic_inf = np.percentile(dados, 2.5)
        ic_sup = np.percentile(dados, 97.5)
        
        # Probabilidade de Vitória (> 50%)
        prob_vitoria = np.mean(dados > 0.5)
        
        return {
            'media': media,
            'mediana': mediana,
            'std': desvio_padrao,
            'min': minimo,
            'max': maximo,
            'ic_95_inf': ic_inf,
            'ic_95_sup': ic_sup,
            'prob_vitoria': prob_vitoria
        }
        
    def formatar_relatorio(self, stats_dict):
        """Formata os resultados para exibição."""
        texto = f"""
        === Análise Estatística Avançada ===
        Probabilidade de Vitória: {stats_dict['prob_vitoria']*100:.2f}%
        
        Média: {formatar_numero(stats_dict['media'])}
        Mediana: {formatar_numero(stats_dict['mediana'])}
        Desvio Padrão: {formatar_numero(stats_dict['std'])}
        
        Intervalo de Confiança (95%):
        [{formatar_numero(stats_dict['ic_95_inf'])} - {formatar_numero(stats_dict['ic_95_sup'])}]
        
        Range:
        Min: {formatar_numero(stats_dict['min'])}
        Max: {formatar_numero(stats_dict['max'])}
        """
        return texto
