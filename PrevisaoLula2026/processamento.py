import numpy as np
from utils import log_info

class ProcessadorDados:
    def __init__(self):
        pass
        
    def normalizar(self, dados):
        """Normaliza dados para intervalo [0, 1] ou padroniza (mean=0, std=1)."""
        mean = np.mean(dados)
        std = np.std(dados)
        if std == 0:
            return dados - mean
        return (dados - mean) / std
    
    def preparar_sequencias(self, dados, janela_tempo=12):
        """
        Transforma série temporal em sequências para LSTM.
        X: (amostras, janela_tempo, features)
        y: (amostras, target)
        """
        X, y = [], []
        for i in range(len(dados) - janela_tempo):
            X.append(dados[i:(i + janela_tempo)])
            y.append(dados[i + janela_tempo])
            
        return np.array(X), np.array(y)
    
    def combinar_fontes(self, eco, soc, pesq):
        """
        Combina dados de diferentes fontes em um único dataset alinhado.
        Assume que todos têm o mesmo comprimento para simplificação neste exemplo.
        """
        log_info("Combinando fontes de dados...")
        # Pegar o menor comprimento comum
        min_len = min(len(eco['pib']), len(soc['desemprego']))
        
        # Features: PIB, Inflação, Dólar, Desemprego, Bolsa Família
        features = np.column_stack((
            eco['pib'][-min_len:],
            eco['inflacao'][-min_len:],
            eco['dolar'][-min_len:],
            soc['desemprego'][-min_len:],
            soc['bolsa_familia'][-min_len:]
        ))
        
        return features
