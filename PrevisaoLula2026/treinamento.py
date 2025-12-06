from utils import log_info
import numpy as np

class GerenciadorTreinamento:
    def __init__(self, modelo_lstm, modelo_atencao, modelo_denso):
        self.lstm = modelo_lstm
        self.atencao = modelo_atencao
        self.denso = modelo_denso
        
    def treinar_tudo(self, dados_dict):
        """
        Treina todos os modelos com os dados fornecidos.
        dados_dict: {'lstm': (X, y), 'atencao': (X, y), 'denso': (X, y)}
        """
        log_info("Iniciando treinamento dos modelos...")
        
        historico = {}
        
        # Treinar LSTM
        if 'lstm' in dados_dict:
            log_info("Treinando Modelo LSTM (Economia)...")
            X, y = dados_dict['lstm']
            loss_lstm = self.lstm.treinar(X, y, epocas=50)
            historico['lstm'] = loss_lstm
            
        # Treinar Atenção
        if 'atencao' in dados_dict:
            log_info("Treinando Modelo de Atenção (Fatores)...")
            X, y = dados_dict['atencao']
            # Loop manual para atenção pois a classe base não cobre tudo
            losses = []
            for epoch in range(50):
                y_pred = self.atencao.forward(X)
                loss = self.atencao.loss_fn.calcular(y_pred, y)
                grad = self.atencao.loss_fn.derivada(y_pred, y)
                self.atencao.backward(grad)
                self.atencao.step()
                losses.append(loss)
            historico['atencao'] = losses
            
        # Treinar Denso
        if 'denso' in dados_dict:
            log_info("Treinando Modelo Denso (Demografia)...")
            X, y = dados_dict['denso']
            # Loop manual simplificado
            losses = []
            for epoch in range(50):
                y_pred = self.denso.forward(X)
                loss = self.denso.loss_fn.calcular(y_pred, y)
                grad = self.denso.loss_fn.derivada(y_pred, y)
                self.denso.backward(grad)
                self.denso.step()
                losses.append(loss)
            historico['denso'] = losses
            
        return historico
