import numpy as np
from .ativacoes import Sigmoid

class AutoAtencao:
    def __init__(self, dim_entrada):
        self.dim = dim_entrada
        # Matrizes de peso para Query, Key, Value
        self.Wq = np.random.randn(dim_entrada, dim_entrada) * 0.01
        self.Wk = np.random.randn(dim_entrada, dim_entrada) * 0.01
        self.Wv = np.random.randn(dim_entrada, dim_entrada) * 0.01
        
        # Gradientes
        self.grad_Wq = None
        self.grad_Wk = None
        self.grad_Wv = None
        
    def softmax(self, x):
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / np.sum(e_x, axis=-1, keepdims=True)

    def forward(self, x):
        # x shape: (batch, seq_len, dim)
        self.x = x
        
        Q = np.dot(x, self.Wq)
        K = np.dot(x, self.Wk)
        V = np.dot(x, self.Wv)
        
        # Scores de atenção: Q . K^T / sqrt(dim)
        scores = np.matmul(Q, K.transpose(0, 2, 1)) / np.sqrt(self.dim)
        
        # Pesos de atenção
        pesos_atencao = self.softmax(scores)
        
        # Saída ponderada: pesos . V
        saida = np.matmul(pesos_atencao, V)
        
        # Cache
        self.cache = (Q, K, V, scores, pesos_atencao)
        
        return saida, pesos_atencao

    def backward(self, grad_saida):
        # grad_saida: (batch, seq_len, dim)
        Q, K, V, scores, pesos_atencao = self.cache
        
        # dV = pesos_atencao^T . grad_saida
        # (batch, seq, seq)^T . (batch, seq, dim) -> (batch, seq, dim)
        dV = np.matmul(pesos_atencao.transpose(0, 2, 1), grad_saida)
        
        # d_pesos_atencao = grad_saida . V^T
        # (batch, seq, dim) . (batch, seq, dim)^T -> (batch, seq, seq)
        d_pesos_atencao = np.matmul(grad_saida, V.transpose(0, 2, 1))
        
        # Backprop através do Softmax
        # d_scores = d_pesos_atencao * (pesos_atencao * (1 - pesos_atencao)) ? NÃO, é mais complexo para matriz
        # Para softmax por linha: dS_ij = P_ij * (dP_ij - sum_k(dP_ik * P_ik))
        # Implementação vetorizada eficiente:
        d_scores = pesos_atencao * (d_pesos_atencao - np.sum(d_pesos_atencao * pesos_atencao, axis=-1, keepdims=True))
        d_scores /= np.sqrt(self.dim)
        
        # dQ = d_scores . K
        dQ = np.matmul(d_scores, K)
        
        # dK = d_scores^T . Q
        dK = np.matmul(d_scores.transpose(0, 2, 1), Q)
        
        # Gradientes dos pesos
        # dWq = x^T . dQ
        self.grad_Wq = np.matmul(self.x.transpose(0, 2, 1), dQ).sum(axis=0)
        self.grad_Wk = np.matmul(self.x.transpose(0, 2, 1), dK).sum(axis=0)
        self.grad_Wv = np.matmul(self.x.transpose(0, 2, 1), dV).sum(axis=0)
        
        # Gradiente da entrada
        # dx = dQ . Wq^T + dK . Wk^T + dV . Wv^T
        dx = (np.dot(dQ, self.Wq.T) + 
              np.dot(dK, self.Wk.T) + 
              np.dot(dV, self.Wv.T))
              
        return dx
