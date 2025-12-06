import numpy as np
from .tensor_base import Tensor
from .inicializadores import HeNormal, Xavier

class CamadaDensa:
    def __init__(self, entrada_dim, saida_dim, ativacao=None, inicializador=None):
        self.entrada_dim = entrada_dim
        self.saida_dim = saida_dim
        self.ativacao = ativacao
        
        if inicializador is None:
            self.inicializador = HeNormal()
        else:
            self.inicializador = inicializador
            
        # Inicialização de pesos e viés
        self.pesos = self.inicializador.inicializar((entrada_dim, saida_dim))
        self.vies = np.zeros((1, saida_dim))
        
        # Cache para backpropagation
        self.entrada_cache = None
        self.z_cache = None
        
        # Gradientes
        self.grad_pesos = np.zeros_like(self.pesos)
        self.grad_vies = np.zeros_like(self.vies)

    def forward(self, x):
        self.entrada_cache = x
        # Z = X . W + b
        self.z_cache = np.dot(x, self.pesos) + self.vies
        
        if self.ativacao:
            return self.ativacao.forward(self.z_cache)
        return self.z_cache

    def backward(self, grad_saida):
        # Se houver ativação, passar gradiente pela derivada da ativação
        if self.ativacao:
            grad_saida = grad_saida * self.ativacao.derivada(self.z_cache)
            
        # Gradientes para pesos e viés
        # dW = X.T . dZ
        self.grad_pesos = np.dot(self.entrada_cache.T, grad_saida)
        # db = sum(dZ)
        self.grad_vies = np.sum(grad_saida, axis=0, keepdims=True)
        
        # Gradiente para a camada anterior
        # dX = dZ . W.T
        grad_entrada = np.dot(grad_saida, self.pesos.T)
        return grad_entrada
