import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from bibliotecas.tensor_base import Tensor
from bibliotecas.camadas_densas import CamadaDensa
from bibliotecas.camadas_recorrentes import LSTM, GRU
from bibliotecas.mecanismo_atencao import AutoAtencao
from bibliotecas.ativacoes import ReLU, Sigmoid, Tanh, Softmax
from bibliotecas.funcoes_perda import MSE, CrossEntropy
from bibliotecas.otimizadores import Adam, SGD

class ModeloBase:
    def __init__(self):
        self.camadas = []
        self.loss_fn = None
        self.optimizer = None
        
    def adicionar_camada(self, camada):
        self.camadas.append(camada)
        
    def compilar(self, loss_fn, optimizer):
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        
    def forward(self, x):
        out = x
        for camada in self.camadas:
            out = camada.forward(out)
        return out
        
    def backward(self, grad_loss):
        grad = grad_loss
        for camada in reversed(self.camadas):
            grad = camada.backward(grad)
        return grad
        
    def step(self):
        for camada in self.camadas:
            # Otimizadores geralmente atualizam pesos internamente se tiverem referência à camada
            # ou passamos a camada para o otimizador
            self.optimizer.step(camada)
