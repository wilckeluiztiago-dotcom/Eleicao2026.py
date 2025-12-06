import numpy as np

class Inicializador:
    def inicializar(self, shape):
        raise NotImplementedError

class Xavier(Inicializador):
    """Inicialização Xavier/Glorot para Sigmoid/Tanh"""
    def inicializar(self, shape):
        limite = np.sqrt(6 / (shape[0] + shape[1]))
        return np.random.uniform(-limite, limite, shape)

class HeNormal(Inicializador):
    """Inicialização He para ReLU"""
    def inicializar(self, shape):
        std = np.sqrt(2 / shape[0])
        return np.random.randn(*shape) * std

class AleatorioSimples(Inicializador):
    def inicializar(self, shape):
        return np.random.randn(*shape) * 0.01
