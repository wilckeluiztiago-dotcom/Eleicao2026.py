import numpy as np

class Dropout:
    def __init__(self, taxa=0.5):
        self.taxa = taxa
        self.mascara = None

    def forward(self, x, treinando=True):
        if not treinando:
            return x
        self.mascara = np.random.binomial(1, 1 - self.taxa, size=x.shape) / (1 - self.taxa)
        return x * self.mascara

    def backward(self, grad_saida):
        return grad_saida * self.mascara

class BatchNormalization:
    def __init__(self, dim, epsilon=1e-8, momentum=0.9):
        self.epsilon = epsilon
        self.momentum = momentum
        self.gamma = np.ones((1, dim))
        self.beta = np.zeros((1, dim))
        self.media_movel = np.zeros((1, dim))
        self.var_movel = np.ones((1, dim))
        self.cache = None

    def forward(self, x, treinando=True):
        if treinando:
            media = np.mean(x, axis=0, keepdims=True)
            var = np.var(x, axis=0, keepdims=True)
            
            x_norm = (x - media) / np.sqrt(var + self.epsilon)
            saida = self.gamma * x_norm + self.beta
            
            # Atualizar médias móveis
            self.media_movel = self.momentum * self.media_movel + (1 - self.momentum) * media
            self.var_movel = self.momentum * self.var_movel + (1 - self.momentum) * var
            
            self.cache = (x, x_norm, media, var)
            return saida
        else:
            x_norm = (x - self.media_movel) / np.sqrt(self.var_movel + self.epsilon)
            return self.gamma * x_norm + self.beta
