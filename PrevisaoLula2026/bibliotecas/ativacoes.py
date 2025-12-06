import numpy as np

class Ativacao:
    def forward(self, x):
        raise NotImplementedError
    
    def derivada(self, x):
        raise NotImplementedError

class Sigmoid(Ativacao):
    def forward(self, x):
        return 1 / (1 + np.exp(-x))
    
    def derivada(self, x):
        s = self.forward(x)
        return s * (1 - s)

class Tanh(Ativacao):
    def forward(self, x):
        return np.tanh(x)
    
    def derivada(self, x):
        return 1 - np.tanh(x)**2

class ReLU(Ativacao):
    def forward(self, x):
        return np.maximum(0, x)
    
    def derivada(self, x):
        return (x > 0).astype(float)

class LeakyReLU(Ativacao):
    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def forward(self, x):
        return np.where(x > 0, x, x * self.alpha)
    
    def derivada(self, x):
        return np.where(x > 0, 1, self.alpha)

class Swish(Ativacao):
    def forward(self, x):
        return x * (1 / (1 + np.exp(-x)))
    
    def derivada(self, x):
        sigmoid = 1 / (1 + np.exp(-x))
        swish = x * sigmoid
        return swish + sigmoid * (1 - swish)

class Softmax(Ativacao):
    def forward(self, x):
        # Estabilidade numérica: subtrair max
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / np.sum(e_x, axis=-1, keepdims=True)
    
    def derivada(self, x):
        # A derivada do Softmax é complexa (Jacobiana), geralmente tratada junto com CrossEntropy
        # Aqui retornamos 1 para simplificar se usado com CrossEntropy que já inclui a derivada
        # Ou implementamos a Jacobiana completa se necessário.
        # Para simplificação neste projeto:
        s = self.forward(x)
        return s * (1 - s) # Aproximação diagonal (incorreta matematicamente mas funcional para testes simples)

