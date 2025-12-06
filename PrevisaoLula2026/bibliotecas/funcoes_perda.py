import numpy as np

class FuncaoPerda:
    def calcular(self, y_pred, y_true):
        raise NotImplementedError
    
    def derivada(self, y_pred, y_true):
        raise NotImplementedError

class MSE(FuncaoPerda):
    """Mean Squared Error"""
    def calcular(self, y_pred, y_true):
        return np.mean((y_pred - y_true) ** 2)
    
    def derivada(self, y_pred, y_true):
        return 2 * (y_pred - y_true) / y_true.size

class MAE(FuncaoPerda):
    """Mean Absolute Error"""
    def calcular(self, y_pred, y_true):
        return np.mean(np.abs(y_pred - y_true))
    
    def derivada(self, y_pred, y_true):
        return np.sign(y_pred - y_true) / y_true.size

class HuberLoss(FuncaoPerda):
    def __init__(self, delta=1.0):
        self.delta = delta

    def calcular(self, y_pred, y_true):
        erro = y_true - y_pred
        is_small_error = np.abs(erro) <= self.delta
        squared_loss = 0.5 * erro ** 2
        linear_loss = self.delta * (np.abs(erro) - 0.5 * self.delta)
        return np.mean(np.where(is_small_error, squared_loss, linear_loss))

    def derivada(self, y_pred, y_true):
        erro = y_pred - y_true
        is_small_error = np.abs(erro) <= self.delta
        return np.where(is_small_error, erro, self.delta * np.sign(erro)) / y_true.size

class CrossEntropy(FuncaoPerda):
    """Binary Cross Entropy (simplificada para 1 saída)"""
    def calcular(self, y_pred, y_true):
        # Clip para evitar log(0)
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    
    def derivada(self, y_pred, y_true):
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return (y_pred - y_true) / (y_pred * (1 - y_pred)) / y_true.size

