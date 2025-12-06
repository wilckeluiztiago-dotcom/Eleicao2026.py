import numpy as np

class Tensor:
    """
    Classe base para manipulação de tensores no Modelo Climático Neural.
    Envolve operações do NumPy para facilitar o rastreamento de gradientes futuramente (se necessário)
    e padronizar tipos de dados.
    """
    def __init__(self, dados, requer_grad=False):
        self.dados = np.array(dados, dtype=np.float64)
        self.requer_grad = requer_grad
        self.grad = None
        if requer_grad:
            self.zerar_grad()

    def zerar_grad(self):
        self.grad = np.zeros_like(self.dados)

    def __repr__(self):
        return f"Tensor({self.dados}, requer_grad={self.requer_grad})"

    # Operações básicas
    def __add__(self, outro):
        return Tensor(self.dados + (outro.dados if isinstance(outro, Tensor) else outro))

    def __mul__(self, outro):
        return Tensor(self.dados * (outro.dados if isinstance(outro, Tensor) else outro))

    def matmul(self, outro):
        return Tensor(np.dot(self.dados, outro.dados if isinstance(outro, Tensor) else outro))

    @property
    def shape(self):
        return self.dados.shape

    @property
    def T(self):
        return Tensor(self.dados.T)
