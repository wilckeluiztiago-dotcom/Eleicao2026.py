import numpy as np

class Otimizador:
    def step(self, camada):
        raise NotImplementedError

class SGD(Otimizador):
    def __init__(self, taxa_aprendizado=0.01, momentum=0.0):
        self.lr = taxa_aprendizado
        self.momentum = momentum
        self.velocidade_w = {}
        self.velocidade_b = {}

    def step(self, camada):
        # Inicializa velocidade se não existir
        if camada not in self.velocidade_w:
            self.velocidade_w[camada] = np.zeros_like(camada.pesos)
            self.velocidade_b[camada] = np.zeros_like(camada.vies)
            
        # Atualiza velocidade
        self.velocidade_w[camada] = self.momentum * self.velocidade_w[camada] - self.lr * camada.grad_pesos
        self.velocidade_b[camada] = self.momentum * self.velocidade_b[camada] - self.lr * camada.grad_vies
        
        # Atualiza pesos
        camada.pesos += self.velocidade_w[camada]
        camada.vies += self.velocidade_b[camada]

class Adam(Otimizador):
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m_w = {}
        self.v_w = {}
        self.m_b = {}
        self.v_b = {}
        self.t = 0

    def step(self, camada):
        # Identificar parâmetros baseados no tipo de camada ou atributos
        params = []
        if hasattr(camada, 'pesos'): # Densa, Convolucao
            params.append(('pesos', 'vies'))
        
        if hasattr(camada, 'Wf'): # LSTM
            params.append(('Wf', 'bf'))
            params.append(('Wi', 'bi'))
            params.append(('Wc', 'bc'))
            params.append(('Wo', 'bo'))
            
        if hasattr(camada, 'Wz'): # GRU
            params.append(('Wz', 'bz'))
            params.append(('Wr', 'br'))
            params.append(('Wh', 'bh'))
            
        if hasattr(camada, 'Wq'): # AutoAtencao
            # Atenção não tem viés na implementação atual
            params.append(('Wq', None))
            params.append(('Wk', None))
            params.append(('Wv', None))
            
        for p_name, b_name in params:
            self._update_param(camada, p_name)
            if b_name:
                self._update_param(camada, b_name)

    def _update_param(self, camada, param_name):
        param = getattr(camada, param_name)
        grad = getattr(camada, f"grad_{param_name}")
        
        # Chave única para o parâmetro no otimizador
        key = (id(camada), param_name)
        
        if key not in self.m_w:
            self.m_w[key] = np.zeros_like(param)
            self.v_w[key] = np.zeros_like(param)
            
        self.t += 1 # Incremento global ou por parâmetro? Global é ok.
        
        # Adam update
        self.m_w[key] = self.beta1 * self.m_w[key] + (1 - self.beta1) * grad
        self.v_w[key] = self.beta2 * self.v_w[key] + (1 - self.beta2) * (grad ** 2)
        
        m_hat = self.m_w[key] / (1 - self.beta1 ** self.t)
        v_hat = self.v_w[key] / (1 - self.beta2 ** self.t)
        
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
