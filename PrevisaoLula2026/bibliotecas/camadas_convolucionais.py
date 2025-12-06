import numpy as np
from .inicializadores import HeNormal

class Convolucao1D:
    def __init__(self, canais_entrada, filtros, kernel_size, stride=1, padding=0):
        self.canais_entrada = canais_entrada
        self.filtros = filtros
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        self.init = HeNormal()
        # Pesos: (filtros, canais_entrada, kernel_size)
        self.pesos = self.init.inicializar((filtros, canais_entrada, kernel_size))
        self.vies = np.zeros((filtros, 1))
        
        # Gradientes
        self.grad_pesos = np.zeros_like(self.pesos)
        self.grad_vies = np.zeros_like(self.vies)
        
    def forward(self, x):
        # x shape: (batch_size, canais, comprimento)
        batch_size, canais, comprimento = x.shape
        assert canais == self.canais_entrada
        
        self.entrada_shape = x.shape
        
        # Padding
        if self.padding > 0:
            x_pad = np.pad(x, ((0,0), (0,0), (self.padding, self.padding)), mode='constant')
        else:
            x_pad = x
            
        self.x_pad = x_pad
            
        comp_saida = (comprimento + 2*self.padding - self.kernel_size) // self.stride + 1
        saida = np.zeros((batch_size, self.filtros, comp_saida))
        
        for b in range(batch_size):
            for f in range(self.filtros):
                for i in range(comp_saida):
                    inicio = i * self.stride
                    fim = inicio + self.kernel_size
                    segmento = x_pad[b, :, inicio:fim]
                    saida[b, f, i] = np.sum(segmento * self.pesos[f]) + self.vies[f]
                    
        return saida

    def backward(self, grad_saida):
        # grad_saida: (batch, filtros, comp_saida)
        batch_size, filtros, comp_saida = grad_saida.shape
        
        self.grad_pesos = np.zeros_like(self.pesos)
        self.grad_vies = np.zeros_like(self.vies)
        
        grad_entrada_pad = np.zeros_like(self.x_pad)
        
        for b in range(batch_size):
            for f in range(self.filtros):
                for i in range(comp_saida):
                    inicio = i * self.stride
                    fim = inicio + self.kernel_size
                    
                    # Gradiente em relação ao viés
                    self.grad_vies[f] += grad_saida[b, f, i]
                    
                    # Gradiente em relação aos pesos
                    # dW += x_slice * dy
                    self.grad_pesos[f] += self.x_pad[b, :, inicio:fim] * grad_saida[b, f, i]
                    
                    # Gradiente em relação à entrada (acumulado)
                    # dx += W * dy
                    grad_entrada_pad[b, :, inicio:fim] += self.pesos[f] * grad_saida[b, f, i]
                    
        # Remover padding do gradiente da entrada
        if self.padding > 0:
            grad_entrada = grad_entrada_pad[:, :, self.padding:-self.padding]
        else:
            grad_entrada = grad_entrada_pad
            
        return grad_entrada
