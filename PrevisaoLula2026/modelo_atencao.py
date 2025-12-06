from redes_neurais_core import ModeloBase, AutoAtencao, CamadaDensa, Sigmoid, Adam, MSE
import numpy as np

class ModeloAtencaoEleitoral(ModeloBase):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        # Arquitetura: Atenção -> Densa -> Sigmoid (Probabilidade)
        self.atencao = AutoAtencao(input_dim)
        self.densa_oculta = CamadaDensa(input_dim, hidden_dim, ativacao=Sigmoid())
        self.densa_saida = CamadaDensa(hidden_dim, 1, ativacao=Sigmoid())
        
        # Atenção não é exatamente uma camada sequencial padrão na nossa lib simples
        # pois retorna (saida, pesos), então vamos gerenciar manualmente no forward
        self.camadas_treinaveis = [self.atencao, self.densa_oculta, self.densa_saida]
        
        self.compilar(MSE(), Adam(lr=0.0005))
        
    def forward(self, x):
        # x: (batch, seq, dim)
        contexto, pesos = self.atencao.forward(x)
        
        # Flatten ou Global Average Pooling para passar para densa
        # Vamos usar a média do contexto ponderado
        contexto_medio = np.mean(contexto, axis=1)
        
        oculta = self.densa_oculta.forward(contexto_medio)
        saida = self.densa_saida.forward(oculta)
        
        return saida
        
    def backward(self, grad_loss):
        # Manual backward devido à estrutura não linear
        grad_densa_saida = self.densa_saida.backward(grad_loss)
        grad_densa_oculta = self.densa_oculta.backward(grad_densa_saida)
        
        # Expandir dimensões para bater com a saída da atenção (pooling inverso simplificado)
        # Se fizemos mean, o gradiente se distribui
        batch, seq, dim = self.atencao.x.shape # Acessando x salvo no forward da atenção
        grad_contexto = np.repeat(grad_densa_oculta[:, np.newaxis, :], seq, axis=1) / seq
        
        self.atencao.backward(grad_contexto)
        
    def step(self):
        for camada in self.camadas_treinaveis:
            self.optimizer.step(camada)
