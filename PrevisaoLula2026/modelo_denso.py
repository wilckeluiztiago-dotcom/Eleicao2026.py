from redes_neurais_core import ModeloBase, CamadaDensa, ReLU, Sigmoid, Adam, MSE

class ModeloDemograficoDenso(ModeloBase):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.densa1 = CamadaDensa(input_dim, hidden_dim, ativacao=ReLU())
        self.densa2 = CamadaDensa(hidden_dim, hidden_dim // 2, ativacao=ReLU())
        self.saida = CamadaDensa(hidden_dim // 2, 1, ativacao=Sigmoid())
        
        self.adicionar_camada(self.densa1)
        self.adicionar_camada(self.densa2)
        self.adicionar_camada(self.saida)
        
        self.compilar(MSE(), Adam(lr=0.001))
