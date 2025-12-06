from redes_neurais_core import ModeloBase, LSTM, CamadaDensa, Tanh, Adam, MSE
import numpy as np

class ModeloEconomicoLSTM(ModeloBase):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        # Arquitetura: LSTM -> Densa -> Saída
        self.lstm = LSTM(input_dim, hidden_dim)
        self.densa = CamadaDensa(hidden_dim, output_dim, ativacao=Tanh())
        
        self.adicionar_camada(self.lstm)
        self.adicionar_camada(self.densa)
        
        # Configuração padrão
        self.compilar(MSE(), Adam(lr=0.001))
        
    def forward(self, x):
        # x: (batch, time, dim)
        out = self.lstm.forward(x) # (batch, time, hidden)
        
        # Pegar apenas o último timestep para many-to-one
        out_last = out[:, -1, :] # (batch, hidden)
        
        out_final = self.densa.forward(out_last) # (batch, output)
        return out_final
        
    def backward(self, grad_loss):
        # grad_loss: (batch, output) - Gradiente da perda em relação à saída final
        
        # Backprop na camada densa
        grad_densa_in = self.densa.backward(grad_loss) # (batch, hidden)
        
        # Reconstruir gradiente 3D para LSTM (Many-to-One)
        timesteps = len(self.lstm.cache)
        batch_size = grad_densa_in.shape[0]
        hidden_dim = grad_densa_in.shape[1]
        
        grad_lstm_out = np.zeros((batch_size, timesteps, hidden_dim))
        grad_lstm_out[:, -1, :] = grad_densa_in
        
        # Backprop na LSTM
        self.lstm.backward(grad_lstm_out)

    def treinar(self, X_treino, y_treino, epocas=10):
        losses = []
        for epoch in range(epocas):
            epoch_loss = 0
            # Batch gradient descent simplificado (um batch por vez ou full batch)
            # Aqui assumindo X_treino como um batch grande para simplificar o loop manual
            
            # Forward
            y_pred = self.forward(X_treino)
            
            # Loss
            loss = self.loss_fn.calcular(y_pred, y_treino)
            epoch_loss += loss
            
            # Backward
            grad_loss = self.loss_fn.derivada(y_pred, y_treino)
            self.backward(grad_loss)
            
            # Otimização
            self.step()
            
            losses.append(epoch_loss)
            if epoch % 10 == 0:
                print(f"Época {epoch}: Loss {loss:.6f}")
                
        return losses
