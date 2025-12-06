import numpy as np
from .ativacoes import Sigmoid, Tanh
from .inicializadores import Xavier

class LSTM:
    def __init__(self, entrada_dim, oculta_dim):
        self.entrada_dim = entrada_dim
        self.oculta_dim = oculta_dim
        self.init = Xavier()
        
        # Pesos para Forget Gate (f)
        self.Wf = self.init.inicializar((entrada_dim + oculta_dim, oculta_dim))
        self.bf = np.zeros((1, oculta_dim))
        
        # Pesos para Input Gate (i)
        self.Wi = self.init.inicializar((entrada_dim + oculta_dim, oculta_dim))
        self.bi = np.zeros((1, oculta_dim))
        
        # Pesos para Candidate Cell (c_bar)
        self.Wc = self.init.inicializar((entrada_dim + oculta_dim, oculta_dim))
        self.bc = np.zeros((1, oculta_dim))
        
        # Pesos para Output Gate (o)
        self.Wo = self.init.inicializar((entrada_dim + oculta_dim, oculta_dim))
        self.bo = np.zeros((1, oculta_dim))
        
        self.sigmoid = Sigmoid()
        self.tanh = Tanh()
        
        # Estados
        self.h = None
        self.c = None

    def forward(self, x):
        # x shape: (batch_size, timesteps, entrada_dim)
        batch_size, timesteps, _ = x.shape
        self.h = np.zeros((batch_size, self.oculta_dim))
        self.c = np.zeros((batch_size, self.oculta_dim))
        
        saidas = []
        self.cache = [] # Lista para guardar estados de cada timestep
        
        for t in range(timesteps):
            xt = x[:, t, :]
            concat = np.concatenate((self.h, xt), axis=1)
            
            ft = self.sigmoid.forward(np.dot(concat, self.Wf) + self.bf)
            it = self.sigmoid.forward(np.dot(concat, self.Wi) + self.bi)
            c_bar = self.tanh.forward(np.dot(concat, self.Wc) + self.bc)
            ot = self.sigmoid.forward(np.dot(concat, self.Wo) + self.bo)
            
            c_prev = self.c
            self.c = ft * c_prev + it * c_bar
            tanh_c = self.tanh.forward(self.c)
            self.h = ot * tanh_c
            
            saidas.append(self.h)
            
            # Salvar cache para backward
            # (xt, h_prev, c_prev, ft, it, c_bar, ot, tanh_c, concat)
            self.cache.append((xt, concat, ft, it, c_bar, ot, tanh_c, c_prev))
            
        return np.array(saidas).transpose(1, 0, 2)

    # Backward simplificado (BPTT completo seria muito extenso para este exemplo)
    def backward(self, grad_saida):
        # grad_saida shape: (batch_size, timesteps, oculta_dim)
        # Transpor para facilitar iteração: (timesteps, batch_size, oculta_dim)
        grad_saida = grad_saida.transpose(1, 0, 2)
        timesteps, batch_size, _ = grad_saida.shape
        
        # Inicializar gradientes dos pesos
        self.grad_Wf = np.zeros_like(self.Wf)
        self.grad_bf = np.zeros_like(self.bf)
        self.grad_Wi = np.zeros_like(self.Wi)
        self.grad_bi = np.zeros_like(self.bi)
        self.grad_Wc = np.zeros_like(self.Wc)
        self.grad_bc = np.zeros_like(self.bc)
        self.grad_Wo = np.zeros_like(self.Wo)
        self.grad_bo = np.zeros_like(self.bo)
        
        # Gradientes acumulados dos estados (h e c) vindos do futuro
        dh_next = np.zeros((batch_size, self.oculta_dim))
        dc_next = np.zeros((batch_size, self.oculta_dim))
        
        grad_entrada = np.zeros((batch_size, timesteps, self.entrada_dim))
        
        # Iterar de trás para frente (BPTT)
        for t in reversed(range(timesteps)):
            # Recuperar cache
            xt, concat, ft, it, c_bar, ot, tanh_c, c_prev = self.cache[t]
            
            # Gradiente total de h = gradiente da saída + gradiente do próximo passo
            dh = grad_saida[t] + dh_next
            
            # Derivadas dos gates e estados
            # h = ot * tanh(c)
            dot = dh * tanh_c
            dtanh_c = dh * ot
            
            # Derivada de tanh(c) -> (1 - tanh^2(c)) * dc
            # dc = dtanh_c * (1 - tanh_c**2) + dc_next
            dc = dtanh_c * (1 - tanh_c**2) + dc_next
            
            # c = ft * c_prev + it * c_bar
            dft = dc * c_prev
            dit = dc * c_bar
            dc_bar = dc * it
            dc_prev = dc * ft
            
            # Derivadas das ativações (backprop através das não-linearidades)
            # sigmoid: s * (1 - s)
            dft_net = dft * ft * (1 - ft)
            dit_net = dit * it * (1 - it)
            dot_net = dot * ot * (1 - ot)
            # tanh: 1 - t^2
            dc_bar_net = dc_bar * (1 - c_bar**2)
            
            # Gradientes dos pesos e vieses
            # dW = concat.T . d_net
            self.grad_Wf += np.dot(concat.T, dft_net)
            self.grad_bf += np.sum(dft_net, axis=0, keepdims=True)
            
            self.grad_Wi += np.dot(concat.T, dit_net)
            self.grad_bi += np.sum(dit_net, axis=0, keepdims=True)
            
            self.grad_Wc += np.dot(concat.T, dc_bar_net)
            self.grad_bc += np.sum(dc_bar_net, axis=0, keepdims=True)
            
            self.grad_Wo += np.dot(concat.T, dot_net)
            self.grad_bo += np.sum(dot_net, axis=0, keepdims=True)
            
            # Gradiente em relação à entrada concatenada (h_prev, xt)
            # dconcat = d_net . W.T
            dconcat = (np.dot(dft_net, self.Wf.T) +
                       np.dot(dit_net, self.Wi.T) +
                       np.dot(dc_bar_net, self.Wc.T) +
                       np.dot(dot_net, self.Wo.T))
            
            # Separar gradiente para h_prev e xt
            dh_next = dconcat[:, :self.oculta_dim]
            dxt = dconcat[:, self.oculta_dim:]
            
            grad_entrada[:, t, :] = dxt
            dc_next = dc_prev
            
        return grad_entrada 

class GRU:
    def __init__(self, entrada_dim, oculta_dim):
        self.entrada_dim = entrada_dim
        self.oculta_dim = oculta_dim
        self.init = Xavier()
        
        # Update gate (z)
        self.Wz = self.init.inicializar((entrada_dim + oculta_dim, oculta_dim))
        self.bz = np.zeros((1, oculta_dim))
        
        # Reset gate (r)
        self.Wr = self.init.inicializar((entrada_dim + oculta_dim, oculta_dim))
        self.br = np.zeros((1, oculta_dim))
        
        # New memory (h_bar)
        self.Wh = self.init.inicializar((entrada_dim + oculta_dim, oculta_dim))
        self.bh = np.zeros((1, oculta_dim))
        
        self.sigmoid = Sigmoid()
        self.tanh = Tanh()
        self.h = None

    def forward(self, x):
        batch_size, timesteps, _ = x.shape
        self.h = np.zeros((batch_size, self.oculta_dim))
        saidas = []
        self.cache = []
        
        for t in range(timesteps):
            xt = x[:, t, :]
            concat = np.concatenate((self.h, xt), axis=1)
            
            zt = self.sigmoid.forward(np.dot(concat, self.Wz) + self.bz)
            rt = self.sigmoid.forward(np.dot(concat, self.Wr) + self.br)
            
            concat_reset = np.concatenate((rt * self.h, xt), axis=1)
            h_bar = self.tanh.forward(np.dot(concat_reset, self.Wh) + self.bh)
            
            h_prev = self.h
            self.h = (1 - zt) * h_prev + zt * h_bar
            saidas.append(self.h)
            
            # Cache: (xt, h_prev, zt, rt, h_bar, concat, concat_reset)
            self.cache.append((xt, h_prev, zt, rt, h_bar, concat, concat_reset))
            
        return np.array(saidas).transpose(1, 0, 2)

    def backward(self, grad_saida):
        # grad_saida: (batch, timesteps, oculta_dim)
        grad_saida = grad_saida.transpose(1, 0, 2)
        timesteps, batch_size, _ = grad_saida.shape
        
        # Inicializar gradientes
        self.grad_Wz = np.zeros_like(self.Wz)
        self.grad_bz = np.zeros_like(self.bz)
        self.grad_Wr = np.zeros_like(self.Wr)
        self.grad_br = np.zeros_like(self.br)
        self.grad_Wh = np.zeros_like(self.Wh)
        self.grad_bh = np.zeros_like(self.bh)
        
        dh_next = np.zeros((batch_size, self.oculta_dim))
        grad_entrada = np.zeros((batch_size, timesteps, self.entrada_dim))
        
        for t in reversed(range(timesteps)):
            xt, h_prev, zt, rt, h_bar, concat, concat_reset = self.cache[t]
            
            dh = grad_saida[t] + dh_next
            
            # h = (1 - zt) * h_prev + zt * h_bar
            dzt = dh * (h_bar - h_prev)
            dh_bar = dh * zt
            dh_prev_part1 = dh * (1 - zt)
            
            # h_bar = tanh(Wh . concat_reset + bh)
            # concat_reset = [rt * h_prev, xt]
            dh_bar_net = dh_bar * (1 - h_bar**2)
            
            self.grad_Wh += np.dot(concat_reset.T, dh_bar_net)
            self.grad_bh += np.sum(dh_bar_net, axis=0, keepdims=True)
            
            dconcat_reset = np.dot(dh_bar_net, self.Wh.T)
            drt_h_prev = dconcat_reset[:, :self.oculta_dim]
            dxt_part1 = dconcat_reset[:, self.oculta_dim:]
            
            # rt * h_prev
            drt = drt_h_prev * h_prev
            dh_prev_part2 = drt_h_prev * rt
            
            # zt = sigmoid(Wz . concat + bz)
            dzt_net = dzt * zt * (1 - zt)
            self.grad_Wz += np.dot(concat.T, dzt_net)
            self.grad_bz += np.sum(dzt_net, axis=0, keepdims=True)
            dconcat_z = np.dot(dzt_net, self.Wz.T)
            
            # rt = sigmoid(Wr . concat + br)
            drt_net = drt * rt * (1 - rt)
            self.grad_Wr += np.dot(concat.T, drt_net)
            self.grad_br += np.sum(drt_net, axis=0, keepdims=True)
            dconcat_r = np.dot(drt_net, self.Wr.T)
            
            # concat = [h_prev, xt]
            dconcat = dconcat_z + dconcat_r
            dh_prev_part3 = dconcat[:, :self.oculta_dim]
            dxt_part2 = dconcat[:, self.oculta_dim:]
            
            dh_next = dh_prev_part1 + dh_prev_part2 + dh_prev_part3
            grad_entrada[:, t, :] = dxt_part1 + dxt_part2
            
        return grad_entrada
