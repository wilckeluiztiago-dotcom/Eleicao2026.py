import sys
import os
from utils import log_info, criar_diretorios

# Importar Módulos
from dados_economia import DadosEconomia
from dados_pesquisas import DadosPesquisas
from dados_sociais import DadosSociais
from processamento import ProcessadorDados
from modelo_lstm import ModeloEconomicoLSTM
from modelo_atencao import ModeloAtencaoEleitoral
from modelo_denso import ModeloDemograficoDenso
from treinamento import GerenciadorTreinamento
from previsao import PrevisorEleitoral
from simulacao_monte_carlo import SimulacaoMonteCarlo
from analise_estatistica import AnaliseEstatistica
from visualizacao_graficos import Visualizador
from relatorio_pdf import GeradorRelatorio

def main():
    log_info("=== INICIANDO SISTEMA DE PREVISÃO LULA 2026 ===")
    criar_diretorios()
    
    # 1. Coleta e Preparação de Dados
    log_info("--- Etapa 1: Coleta de Dados ---")
    eco = DadosEconomia()
    pesq = DadosPesquisas()
    soc = DadosSociais()
    proc = ProcessadorDados()
    
    dados_eco = eco.carregar_dados_historicos()
    dados_pesq = pesq.carregar_pesquisas()
    dados_soc = soc.carregar_indicadores_sociais()
    
    # Preparar dados para treinamento (simulado)
    # LSTM: Sequência de PIB
    X_lstm, y_lstm = proc.preparar_sequencias(dados_eco['pib'], janela_tempo=12)
    X_lstm = X_lstm.reshape((X_lstm.shape[0], X_lstm.shape[1], 1)) # (batch, seq, 1)
    y_lstm = y_lstm.reshape(-1, 1)
    
    # Atenção: Sequência combinada (PIB, Inflação, Desemprego)
    # Simplificação: usar mesmos dados normalizados
    dados_comb = proc.combinar_fontes(dados_eco, dados_soc, None)
    X_atencao, y_atencao = proc.preparar_sequencias(dados_comb, janela_tempo=12)
    # Target fictício para atenção (ex: aprovação futura)
    y_atencao = y_atencao[:, 0].reshape(-1, 1) # Tenta prever PIB futuro com base em tudo
    
    # Denso: Dados demográficos estáticos (simulados aqui como média dos sociais)
    X_denso = np.mean(dados_soc['desemprego']).reshape(1, 1)
    y_denso = np.array([[0.5]]) # Dummy target
    
    # 2. Inicialização e Treinamento dos Modelos
    log_info("--- Etapa 2: Treinamento Neural ---")
    modelo_lstm = ModeloEconomicoLSTM(input_dim=1, hidden_dim=16, output_dim=1)
    modelo_atencao = ModeloAtencaoEleitoral(input_dim=5, hidden_dim=16) # 5 features combinadas
    modelo_denso = ModeloDemograficoDenso(input_dim=1, hidden_dim=8)
    
    gerenciador = GerenciadorTreinamento(modelo_lstm, modelo_atencao, modelo_denso)
    
    dados_treino = {
        'lstm': (X_lstm, y_lstm),
        'atencao': (X_atencao, y_atencao),
        'denso': (X_denso, y_denso)
    }
    
    historico = gerenciador.treinar_tudo(dados_treino)
    
    # 3. Previsão e Simulação
    log_info("--- Etapa 3: Simulação de Monte Carlo ---")
    previsor = PrevisorEleitoral({
        'lstm': modelo_lstm,
        'atencao': modelo_atencao,
        'denso': modelo_denso
    })
    
    simulador = SimulacaoMonteCarlo(previsor)
    
    # Dados base para 2026 (última janela conhecida)
    dados_base_2026 = {
        'eco': X_lstm[-1:], # Última sequência
        'factors': X_atencao[-1:],
        'demo': X_denso
    }
    
    resultados_monte_carlo = simulador.executar(dados_base_2026)
    
    # 4. Análise e Visualização
    log_info("--- Etapa 4: Análise e Relatório ---")
    analista = AnaliseEstatistica()
    stats = analista.analisar_distribuicao(resultados_monte_carlo)
    
    visualizador = Visualizador()
    path_dist = visualizador.plotar_distribuicao_monte_carlo(resultados_monte_carlo)
    path_treino = visualizador.plotar_evolucao_treinamento(historico)
    
    # 5. Gerar PDF
    gerador_pdf = GeradorRelatorio()
    path_pdf = gerador_pdf.gerar_pdf(stats, {'distribuicao': path_dist, 'treino': path_treino})
    
    print(analista.formatar_relatorio(stats))
    log_info(f"Processo concluído. Relatório disponível em: {path_pdf}")

if __name__ == "__main__":
    import numpy as np # Garantir numpy no escopo main se necessário
    main()
