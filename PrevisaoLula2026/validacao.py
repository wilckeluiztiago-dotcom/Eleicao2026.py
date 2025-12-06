import sys
import os
from utils import log_info, criar_diretorios

def validar_sistema():
    log_info("=== Iniciando Validação do Sistema ===")
    
    # 1. Testar Imports
    try:
        import dados_economia
        import dados_pesquisas
        import dados_sociais
        import processamento
        import redes_neurais_core
        import modelo_lstm
        import modelo_atencao
        import modelo_denso
        import treinamento
        import previsao
        import simulacao_monte_carlo
        import analise_estatistica
        import visualizacao_graficos
        import relatorio_pdf
        log_info("Todos os módulos importados com sucesso.")
    except ImportError as e:
        log_info(f"ERRO DE IMPORTAÇÃO: {e}")
        return False
        
    # 2. Testar Criação de Diretórios
    criar_diretorios()
    if not os.path.exists('saida'):
        log_info("ERRO: Diretório 'saida' não criado.")
        return False
        
    # 3. Testar Carregamento de Dados (Mock)
    try:
        eco = dados_economia.DadosEconomia()
        eco.carregar_dados_historicos()
        log_info("Dados de economia carregados.")
    except Exception as e:
        log_info(f"ERRO EM DADOS: {e}")
        return False
        
    log_info("=== Sistema Validado com Sucesso! ===")
    return True

if __name__ == "__main__":
    validar_sistema()
