import os
import logging
from datetime import datetime
from config import OUTPUT_DIR, PRECISAO_DECIMAIS

# Configuração de Log
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

logging.basicConfig(
    filename=os.path.join(OUTPUT_DIR, 'sistema.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def log_info(mensagem):
    print(f"[INFO] {mensagem}")
    logging.info(mensagem)

def log_erro(mensagem):
    print(f"[ERRO] {mensagem}")
    logging.error(mensagem)

def formatar_numero(numero):
    """Formata número com precisão de 8 dígitos."""
    return f"{numero:.{PRECISAO_DECIMAIS}f}"

def criar_diretorios():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        log_info(f"Diretório criado: {OUTPUT_DIR}")
