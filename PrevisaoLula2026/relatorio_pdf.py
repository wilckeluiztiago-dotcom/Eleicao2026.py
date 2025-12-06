from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
import os
from config import OUTPUT_DIR, PROJETO_NOME, AUTOR, VERSAO
from utils import log_info, formatar_numero
from datetime import datetime

class GeradorRelatorio:
    def __init__(self):
        self.filename = os.path.join(OUTPUT_DIR, 'Relatorio_Previsao_Lula_2026.pdf')
        
    def gerar_pdf(self, stats, graficos_paths):
        """
        Gera o relatório PDF completo.
        stats: dict com estatísticas
        graficos_paths: lista de caminhos das imagens
        """
        log_info("Gerando relatório PDF...")
        c = canvas.Canvas(self.filename, pagesize=letter)
        width, height = letter
        
        # Cabeçalho
        c.setFont("Helvetica-Bold", 24)
        c.drawString(50, height - 50, PROJETO_NOME)
        
        c.setFont("Helvetica", 12)
        c.drawString(50, height - 70, f"Autor: {AUTOR}")
        c.drawString(50, height - 85, f"Versão: {VERSAO}")
        c.drawString(50, height - 100, f"Data: {datetime.now().strftime('%d/%m/%Y %H:%M')}")
        
        c.line(50, height - 110, width - 50, height - 110)
        
        # Resultados Principais
        y = height - 150
        c.setFont("Helvetica-Bold", 16)
        c.drawString(50, y, "Resultados da Previsão")
        y -= 30
        
        c.setFont("Helvetica", 14)
        prob = stats['prob_vitoria'] * 100
        cor = "VERMELHO" if prob > 50 else "AZUL" # Simbólico
        c.drawString(50, y, f"Probabilidade de Vitória: {prob:.4f}%")
        y -= 25
        
        c.setFont("Helvetica", 12)
        c.drawString(50, y, f"Média da Probabilidade: {formatar_numero(stats['media'])}")
        y -= 20
        c.drawString(50, y, f"Intervalo de Confiança (95%): [{formatar_numero(stats['ic_95_inf'])} - {formatar_numero(stats['ic_95_sup'])}]")
        y -= 20
        c.drawString(50, y, f"Cenários Simulados: 10.000 (Monte Carlo)")
        
        # Gráficos
        y -= 40
        c.setFont("Helvetica-Bold", 16)
        c.drawString(50, y, "Visualizações")
        y -= 20
        
        # Imagem 1: Distribuição
        if 'distribuicao' in graficos_paths:
            img_path = graficos_paths['distribuicao']
            if os.path.exists(img_path):
                # Ajustar tamanho e posição
                img_width = 400
                img_height = 240
                c.drawImage(img_path, 100, y - img_height, width=img_width, height=img_height)
                y -= (img_height + 20)
                
        # Imagem 2: Treinamento
        if 'treino' in graficos_paths and y > 200:
            img_path = graficos_paths['treino']
            if os.path.exists(img_path):
                img_width = 400
                img_height = 240
                c.drawImage(img_path, 100, y - img_height, width=img_width, height=img_height)
        
        # Rodapé
        c.setFont("Helvetica-Oblique", 10)
        c.drawString(50, 30, f"Gerado por {AUTOR}")
        
        c.save()
        log_info(f"PDF gerado com sucesso: {self.filename}")
        return self.filename
