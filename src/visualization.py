"""
Visualization Module

Módulo para criar visualizações de dados com Matplotlib, Seaborn e Plotly.
Facilita a exploração visual dos dados.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path


class DataVisualizer:
    """Classe para criar visualizações de dados."""
    
    def __init__(self, df: pd.DataFrame, output_dir: str = 'results/plots'):
        """
        Inicializa o visualizador.
        
        Args:
            df: DataFrame com os dados
            output_dir: Diretório para salvar gráficos
        """
        self.df = df
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Configurar estilo
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
    
    def plot_distribution(self, column: str, save: bool = True) -> None:
        """
        Cria um gráfico de distribuição.
        
        Args:
            column: Nome da coluna
            save: Se deve salvar a figura
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histograma
        axes[0].hist(self.df[column], bins=30, color='skyblue', edgecolor='black')
        axes[0].set_title(f'Distribuição: {column}')
        axes[0].set_xlabel(column)
        axes[0].set_ylabel('Frequência')
        
        # Box plot
        axes[1].boxplot(self.df[column])
        axes[1].set_title(f'Box Plot: {column}')
        axes[1].set_ylabel(column)
        
        plt.tight_layout()
        
        if save:
            filename = self.output_dir / f'distribution_{column}.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"✓ Gráfico salvo: {filename}")
        
        plt.show()
    
    def plot_correlation_heatmap(self, save: bool = True) -> None:
        """
        Cria um heatmap de correlação.
        
        Args:
            save: Se deve salvar a figura
        """
        numeric_df = self.df.select_dtypes(include=['number'])
        
        if numeric_df.empty:
            print("⚠ Nenhuma coluna numérica encontrada")
            return
        
        plt.figure(figsize=(10, 8))
        correlation = numeric_df.corr()
        sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0,
                   fmt='.2f', square=True, linewidths=1)
        plt.title('Matriz de Correlação')
        plt.tight_layout()
        
        if save:
            filename = self.output_dir / 'correlation_heatmap.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"✓ Heatmap salvo: {filename}")
        
        plt.show()
    
    def plot_scatter(self, x_col: str, y_col: str, save: bool = True) -> None:
        """
        Cria um gráfico de dispersão.
        
        Args:
            x_col: Coluna para eixo X
            y_col: Coluna para eixo Y
            save: Se deve salvar a figura
        """
        plt.figure(figsize=(10, 6))
        plt.scatter(self.df[x_col], self.df[y_col], alpha=0.6, s=50)
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        plt.title(f'Scatter: {x_col} vs {y_col}')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save:
            filename = self.output_dir / f'scatter_{x_col}_vs_{y_col}.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"✓ Scatter plot salvo: {filename}")
        
        plt.show()
    
    def plot_categorical(self, column: str, save: bool = True) -> None:
        """
        Cria um gráfico de barras para variáveis categóricas.
        
        Args:
            column: Nome da coluna categórica
            save: Se deve salvar a figura
        """
        plt.figure(figsize=(10, 6))
        value_counts = self.df[column].value_counts()
        value_counts.plot(kind='bar', color='steelblue', edgecolor='black')
        plt.title(f'Contagem: {column}')
        plt.xlabel(column)
        plt.ylabel('Frequência')
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save:
            filename = self.output_dir / f'categorical_{column}.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"✓ Gráfico de barras salvo: {filename}")
        
        plt.show()
    
    def plot_interactive_scatter(self, x_col: str, y_col: str, 
                                 color_col: str = None, save: bool = True) -> None:
        """
        Cria um scatter plot interativo com Plotly.
        
        Args:
            x_col: Coluna para eixo X
            y_col: Coluna para eixo Y
            color_col: Coluna para cor (opcional)
            save: Se deve salvar a figura
        """
        fig = px.scatter(self.df, x=x_col, y=y_col, color=color_col,
                        hover_data=self.df.columns,
                        title=f'Interactive: {x_col} vs {y_col}')
        
        if save:
            filename = self.output_dir / f'interactive_scatter_{x_col}_vs_{y_col}.html'
            fig.write_html(filename)
            print(f"✓ Gráfico interativo salvo: {filename}")
        
        fig.show()
    
    def summary_report(self) -> None:
        """Gera um relatório resumido dos dados."""
        print("\n" + "="*50)
        print("📊 RELATÓRIO RESUMIDO DOS DADOS")
        print("="*50)
        print(f"\nForma: {self.df.shape}")
        print(f"Colunas: {self.df.columns.tolist()}")
        print(f"\nTipos de Dados:\n{self.df.dtypes}")
        print(f"\nValores Faltantes:\n{self.df.isnull().sum()}")
        print(f"\nEstatísticas Descritivas:\n{self.df.describe()}")
        print("="*50 + "\n")


def main():
    """Função principal para demonstração."""
    print("📊 Visualization Module")
    print("="*50)
    print("Módulo pronto para criar visualizações!")
    print("\nUso:")
    print("  viz = DataVisualizer(df)")
    print("  viz.plot_distribution('coluna')")
    print("  viz.plot_correlation_heatmap()")
    print("  viz.plot_scatter('col1', 'col2')")
    print("  viz.summary_report()")


if __name__ == "__main__":
    main()
