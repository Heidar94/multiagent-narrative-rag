import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

def run_eda(
    summary_path: str = "data/parsing_summary.json",
    metadata_csv: str = "data/articles_metadata.csv",
    output_dir: str = "eda_results"
):
    """
    Ejecuta el Análisis Exploratorio de Datos (EDA) sobre el corpus limpio de One Piece Wiki.
    Genera gráficos estadísticos y un informe Markdown con recomendaciones para el RAG.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Configuración estética para gráficos científicos
    sns.set_theme(style="whitegrid", font="sans-serif")
    plt.rcParams.update({'figure.autolayout': True})
    
    print("Cargando datos para el EDA...")
    with open(summary_path, 'r', encoding='utf-8') as f:
        summary = json.load(f)
        
    df = pd.read_csv(metadata_csv)
    
    print(f"Total artículos cargados para análisis: {len(df):,}")

    # ==========================================
    # 1. Gráfico de distribución de namespaces
    # ==========================================
    ns_dict = summary.get("namespace_distribution", {})
    # Mapeo de namespaces comunes de MediaWiki
    ns_labels = {
        "0": "Artículos (0)",
        "6": "Archivos/Media (6)",
        "10": "Plantillas (10)",
        "14": "Categorías (14)",
        "500": "Blogs (500)",
        "1200": "Message Walls (1200)"
    }
    top_ns = sorted(ns_dict.items(), key=lambda x: x[1], reverse=True)[:6]
    labels = [ns_labels.get(k, f"NS {k}") for k, v in top_ns]
    values = [v for k, v in top_ns]
    
    plt.figure(figsize=(8, 5))
    bar_plot = sns.barplot(x=values, y=labels, palette="Blues_r")
    plt.title("Distribución de Páginas por Namespace en el Dump de MediaWiki", fontsize=14, fontweight="bold")
    plt.xlabel("Número de Páginas")
    for i, v in enumerate(values):
        bar_plot.text(v + (max(values)*0.01), i, f"{v:,}", va='center', fontsize=10)
    plt.savefig(os.path.join(output_dir, "01_distribucion_namespaces.png"), dpi=300)
    plt.close()
    
    # ==========================================
    # 2. Distribución de longitud (palabras y caracteres)
    # ==========================================
    words = df['clean_words']
    chars = df['clean_chars']
    
    p25 = words.quantile(0.25)
    median = words.median()
    mean = words.mean()
    p75 = words.quantile(0.75)
    p95 = words.quantile(0.95)
    p99 = words.quantile(0.99)
    
    plt.figure(figsize=(10, 5))
    # Usamos escala logarítmica en X debido a la asimetría de artículos de wikis
    sns.histplot(words, bins=60, kde=True, color="#2b5c8f", log_scale=True)
    plt.axvline(median, color='orange', linestyle='--', linewidth=2, label=f'Mediana: {median:.0f} palabras')
    plt.axvline(mean, color='red', linestyle=':', linewidth=2, label=f'Media: {mean:.0f} palabras')
    plt.axvline(p95, color='green', linestyle='-.', linewidth=1.5, label=f'P95: {p95:.0f} palabras')
    plt.title("Distribución de Longitud de Artículos (Palabras, Escala Log)", fontsize=14, fontweight="bold")
    plt.xlabel("Número de Palabras (Escala Logarítmica)")
    plt.ylabel("Frecuencia de Artículos")
    plt.legend()
    plt.savefig(os.path.join(output_dir, "02_distribucion_palabras.png"), dpi=300)
    plt.close()
    
    # ==========================================
    # 3. Comparativa Raw vs Limpio (Eficacia del filtrado)
    # ==========================================
    df['reduction_ratio'] = 1 - (df['clean_chars'] / df['raw_chars'].replace(0, 1))
    mean_reduction = df['reduction_ratio'].mean() * 100
    
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df.sample(min(3000, len(df)), random_state=42),
        x='raw_chars', y='clean_chars',
        alpha=0.4, color="#1e824c"
    )
    max_val = max(df['raw_chars'].quantile(0.99), df['clean_chars'].quantile(0.99))
    plt.plot([0, max_val], [0, max_val], 'r--', label='Sin reducción (y = x)')
    plt.title("Comparativa de Tamaño: Caracteres RAW vs Limpios (Muestra)", fontsize=14, fontweight="bold")
    plt.xlabel("Caracteres Crudos (Wikitext)")
    plt.ylabel("Caracteres Limpios (Markdown)")
    plt.xlim(0, max_val)
    plt.ylim(0, max_val)
    plt.legend()
    plt.savefig(os.path.join(output_dir, "03_comparativa_limpieza.png"), dpi=300)
    plt.close()

    # ==========================================
    # 4. Top Categorías de One Piece
    # ==========================================
    all_categories = []
    for cats in df['categories'].dropna():
        if cats:
            all_categories.extend([c.strip() for c in str(cats).split(';') if c.strip()])
    
    cat_counts = Counter(all_categories).most_common(20)
    cat_df = pd.DataFrame(cat_counts, columns=['Categoria', 'Frecuencia'])
    
    plt.figure(figsize=(10, 7))
    sns.barplot(data=cat_df, y='Categoria', x='Frecuencia', palette='viridis')
    plt.title("Top 20 Categorías más Frecuentes en One Piece Wiki", fontsize=14, fontweight="bold")
    plt.xlabel("Número de Artículos Asociados")
    plt.ylabel("Categoría")
    plt.savefig(os.path.join(output_dir, "04_top_categorias.png"), dpi=300)
    plt.close()

    # ==========================================
    # 5. Artículos más extensos (Top 10)
    # ==========================================
    top_longest = df.nlargest(10, 'clean_words')[['title', 'clean_words', 'clean_chars', 'num_categories']]

    # ==========================================
    # 6. Generación del Informe Markdown del EDA
    # ==========================================
    report_content = f"""# Informe de Análisis Exploratorio de Datos (EDA)
**Proyecto**: Sistema RAG sobre el Universo de One Piece
**Fecha de generación**: {pd.Timestamp.now().strftime('%d/%m/%Y %H:%M')}  
**Fuente**: Volcado MediaWiki XML (`recursos/onepiece_pages_current.xml`)

---

## 1. Resumen Ejecutivo de la Extracción

Durante la fase de ingestión y preprocesamiento por streaming, se procesó el archivo XML completo (~436 MB) obteniendo los siguientes resultados:

| Métrica | Valor |
| :--- | :--- |
| **Total de páginas examinadas en el XML** | `{summary.get('total_pages_seen', 0):,}` |
| **Artículos enciclopédicos válidos (Namespace 0)** | `{len(df):,}` |
| **Páginas de redirección descartadas** | `{summary.get('total_redirects', 0):,}` |
| **Artículos descartados por baja longitud (< 150 caracteres)** | `{summary.get('articles_discarded_short', 0):,}` |
| **Reducción media de ruido por limpieza de wikitext** | `{mean_reduction:.2f}%` |

---

## 2. Estadísticas Descriptivas de Longitud

El volumen de texto por artículo presenta una distribución fuertemente asimétrica (típica de wikis y enciclopedias, donde existen páginas breves de conceptos menores y páginas muy extensas para personajes o arcos principales):

| Medida Estadística | Palabras (Words) | Caracteres Limpios |
| :--- | :--- | :--- |
| **Mínimo** | `{words.min():,}` | `{chars.min():,}` |
| **Percentil 25 (Q1)** | `{p25:,.0f}` | `{df['clean_chars'].quantile(0.25):,.0f}` |
| **Mediana (Q2)** | `{median:,.0f}` | `{df['clean_chars'].median():,.0f}` |
| **Media** | `{mean:,.1f}` | `{df['clean_chars'].mean():,.1f}` |
| **Percentil 75 (Q3)** | `{p75:,.0f}` | `{df['clean_chars'].quantile(0.75):,.0f}` |
| **Percentil 95** | `{p95:,.0f}` | `{df['clean_chars'].quantile(0.95):,.0f}` |
| **Percentil 99** | `{p99:,.0f}` | `{df['clean_chars'].quantile(0.99):,.0f}` |
| **Máximo** | `{words.max():,}` | `{chars.max():,}` |

---

## 3. Top 10 Artículos Más Extensos

Los siguientes artículos concentran la mayor densidad de información histórica y canónica:

| # | Título | Palabras | Caracteres | Núm. Categorías |
| :- | :--- | :--- | :--- | :--- |
"""
    for i, row in enumerate(top_longest.itertuples(), start=1):
        report_content += f"| {i} | **{row.title}** | {row.clean_words:,} | {row.clean_chars:,} | {row.num_categories} |\n"

    report_content += f"""
---

## 4. Top Categorías de la Base de Conocimientos

Se detectaron un total de **{len(cat_counts)} categorías principales**. Las categorías más frecuentes son:

"""
    for cat, count in cat_counts[:10]:
        report_content += f"- **{cat}**: {count:,} artículos\n"

    report_content += f"""
---

## 5. Implicaciones y Recomendaciones Técnicas para el RAG

A partir de los hallazgos empíricos del EDA:

1. **Estrategia de Chunking (Fragmentación)**:
   - Dado que el 50% de los artículos tienen menos de **{median:.0f} palabras**, fragmentar con un tamaño ciego excesivamente grande (ej: 1000 tokens) agruparía artículos completos o generaría fragmentos heterogéneos.
   - **Recomendación**: Emplear un **Chunking Basado en Encabezados Markdown (`MarkdownHeaderTextSplitter`)** complementado con **`RecursiveCharacterTextSplitter`** (tamaño de ventana: ~500 tokens / ~2000 caracteres, solapamiento: 100 tokens).
2. **Context Enrichment (Inyección de Contexto)**:
   - Para evitar pérdida de contexto en fragmentos de artículos largos (como `{top_longest.iloc[0]['title']}`), cada chunk debe contener el prefijo del título del documento y la jerarquía de secciones:
     `[Documento: {{title}} | Sección: {{section}}]`
3. **Filtrado por Metadatos (Metadata Filtering)**:
   - Utilizar las categorías extraídas (`categories`) para permitir al usuario o al router del RAG restringir búsquedas a categorías como *Characters*, *Devil Fruit*, *Islands*, o *Sagas*.
4. **Gráficos generados**:
   - `01_distribucion_namespaces.png`
   - `02_distribucion_palabras.png`
   - `03_comparativa_limpieza.png`
   - `04_top_categorias.png`
"""
    
    report_path = os.path.join(output_dir, "informe_eda.md")
    with open(report_path, 'w', encoding='utf-8') as f_rep:
        f_rep.write(report_content)
        
    print(f"\n[OK] EDA completado con éxito.")
    print(f" - Gráficos generados en: {output_dir}/")
    print(f" - Informe detallado en: {report_path}")
    
    return report_path

if __name__ == "__main__":
    run_eda()
