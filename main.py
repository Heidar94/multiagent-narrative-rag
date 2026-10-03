"""
Pipeline de Tratamiento de Datos y EDA para Sistema RAG sobre One Piece Wiki
"""
import argparse
from src.extractor import extract_and_clean_dataset
from src.eda import run_eda

def main():
    parser = argparse.ArgumentParser(description="Pipeline de Tratamiento de Datos y EDA de One Piece Wiki")
    parser.add_argument("--xml", default="recursos/onepiece_pages_current.xml", help="Ruta al archivo XML de la wiki")
    parser.add_argument("--output_jsonl", default="data/onepiece_clean.jsonl", help="Ruta de salida para artículos limpios")
    parser.add_argument("--max_pages", type=int, default=None, help="Límite de páginas a procesar (para pruebas)")
    parser.add_argument("--skip_extraction", action="store_true", help="Saltar extracción si ya existe data/onepiece_clean.jsonl")
    
    args = parser.parse_args()
    
    print("=" * 65)
    print(" PIPELINE DE INGESTIÓN, LIMPIEZA Y EDA - ONE PIECE RAG")
    print("=" * 65)
    
    if not args.skip_extraction:
        print("\n>>> PASO 1: Extracción, Limpieza de Wikitext y Metadatos...")
        extract_and_clean_dataset(
            xml_path=args.xml,
            output_jsonl=args.output_jsonl,
            max_pages=args.max_pages
        )
    else:
        print("\n>>> Saltando extracción (--skip_extraction activado).")

    print("\n>>> PASO 2: Análisis Exploratorio de Datos (EDA) y Generación de Gráficos...")
    run_eda()
    
    print("\n" + "=" * 65)
    print(" ¡PROCESO COMPLETADO!")
    print(" - Dataset limpio: data/onepiece_clean.jsonl")
    print(" - Metadatos CSV: data/articles_metadata.csv")
    print(" - Gráficos e informe EDA: eda_results/informe_eda.md")
    print("=" * 65)

if __name__ == "__main__":
    main()
