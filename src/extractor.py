import os
import json
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime
from tqdm import tqdm
from src.cleaner import clean_wikitext, extract_categories

XML_NS = '{http://www.mediawiki.org/xml/export-0.11/}'

def extract_and_clean_dataset(
    xml_path: str = "recursos/onepiece_pages_current.xml",
    output_jsonl: str = "data/onepiece_clean.jsonl",
    output_metadata_csv: str = "data/articles_metadata.csv",
    min_char_length: int = 150,
    max_pages: int = None
):
    """
    Parsea en streaming el volcado XML de MediaWiki.
    Filtra páginas principales (ns=0, no redirects), limpia el texto,
    extrae metadatos y guarda los resultados listos para RAG y EDA.
    """
    os.makedirs(os.path.dirname(output_jsonl), exist_ok=True)
    
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Iniciando procesamiento de {xml_path}...")
    
    # Contadores para el EDA
    namespace_counts = Counter()
    total_pages_seen = 0
    redirect_count = 0
    processed_articles = 0
    discarded_short_count = 0

    articles_meta_records = []
    
    with open(output_jsonl, 'w', encoding='utf-8') as f_out:
        context = ET.iterparse(xml_path, events=('end',))
        
        for event, elem in tqdm(context, desc="Procesando páginas XML", unit=" pag"):
            if elem.tag == f"{XML_NS}page":
                total_pages_seen += 1
                
                ns_el = elem.find(f"{XML_NS}ns")
                title_el = elem.find(f"{XML_NS}title")
                redirect_el = elem.find(f"{XML_NS}redirect")
                id_el = elem.find(f"{XML_NS}id")
                
                ns_val = ns_el.text.strip() if ns_el is not None and ns_el.text else "unknown"
                namespace_counts[ns_val] += 1
                
                title = title_el.text.strip() if title_el is not None and title_el.text else "Untitled"
                page_id = id_el.text.strip() if id_el is not None and id_el.text else str(total_pages_seen)
                
                is_redirect = redirect_el is not None
                if is_redirect:
                    redirect_count += 1

                # Solo procesamos namespace 0 (artículos enciclopédicos) que no sean redirecciones
                if ns_val == "0" and not is_redirect:
                    rev_el = elem.find(f"{XML_NS}revision")
                    raw_text = ""
                    timestamp = ""
                    if rev_el is not None:
                        text_el = rev_el.find(f"{XML_NS}text")
                        raw_text = text_el.text if text_el is not None and text_el.text else ""
                        time_el = rev_el.find(f"{XML_NS}timestamp")
                        timestamp = time_el.text if time_el is not None and time_el.text else ""
                    
                    # 1. Extracción de categorías antes de la limpieza
                    categories = extract_categories(raw_text)
                    
                    # 2. Limpieza de wikitext a Markdown limpio
                    clean_text = clean_wikitext(raw_text)
                    clean_chars = len(clean_text)
                    clean_words = len(clean_text.split())
                    
                    # 3. Filtrado de páginas mínimas / desambiguaciones vacías
                    if clean_chars >= min_char_length:
                        url = f"https://onepiece.fandom.com/wiki/{title.replace(' ', '_')}"
                        
                        doc = {
                            "id": page_id,
                            "title": title,
                            "url": url,
                            "timestamp": timestamp,
                            "categories": categories,
                            "num_categories": len(categories),
                            "raw_char_len": len(raw_text),
                            "clean_char_len": clean_chars,
                            "clean_word_len": clean_words,
                            "text": clean_text
                        }
                        
                        f_out.write(json.dumps(doc, ensure_ascii=False) + '\n')
                        
                        # Guardar metadatos para análisis rápido en EDA
                        articles_meta_records.append({
                            "id": page_id,
                            "title": title,
                            "categories": ";".join(categories),
                            "num_categories": len(categories),
                            "raw_chars": len(raw_text),
                            "clean_chars": clean_chars,
                            "clean_words": clean_words,
                            "url": url
                        })
                        
                        processed_articles += 1
                    else:
                        discarded_short_count += 1
                
                # Liberar memoria de ElementTree
                elem.clear()
                
                if max_pages and processed_articles >= max_pages:
                    print(f"\nAlcanzado límite de prueba: {max_pages} artículos.")
                    break

    # Guardar dataframe de metadatos para EDA
    import pandas as pd
    df_meta = pd.DataFrame(articles_meta_records)
    df_meta.to_csv(output_metadata_csv, index=False, encoding='utf-8')
    
    # Resumen del proceso
    summary = {
        "total_pages_seen": total_pages_seen,
        "namespace_distribution": dict(namespace_counts),
        "total_redirects": redirect_count,
        "articles_processed_valid": processed_articles,
        "articles_discarded_short": discarded_short_count,
        "output_jsonl": output_jsonl,
        "output_metadata_csv": output_metadata_csv
    }
    
    with open("data/parsing_summary.json", 'w', encoding='utf-8') as f_sum:
        json.dump(summary, f_sum, indent=2, ensure_ascii=False)
        
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Procesamiento completado:")
    print(f" - Páginas totales examinadas: {total_pages_seen:,}")
    print(f" - Artículos principales válidos procesados: {processed_articles:,}")
    print(f" - Redirecciones descartadas: {redirect_count:,}")
    print(f" - Artículos descartados por muy cortos (< {min_char_length} chars): {discarded_short_count:,}")
    print(f" - Archivo guardado: {output_jsonl}")
    print(f" - Metadatos guardados para EDA: {output_metadata_csv}")
    
    return summary

if __name__ == "__main__":
    extract_and_clean_dataset()
