import re

def extract_categories(wikitext: str) -> list[str]:
    """Extrae las categorías declaradas en el wikitext [[Category:Nombre]]."""
    if not wikitext:
        return []
    matches = re.findall(r'\[\[Category:(.*?)\]\]', wikitext, flags=re.IGNORECASE)
    categories = []
    for cat in matches:
        # A veces viene [[Category:Pirates|Luffy]]
        clean_cat = cat.split('|')[0].strip()
        if clean_cat:
            categories.append(clean_cat)
    return categories

def clean_wikitext(text: str) -> str:
    """
    Limpia la sintaxis MediaWiki y la transforma en Markdown estructurado y legible.
    Ideal para chunks de RAG sin ruido de plantillas o metadatos de renderizado.
    """
    if not text:
        return ""

    # 1. Eliminar comentarios HTML <!-- ... -->
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)

    # 2. Eliminar referencias y citas <ref>...</ref> y <ref ... />
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<ref[^/>]*/>', '', text, flags=re.IGNORECASE)

    # 3. Reemplazar saltos de línea HTML <br> y quitar otras etiquetas HTML
    text = re.sub(r'<(br|hr)\s*/?>', '\n', text, flags=re.IGNORECASE)
    text = re.sub(r'<[^>]+>', '', text)

    # 4. Eliminar enlaces a archivos/imágenes [[File:...]] o [[Image:...]]
    # Manejar anidamiento simple de enlaces dentro de imágenes
    text = re.sub(r'\[\[(File|Image):[^\[\]]*(?:\[\[[^\[\]]*\]\][^\[\]]*)*\]\]', '', text, flags=re.IGNORECASE)

    # 5. Eliminar declaraciones de categorías del cuerpo del texto
    text = re.sub(r'\[\[Category:.*?\]\]', '', text, flags=re.IGNORECASE)

    # 6. Eliminar plantillas MediaWiki {{...}} recursivamente (hasta 6 niveles de anidamiento)
    for _ in range(6):
        prev = text
        text = re.sub(r'\{\{[^{}]*\}\}', '', text, flags=re.DOTALL)
        if text == prev:
            break

    # 7. Eliminar tablas MediaWiki {| ... |}
    text = re.sub(r'\{\|.*?\|\}', '', text, flags=re.DOTALL)

    # 8. Transformar enlaces de wikitext [[Destino|Texto visible]] -> Texto visible, o [[Destino]] -> Destino
    def replace_wikilink(match):
        target = match.group(1)
        if '|' in target:
            return target.split('|')[-1].strip()
        return target.strip()

    text = re.sub(r'\[\[([^\[\]]+)\]\]', replace_wikilink, text)

    # 9. Limpiar enlaces externos [http://url texto] -> texto
    text = re.sub(r'\[https?://[^\s\]]+\s+([^\]]+)\]', r'\1', text)
    text = re.sub(r'\[https?://[^\]]+\]', '', text)

    # 10. Formato de texto MediaWiki a Markdown:
    # '''''negrita y cursiva''''' -> **_texto_**
    text = re.sub(r"'''''(.*?)'''''", r'**_\1_**', text)
    # '''negrita''' -> **texto**
    text = re.sub(r"'''(.*?)'''", r'**\1**', text)
    # ''cursiva'' -> *texto*
    text = re.sub(r"''(.*?)''", r'*\1*', text)

    # 11. Normalizar encabezados MediaWiki == Titulo == a Markdown
    text = re.sub(r'^====\s*(.*?)\s*====\s*$', r'#### \1', text, flags=re.MULTILINE)
    text = re.sub(r'^===\s*(.*?)\s*===\s*$', r'### \1', text, flags=re.MULTILINE)
    text = re.sub(r'^==\s*(.*?)\s*==\s*$', r'## \1', text, flags=re.MULTILINE)

    # 12. Quitar directivas mágicas de MediaWiki (__TOC__, __NOTOC__, etc.)
    text = re.sub(r'__[A-Z]+__', '', text)

    # 13. Limpiar líneas vacías excesivas y espacios en blanco residuales
    lines = [line.strip() for line in text.split('\n')]
    cleaned_text = '\n'.join(lines)
    cleaned_text = re.sub(r'\n{3,}', '\n\n', cleaned_text)

    return cleaned_text.strip()
