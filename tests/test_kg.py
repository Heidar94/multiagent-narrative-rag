from src.eval.kg_checks import check_script
from src.kg.build_graph import build_graph, first_run_end


def test_first_run_end():
    assert first_run_end([1, 2, 3, 10, 500, 501]) == 10
    assert first_run_end([5]) == 5


def test_alias_resolution(kg):
    assert kg.resolve("Luffy") == "Monkey D. Luffy"
    assert kg.resolve("LUFFY") == "Monkey D. Luffy"
    assert kg.resolve("Luffy-tarou") == "Monkey D. Luffy"
    assert kg.resolve("Cat Burglar") == "Nami"
    assert kg.resolve("Nadie Existe") is None


def test_status_at_cut(kg):
    assert kg.status_at("Ace", 5) == "alive"
    assert kg.status_at("Ace", 6) == "dead"          # override: muere en el 6
    assert kg.status_at("Ace", 2) == "not_debuted"   # debuta en el 5
    assert kg.status_at("Yamato", 8) == "not_debuted"
    assert kg.status_at("Yamato", 9) == "alive"
    assert kg.status_at("Fulano", 9) == "unknown_entity"


def test_heuristic_death_without_override(articles, redirects):
    from src.kg.queries import KnowledgeGraph

    g = KnowledgeGraph(build_graph(articles, redirects, {}))
    node = g.node("Ace")
    # apariciones en presente: cap. 5 (el 6 es flashback) -> muere al final de su primera racha
    assert node["death_chapter"] == 5 and node["death_source"] == "heuristic"


def test_affiliation_checks(kg):
    assert kg.membership("Nami", "Straw Hat Pirates") == "member"
    assert kg.membership("Nami", "Whitebeard Pirates") == "none"
    assert kg.membership("Nami", "Will of D.") == "former"
    assert kg.check_affiliation("Nami", "Whitebeard Pirates")["severity"] == "error"
    assert kg.check_affiliation("Nami", "Straw Hat Pirates") is None


def test_check_entities_flashback_allows_dead(kg):
    kinds = {i["type"] for i in kg.check_entities(["Ace", "Yamato", "Fulano"], 7)}
    assert kinds == {"dead", "not_debuted", "unknown_entity"}
    assert [i["type"] for i in kg.check_entities(["Ace"], 7, flashback=True)] == []


def test_mentions_and_lookup(kg):
    m = dict((node, form) for form, node in kg.find_mentions("Luffy y Ace pelean; Nami mira"))
    assert set(m) == {"Monkey D. Luffy", "Portgas D. Ace", "Nami"}
    f = kg.lookup("Luffy", 6)
    assert f["status_at_cut"] == "alive" and "Straw Hat Pirates" in f["affiliations"]
    assert kg.characters_in_chapter(6, only_present=True) == ["Monkey D. Luffy", "Nami"] or \
        set(kg.characters_in_chapter(6, only_present=True)) == {"Monkey D. Luffy", "Nami"}


SCRIPT = """# Título

## Escena 1 — Muelle [PRESENTE]
**Viñeta 1** · plano general
Descripción: Luffy corre.
- LUFFY: "¡Vamos!"
- ACE: "Hola, hermano."
- SFX: ¡BOOM!

## Escena 2 — Recuerdo [FLASHBACK]
**Viñeta 1** · primer plano
Descripción: Ace sonríe.
- ACE: "Cuida de ti."
- YAMATO: "Hola."
"""


def test_check_script(kg):
    res = check_script(SCRIPT, kg, chapter=7)
    types = [(e["type"], e["scene"]) for e in res["errors"]]
    assert ("dead_speaker", 1) in types           # Ace habla en presente estando muerto
    assert all(e["scene"] != 2 for e in res["errors"])  # flashback: Ace permitido
    assert res["n_scenes"] == 2
    # Yamato no ha debutado, pero habla en flashback: no es error
    assert not any(e["entity"] == "Yamato" for e in res["errors"])
