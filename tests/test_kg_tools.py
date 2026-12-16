import json

from rdflib import Graph, Literal, RDF

from kg.build_cefr_lexicon import headword_variants
from kg.export_rdf import RAGE, RAGE_BASE_IRI, export, uri, write_queries


def test_headword_variants_normalizes_unicode_quotes_without_mojibake():
    value = "  DON\u2019T / \u2018Quoted\u2019 / \uff02Title\uff02  "
    assert headword_variants(value) == ["don't", "'quoted'", '"title"']


def test_rdf_export_uses_stable_namespace_and_links_payload(tmp_path):
    payload = {
        "directed": True,
        "multigraph": False,
        "graph": {},
        "nodes": [
            {
                "id": "lex:coffee.n",
                "kind": "lexical",
                "label": "coffee (noun)",
                "cefr": "A1",
                "pos": "NOUN",
                "features": {"freq_zipf": 4.86},
            },
            {
                "id": "scenario:ordering_at_a_cafe",
                "kind": "scenario",
                "label": "ordering at a cafe",
            },
        ],
        "links": [
            {
                "source": "lex:coffee.n",
                "target": "scenario:ordering_at_a_cafe",
                "rel": "relevant_to",
            }
        ],
    }
    graph_path = tmp_path / "graph.json"
    ttl_path = tmp_path / "graph.ttl"
    query_path = tmp_path / "queries.sparql"
    graph_path.write_text(json.dumps(payload), encoding="utf-8")

    export(graph_path, ttl_path)
    write_queries(query_path)
    rdf = Graph().parse(ttl_path, format="turtle")

    coffee = uri("lex:coffee.n")
    topic = uri("scenario:ordering_at_a_cafe")
    assert str(coffee).startswith(RAGE_BASE_IRI)
    assert (coffee, RDF.type, RAGE.Construction) in rdf
    assert (coffee, RAGE.kind, Literal("lexical")) in rdf
    assert (coffee, RAGE.relevant_to, topic) in rdf
    assert f"PREFIX rage: <{RAGE_BASE_IRI}>" in query_path.read_text(
        encoding="utf-8"
    )
