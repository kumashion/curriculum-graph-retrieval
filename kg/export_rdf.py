"""Export graph.json to RDF/Turtle."""

from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx
from rdflib import Graph, Literal, Namespace, RDF, URIRef
from rdflib.namespace import RDFS, XSD

from retrieval.frontier import load_graph


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
# Use a project-controlled, dereferenceable graph URL as the namespace root.
# Do not claim an unregistered w3id.org redirect.
RAGE_BASE_IRI = (
    "https://github.com/kumashion/curriculum-graph-retrieval/"
    "blob/main/data/graph.json#"
)
RAGE = Namespace(RAGE_BASE_IRI)


def uri(node_id: str) -> URIRef:
    return RAGE[node_id.replace(":", "/")]


def export(graph_path: Path, out_path: Path) -> None:
    graph: nx.DiGraph = load_graph(graph_path)
    rdf = Graph()
    rdf.bind("rage", RAGE)
    rdf.bind("rdfs", RDFS)

    construction = RAGE.Construction
    for node_id, data in graph.nodes(data=True):
        subject = uri(node_id)
        rdf.add((subject, RDF.type, construction))
        rdf.add((subject, RDFS.label, Literal(data.get("label", node_id))))
        rdf.add((subject, RAGE.kind, Literal(data.get("kind", ""))))
        if data.get("cefr"):
            rdf.add((subject, RAGE.cefr, Literal(data["cefr"])))
        if data.get("pos"):
            rdf.add((subject, RAGE.pos, Literal(data["pos"])))
        if data.get("gloss"):
            rdf.add((subject, RAGE.gloss, Literal(data["gloss"])))
        features = data.get("features") or {}
        for key, value in features.items():
            if isinstance(value, (int, float)):
                rdf.add((subject, RAGE[key], Literal(value, datatype=XSD.double)))

    for source, target, data in graph.edges(data=True):
        rel = data.get("rel", "related")
        rdf.add((uri(source), RAGE[rel], uri(target)))

    out_path.write_text(rdf.serialize(format="turtle"), encoding="utf-8")
    print(f"wrote {out_path} with {len(rdf)} triples")


def write_queries(path: Path) -> None:
    queries = f"PREFIX rage: <{RAGE_BASE_IRI}>\n" + """PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

# B1 lexical constructions
SELECT ?item ?label WHERE {
  ?item rage:kind "lexical" ;
        rage:cefr "B1" ;
        rdfs:label ?label .
}
LIMIT 20

# Prerequisites for passive
SELECT ?target ?label WHERE {
  rage:gram/passive rage:prerequisite ?target .
  ?target rdfs:label ?label .
}
"""
    path.write_text(queries, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", default=str(DATA / "graph.json"))
    parser.add_argument("--out", default=str(DATA / "graph.ttl"))
    args = parser.parse_args()
    export(Path(args.graph), Path(args.out))
    write_queries(DATA / "queries.sparql")


if __name__ == "__main__":
    main()
