import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bin"))

import networkx as nx  # noqa: E402

from proteo_prism.gene_ontology import (  # noqa: E402
    STRICT_BACKBONE_RELATIONS,
    create_ontology_dictionaries_full,
    read_go_graph,
)

OBO = ROOT / "data" / "go-basic.obo"


@unittest.skipUnless(OBO.is_file(), "data/go-basic.obo missing")
class StrictExpansionTest(unittest.TestCase):
    def test_only_is_a_part_of_remain(self):
        g = read_go_graph(str(OBO), STRICT_BACKBONE_RELATIONS)
        self.assertEqual({k for _, _, k in g.edges(keys=True)}, set(STRICT_BACKBONE_RELATIONS))
        self.assertTrue(nx.is_directed_acyclic_graph(g))

    def test_legacy_default_unchanged(self):
        g = read_go_graph(str(OBO))
        self.assertIn("regulates", {k for _, _, k in g.edges(keys=True)})

    def test_ancestors_shrink_and_are_subset(self):
        p_leg, _, _ = create_ontology_dictionaries_full(str(OBO))
        p_str, _, _ = create_ontology_dictionaries_full(str(OBO), relations=STRICT_BACKBONE_RELATIONS)
        for go in ["GO:0043066", "GO:0050790"]:  # regulation-type BP terms
            self.assertTrue(p_str[go] <= p_leg[go])
        self.assertLess(len(p_str["GO:0043066"]), len(p_leg["GO:0043066"]))


if __name__ == "__main__":
    unittest.main()

