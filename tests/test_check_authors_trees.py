from scripts.check_authors_trees import assemble_tree


def test_assembly_follows_the_authors_rules():
    expansions = {
        "root": {
            "child_nodes": [
                {
                    "prem_gen_method": "logical relation",
                    "child_nodes": ["a", "dropped", "root"],
                    "mnli_relations": ["neutral-entail", "neutral-neutral", "entail-entail"],
                }
            ]
        },
        "a": {
            "child_nodes": [
                {
                    "prem_gen_method": "perturbation",
                    "child_nodes": [f"c{i}" for i in range(7)],
                    "mnli_relations": ["entail-entail"] * 7,
                }
            ]
        },
    }
    tree = assemble_tree("root", expansions, {"root": 0.5, "a": 0.9, "dropped": 0.1})
    assert [tree.nodes[i].statement for i in tree.nodes["0"].children] == ["a"]
    corrections = tree.nodes[tree.nodes["0"].children[0]].children
    assert [tree.nodes[i].statement for i in corrections] == ["c0", "c1", "c2", "c3", "c4"]
