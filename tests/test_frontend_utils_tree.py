"""
Unit tests for frontend/utils/tree.py
"""

from overity.frontend.utils.tree import tree_display


class TestTreeDisplay:
    """Tests for tree_display function"""

    def test_root_only(self):
        """Test displaying a tree with a single root and no children"""
        assert tree_display("Root", ()) == "Root\n"

    def test_single_child(self):
        """Test displaying a root with a single child"""
        tree = (("-", "Child", ()),)

        assert tree_display("Root", tree) == "Root\n└─ Child\n"

    def test_multiple_children_connectors(self):
        """Test that non-last children use ├─ and last child uses └─"""
        tree = (
            ("-", "A", ()),
            ("-", "B", ()),
            ("-", "C", ()),
        )

        assert tree_display("Root", tree) == "Root\n├─ A\n├─ B\n└─ C\n"

    def test_nested_children(self):
        """Test children are indented below their parent"""
        tree = (("-", "Parent", (("•", "leaf1", ()), ("•", "leaf2", ()))),)

        assert tree_display("Root", tree) == "Root\n└─ Parent\n   • leaf1\n   • leaf2\n"

    def test_vertical_prefix_for_following_siblings(self):
        """Test that │ prefix is propagated to deeper levels of non-last items"""
        tree = (
            ("- ", "First", (("-", "Child", (("•", "leaf", ()),)),)),
            ("- ", "Second", ()),
        )

        expected = "Root\n├─ First\n│  └─ Child\n│     • leaf\n│  \n└─ Second\n   \n"

        assert tree_display("Root", tree) == expected

    def test_dash_space_adds_separation_line(self):
        """Test that "- " items are followed by a separation line"""
        tree = (
            ("- ", "First", ()),
            ("- ", "Second", ()),
        )

        assert tree_display("Root", tree) == "Root\n├─ First\n│  \n└─ Second\n   \n"

    def test_dash_spec_has_no_separation_line(self):
        """Test that "-" items are not followed by a separation line"""
        tree = (
            ("-", "First", ()),
            ("-", "Second", ()),
        )

        assert tree_display("Root", tree) == "Root\n├─ First\n└─ Second\n"

    def test_custom_idt_spec(self):
        """Test a custom indentation spec is used as item prefix"""
        tree = (("•", "kind: training-optimization", ()),)

        assert tree_display("Root", tree) == "Root\n• kind: training-optimization\n"

    def test_deep_nesting(self):
        """Test indentation accumulates over nesting levels"""
        tree = (("-", "Level 1", (("-", "Level 2", (("•", "leaf", ()),)),)),)

        assert (
            tree_display("Root", tree)
            == "Root\n└─ Level 1\n   └─ Level 2\n      • leaf\n"
        )


class TestTreeDisplayDocumentedExample:
    """Test the example documented in the tree module comments"""

    @staticmethod
    def make_report():
        """Build a report item as documented in the module example"""
        return (
            "- ",
            "Report: da64efb1-382d-4b43-89b9-4033db7e2f2d (optimization)",
            (
                ("-", "Stage: Operation", ()),
                ("-", "Status: Success", ()),
                (
                    "-",
                    "Method: csrr_feature_randomforest_train (Method to train a random forest on the CSRR classification dataset)",
                    (
                        ("•", "kind: training-optimization", ()),
                        ("•", "commit: xxxxxxxxxxxxxxxxxx", ()),
                        (
                            "•",
                            'context: {dataset_prefix = "2026-S21-Nelco-3anneaux-features", n_estimators = 100}',
                            (),
                        ),
                    ),
                ),
            ),
        )

    def test_documented_example_output(self):
        """Test that the documented example produces the documented output"""
        expected = (
            "GENERATION\n"
            "├─ Report: da64efb1-382d-4b43-89b9-4033db7e2f2d (optimization)\n"
            "│  ├─ Stage: Operation\n"
            "│  ├─ Status: Success\n"
            "│  └─ Method: csrr_feature_randomforest_train (Method to train a random forest on the CSRR classification dataset)\n"
            "│     • kind: training-optimization\n"
            "│     • commit: xxxxxxxxxxxxxxxxxx\n"
            '│     • context: {dataset_prefix = "2026-S21-Nelco-3anneaux-features", n_estimators = 100}\n'
            "│  \n"
            "└─ Report: da64efb1-382d-4b43-89b9-4033db7e2f2d (optimization)\n"
            "   ├─ Stage: Operation\n"
            "   ├─ Status: Success\n"
            "   └─ Method: csrr_feature_randomforest_train (Method to train a random forest on the CSRR classification dataset)\n"
            "      • kind: training-optimization\n"
            "      • commit: xxxxxxxxxxxxxxxxxx\n"
            '      • context: {dataset_prefix = "2026-S21-Nelco-3anneaux-features", n_estimators = 100}\n'
            "   \n"
        )

        assert (
            tree_display("GENERATION", (self.make_report(), self.make_report()))
            == expected
        )
