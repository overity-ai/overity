"""
Utility to display tree
=======================

**May 2026**

- Florian Dupeyron (florian.dupeyron@mugcat.fr)

> This file is part of the Overity.ai project, and is licensed under
> the terms of the Apache 2.0 license. See the LICENSE file for more
> information.
"""


def tree_display(tree_name, x):
    def inner_display(idt, idt_spec, txt, children, last=False):
        output = ""

        # Build the indentation
        idt_item = ""

        if idt_spec in {"-", "- "}:
            idt_item = "└─ " if last else "├─ "
        elif idt_spec != "":
            idt_item = idt_spec + " "

        # Display the item
        output += f"{idt}{idt_item}{txt}\n"

        # Display children
        idt_new = ""

        if idt_spec in {"-", "- "} and not last:
            idt_new = "│  "
        elif idt_spec != "":
            idt_new = "   "

        i = 0
        while i < len(children):
            # get element
            c_idt_spec, c_txt, c_children = children[i]
            is_last = i == len(children) - 1

            # display
            output += inner_display(
                idt + idt_new, c_idt_spec, c_txt, c_children, last=is_last
            )

            # Next iteration
            i += 1

        # Check if need to add a separation line
        if idt_spec == "- ":
            output += idt + idt_new + "\n"

        return output

    return inner_display("", "", tree_name, x, last=True)


# WORKPOINT

# Example Usage:
# tree = (
#     (
#         "- ", "Report: da64efb1-382d-4b43-89b9-4033db7e2f2d (optimization)", (
#             ("-", "Stage: Operation", ()),
#             ("-", "Status: Success", ()),
#             ("-", "Method: csrr_feature_randomforest_train (Method to train a random forest on the CSRR classification dataset)", (
#                 ("•", "kind: training-optimization", ()),
#                 ("•", "commit: xxxxxxxxxxxxxxxxxx", ()),
#                 ("•", "context: {dataset_prefix = \"2026-S21-Nelco-3anneaux-features\", n_estimators = 100}", ())
#             ))
#         )
#     ),
#
#     (
#         "- ", "Report: da64efb1-382d-4b43-89b9-4033db7e2f2d (optimization)", (
#             ("-", "Stage: Operation", ()),
#             ("-", "Status: Success", ()),
#             ("-", "Method: csrr_feature_randomforest_train (Method to train a random forest on the CSRR classification dataset)", (
#                 ("•", "kind: training-optimization", ()),
#                 ("•", "commit: xxxxxxxxxxxxxxxxxx", ()),
#                 ("•", "context: {dataset_prefix = \"2026-S21-Nelco-3anneaux-features\", n_estimators = 100}", ())
#             ))
#         )
#     )
# )
# print(tree_display("GENERATION", tree))

# Example output:
# GENERATION
# ├─ Report: da64efb1-382d-4b43-89b9-4033db7e2f2d (optimization)
# │  ├─ Stage: Operation
# │  ├─ Status: Success
# │  └─ Method: csrr_feature_randomforest_train (Method to train a random forest on the CSRR classification dataset)
# │     • kind: training-optimization
# │     • commit: xxxxxxxxxxxxxxxxxx
# │     • context: {dataset_prefix = "2026-S21-Nelco-3anneaux-features", n_estimators = 100}
# │
# └─ Report: da64efb1-382d-4b43-89b9-4033db7e2f2d (optimization)
#    ├─ Stage: Operation
#    ├─ Status: Success
#    └─ Method: csrr_feature_randomforest_train (Method to train a random forest on the CSRR classification dataset)
#       • kind: training-optimization
#       • commit: xxxxxxxxxxxxxxxxxx
#       • context: {dataset_prefix = "2026-S21-Nelco-3anneaux-features", n_estimators = 100}
