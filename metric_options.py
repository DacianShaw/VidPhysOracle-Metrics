"""Shared composite-score options for rigid, soft-body, and fluid evaluators."""


def add_legacy_totals_argument(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--legacy_totals", action="store_true",
        help="Include the paper's material Unified Physical Consistency Score (default).",
    )
    group.add_argument(
        "--no_legacy_totals", dest="legacy_totals", action="store_false",
        help="Omit material composite scores and sub-scores; retain raw measurements.",
    )
    parser.set_defaults(legacy_totals=True)
