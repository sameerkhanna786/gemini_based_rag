import unittest

from fetal_rag.references import (
    parse_numbered_references,
    parse_primary_source_inventory,
)


class ReferencesTest(unittest.TestCase):
    def test_parse_primary_source_inventory_row(self):
        spec = """
### 7.2 Primary Source Inventory
| Source ID | Citation | Modality | DOI | PMID | PMCID | Open-access URL |
|---|---|---|---|---|---|---|
| LUIS_2025 | Luis A et al. Example. | MRI | 10.1000/example | 123 | PMC123 | https://pmc.ncbi.nlm.nih.gov/articles/PMC123/ |
### 7.3 Next
"""
        entries = parse_primary_source_inventory(spec)
        self.assertEqual(entries[0]["source_id"], "LUIS_2025")
        self.assertEqual(entries[0]["doi"], "10.1000/example")
        self.assertEqual(entries[0]["pmcid"], "PMC123")


    def test_parse_numbered_references(self):
        spec = """
## References
[1] Example A. doi:10.1000/example https://example.com/paper
"""
        entries = parse_numbered_references(spec)
        self.assertEqual(entries[0]["source_id"], "REF_001")
        self.assertEqual(entries[0]["urls"], ["https://example.com/paper"])

    def test_extract_url_keeps_balanced_parentheses(self):
        spec = """
## References
[1] SMFM. https://www.ajog.org/article/S0002-9378(18)30391-8/fulltext
"""
        entries = parse_numbered_references(spec)
        self.assertEqual(
            entries[0]["urls"],
            ["https://www.ajog.org/article/S0002-9378(18)30391-8/fulltext"],
        )


if __name__ == "__main__":
    unittest.main()
