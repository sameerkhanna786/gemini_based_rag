import unittest

from fetal_rag.fetch import (
    _candidate_pdf_urls,
    _deprecated_ncbi_ftp_url,
    _extract_pmcid_from_url,
    _ncbi_ftp_https_url,
    pmc_article_url,
    pmc_oa_url,
    pmc_pdf_url,
)


class FetchTest(unittest.TestCase):
    def test_pmc_pdf_url(self):
        self.assertEqual(
            pmc_pdf_url("pmc5504265"),
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC5504265/pdf/",
        )

    def test_pmc_pdf_url_rejects_non_pmcid(self):
        with self.assertRaises(ValueError):
            pmc_pdf_url("27885428")

    def test_pmc_oa_url(self):
        self.assertEqual(
            pmc_oa_url("PMC5504265"),
            "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id=PMC5504265",
        )

    def test_pmc_article_url(self):
        self.assertEqual(
            pmc_article_url("PMC5504265"),
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC5504265/",
        )

    def test_ncbi_ftp_url_converts_to_https(self):
        self.assertEqual(
            _ncbi_ftp_https_url(
                "ftp://ftp.ncbi.nlm.nih.gov/pub/pmc/oa_pdf/82/40/example.pdf"
            ),
            "https://ftp.ncbi.nlm.nih.gov/pub/pmc/oa_pdf/82/40/example.pdf",
        )

    def test_deprecated_ncbi_ftp_url(self):
        self.assertEqual(
            _deprecated_ncbi_ftp_url(
                "https://ftp.ncbi.nlm.nih.gov/pub/pmc/oa_pdf/82/40/example.pdf"
            ),
            "https://ftp.ncbi.nlm.nih.gov/pub/pmc/deprecated/oa_pdf/82/40/example.pdf",
        )

    def test_deprecated_ncbi_ftp_url_ignores_non_oa_paths(self):
        self.assertEqual(
            _deprecated_ncbi_ftp_url(
                "https://ftp.ncbi.nlm.nih.gov/pub/pmc/readme.txt"
            ),
            "",
        )

    def test_candidate_pdf_urls_include_direct_pdf_url(self):
        self.assertIn(
            "https://example.org/article.pdf",
            _candidate_pdf_urls("https://example.org/article.pdf"),
        )

    def test_extract_pmcid_from_url(self):
        self.assertEqual(
            _extract_pmcid_from_url(
                "https://pmc.ncbi.nlm.nih.gov/articles/PMC12734337/"
            ),
            "PMC12734337",
        )
        self.assertEqual(
            _extract_pmcid_from_url(
                "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5483622/"
            ),
            "PMC5483622",
        )


if __name__ == "__main__":
    unittest.main()
