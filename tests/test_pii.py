from app.security.pii import PIIMasker

m = PIIMasker(use_presidio=False)


def test_masks_common_indian_banking_pii():
    t = m.mask("PAN ABCDE1234F aadhaar 1234 5678 9012 phone +91 9876543210 acct 500100200301 mail a@b.com")
    for raw in ("ABCDE1234F", "1234 5678 9012", "9876543210", "500100200301", "a@b.com"):
        assert raw not in t


def test_leaves_normal_text():
    assert m.mask("What is the forex markup fee?") == "What is the forex markup fee?"
