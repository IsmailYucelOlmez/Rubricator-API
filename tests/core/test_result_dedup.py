from app.core.result_dedup import book_key, drop_duplicates_and_bundles, is_bundle


def _rows(*pairs):
    return [{"isbn13": str(i), "title": title, "authors": authors} for i, (title, authors) in enumerate(pairs)]


def _isbns(rows):
    return [row["isbn13"] for row in rows]


def test_bundle_titles_are_detected():
    assert is_bundle("Kanıt Peşinde Seti (5 Kitap)")
    assert is_bundle("Yapay Zeka ve İnsanlığın Geleceği (4 Kitap Set)")
    assert is_bundle("Harry Potter Kutulu Set")
    assert is_bundle("SETİ")


def test_ordinary_titles_are_not_bundles():
    assert not is_bundle("Settar'ın Yolculuğu")
    assert not is_bundle("Ölmeden Önce Okunması Gereken 1001 Kitap")
    assert not is_bundle("Dark Polisiye - İkinci Kitap")
    assert not is_bundle(None)


def test_book_key_ignores_case_punctuation_edition_and_coauthors():
    assert book_key("KIZIL DOSYA (Ciltli)", "Sir Arthur Conan Doyle") == book_key(
        "Kızıl Dosya", "sir arthur conan doyle;Çevirmen"
    )


def test_book_key_keeps_different_volumes_apart():
    assert book_key("Dark Polisiye - İkinci Kitap", "Osman Aysu") != book_key(
        "Dark Polisiye - Birinci Kitap", "Osman Aysu"
    )


def test_same_title_by_different_authors_is_kept():
    rows = _rows(("Kır Çiçeği", "Burhan Cahit Morkaya"), ("Kır Çiçeği", "Başka Yazar"))
    assert _isbns(drop_duplicates_and_bundles(rows, dict, limit=2)) == ["0", "1"]


def test_first_listing_wins():
    rows = _rows(("Aynı", "A"), ("Başka", "B"), ("aynı!", "a"))
    assert _isbns(drop_duplicates_and_bundles(rows, dict, limit=3)) == ["0", "1"]


def test_bundles_are_dropped_when_enough_books_remain():
    rows = _rows(("Seti (3 Kitap)", "A"), ("Bir", "A"), ("İki", "B"))
    assert _isbns(drop_duplicates_and_bundles(rows, dict, limit=2)) == ["1", "2"]


def test_bundles_fill_the_gap_when_books_run_out():
    rows = _rows(("Seti (3 Kitap)", "A"), ("Bir", "A"), ("Kutulu Set", "B"))
    assert _isbns(drop_duplicates_and_bundles(rows, dict, limit=2)) == ["1", "0"]


def test_rows_without_title_or_author_are_not_merged():
    rows = _rows((None, None), ("", ""))
    assert _isbns(drop_duplicates_and_bundles(rows, dict, limit=2)) == ["0", "1"]
