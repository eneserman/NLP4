# İlayda Şenel – Görev 2 – Testler

Repo: https://github.com/eneserman/NLP4 (Enes seni collaborator olarak ekledi; daveti GitHub'dan kabul et.)
Her şeyi **kendi GitHub hesabından** yap. Commit mesajları İngilizce olsun.

## 1. Görevini yap

`tests/test_dedup.py` dosyasını yaz. `src/dedup.py` için: `duplicate_key` (noktalama ve boşluk farkı olan iki cümle aynı anahtar, farklı cümleler farklı anahtar), `jaccard` (aynı küme için 1, ortak elemanı olmayan için 0), `NearDuplicateIndex` (tek karakter farklı uzun cümleyi yakalıyor mu). `tests/test_data.py` örnek alınabilir.
Çalıştırma: `python -m pytest tests/test_dedup.py -q`
Commit mesajı: `Add deduplication tests`

Bilgisayara bir şey kurmak şart değil: GitHub sitesinde **Add file → Upload files** ya da **Create new file** yeterli.

## 2. Katkı dosyanı ekle

Görevi **bitirdikten sonra**, repoda `contributions/` klasörüne şu adla yeni dosya aç:

    ILAYDA_SENEL_2309011159_ilaydasenel.md   (dosya adı tam olarak böyle olmalı)

Aşağıdaki metni içine yapıştır ve **gerçekte yaptığına göre düzelt**. Yapmadığın bir cümle varsa sil; hoca sorabilir.
Commit mesajı: `Add contribution file`

---

# İlayda Şenel

- Student ID: 2309011159
- GitHub: ilaydasenel

## Contribution

I wrote `tests/test_dedup.py`, which tests the duplicate detection in `src/dedup.py`: the duplicate key ignores punctuation and spacing, the Jaccard similarity on known sets, and the near-duplicate index on a long sentence that differs by one character.
The tests pass with `python -m pytest tests/test_dedup.py -q`.
