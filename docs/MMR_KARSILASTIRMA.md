# MMR Karşılaştırma Raporu

Tarih: 2026-10-04 · Koleksiyon: `book_catalog` · Dil filtresi: `tr` · limit: 16

- **MMR kapalı:** λ=1.0, Qdrant'tan doğrudan ilk 16 sonuç (50'lik havuz yok).
- **MMR açık:** λ=0.7, 50 aday çekilip MMR ile 16 kitaba indirgeniyor.
- Her açıklama bir kez embed edilir; iki arama aynı sorgu vektörünü kullanır.
- *Ort. ikili benzerlik*: sonuç kitaplarının birbirine ortalama kosinüs benzerliği (düşük = daha çeşitli). *Ort. alaka*: sorguya ortalama benzerlik.

## Özet

| # | Açıklama | Ortak kitap | Ort. alaka (kapalı → açık) | Ort. ikili benzerlik (kapalı → açık) |
|---|---|---|---|---|
| 1 | Savaş sonrası yıkılmış bir şehirde hayatta kalmaya çalışan bir ailenin hikayesi | 9/16 | 0.708 → 0.702 | 0.765 → 0.737 |
| 2 | Gizemli bir cinayeti çözmeye çalışan zeki bir dedektifin anlatıldığı polisiye roman | 10/16 | 0.743 → 0.739 | 0.790 → 0.765 |
| 3 | Yapay zeka ve insanlığın geleceğini sorgulayan bilim kurgu | 11/16 | 0.739 → 0.736 | 0.801 → 0.779 |
| 4 | Osmanlı döneminde geçen, aşk ve entrika dolu tarihi roman | 12/16 | 0.734 → 0.733 | 0.775 → 0.764 |
| 5 | Kişisel gelişim, alışkanlıklar ve motivasyon üzerine pratik bir kitap | 13/16 | 0.747 → 0.746 | 0.775 → 0.765 |

## 1. Savaş sonrası yıkılmış bir şehirde hayatta kalmaya çalışan bir ailenin hikayesi

Ortak kitap: **9/16** · MMR'nin çıkardığı: 7 · MMR'nin eklediği: 7

### MMR kapalı (ilk sonuçlar)

| # | Kitap | Yazar | Kategori | Benzerlik | Diğer listede |
|---|---|---|---|---|---|
| 1 | Cerrahın Çantası | Nesimi Yaman | literature | 0.747 | ✓ |
| 2 | Duvarın Ardı &  Dünyanın Son İnsanları | Tuğba Coşkuner | Unknown | 0.737 | ✓ |
| 3 | Parvana’nın Yolculuğu | Deborah Ellis | literature | 0.726 | ✓ |
| 4 | Oleg Ya Da Kuşatma Altındaki Şehir | Jaap Ter Haar | Unknown | 0.707 | ✓ |
| 5 | Kır Çiçeği | Burhan Cahit Morkaya | literature | 0.706 | — |
| 6 | Babasız Evler | Heinrich Böll | literature | 0.703 | ✓ |
| 7 | Zemheride Aşk | Levent Gökmen Demirciler | literature | 0.703 | — |
| 8 | Yarından Sonra | Gillian Cross | Unknown | 0.703 | — |
| 9 | Kasımpatı | Mehmet Rıza | literature | 0.703 | — |
| 10 | Arena Bir | Morgan Rice | literature | 0.703 | ✓ |
| 11 | Halep’ten Antep’e | Mehmet Konuk | literature | 0.700 | — |
| 12 | Yosun | Rukiye Demiryürek | literature | 0.700 | — |
| 13 | Kıyamet | Mehmet Öngeoğlu | literature | 0.699 | — |
| 14 | Tülüş | Ayla Çınaroğlu | literature | 0.698 | ✓ |
| 15 | Efsun | Khatera Tughra | literature | 0.698 | ✓ |
| 16 | Savaş Işığı | Michael Ondaatje | Unknown | 0.694 | ✓ |

### MMR açık (λ=0.7)

| # | Kitap | Yazar | Kategori | Benzerlik | Diğer listede |
|---|---|---|---|---|---|
| 1 | Cerrahın Çantası | Nesimi Yaman | literature | 0.747 | ✓ |
| 2 | Duvarın Ardı &  Dünyanın Son İnsanları | Tuğba Coşkuner | Unknown | 0.737 | ✓ |
| 3 | Parvana’nın Yolculuğu | Deborah Ellis | literature | 0.726 | ✓ |
| 4 | Babasız Evler | Heinrich Böll | literature | 0.703 | ✓ |
| 5 | Oleg Ya Da Kuşatma Altındaki Şehir | Jaap Ter Haar | Unknown | 0.707 | ✓ |
| 6 | Savaş Işığı | Michael Ondaatje | Unknown | 0.694 | ✓ |
| 7 | Arena Bir | Morgan Rice | literature | 0.703 | ✓ |
| 8 | Şehir Yıkılırken | Nuri Sincanlı | Unknown | 0.691 | — |
| 9 | Mahvolmuş Bir Tanrı | Kate Atkinson | Unknown | 0.689 | — |
| 10 | Savaş ve Açlar | Hasan İzzettin Dinamo | Unknown | 0.692 | — |
| 11 | Hayatımın Rolü | Maite Carranza | Unknown | 0.688 | — |
| 12 | Franny ve Zooey | J. D. Salinger | Unknown | 0.687 | — |
| 13 | Savaştaki Kız | Sara Novic | Unknown | 0.685 | — |
| 14 | Efsun | Khatera Tughra | literature | 0.698 | ✓ |
| 15 | Tülüş | Ayla Çınaroğlu | literature | 0.698 | ✓ |
| 16 | Acımasız | Fırat Dalgıç | literature | 0.689 | — |

## 2. Gizemli bir cinayeti çözmeye çalışan zeki bir dedektifin anlatıldığı polisiye roman

Ortak kitap: **10/16** · MMR'nin çıkardığı: 6 · MMR'nin eklediği: 6

### MMR kapalı (ilk sonuçlar)

| # | Kitap | Yazar | Kategori | Benzerlik | Diğer listede |
|---|---|---|---|---|---|
| 1 | Dedektif Sensin Katil Kim? | Ali Onur Bahçeci | literature | 0.749 | ✓ |
| 2 | Ölümsüz Cümleler | Polat Onat | literature | 0.748 | ✓ |
| 3 | Kızıl Dosya (Ciltli) | Sir Arthur Conan Doyle | Unknown | 0.748 | ✓ |
| 4 | Konur Sokak Cinayet | Erkan Öztürk | Unknown | 0.748 | ✓ |
| 5 | Dark Polisiye - İkinci Kitap | Osman Aysu | literature | 0.747 | ✓ |
| 6 | Tilki | Gökçe Tuncay | literature | 0.746 | — |
| 7 | Kan Dosyası Dedektif Kemal | Erdal Tuna | Unknown | 0.745 | — |
| 8 | Genç Poe / Mary Roget'in Sırrı 2 | Cuca Canals | Unknown | 0.744 | ✓ |
| 9 | Kanıt Peşinde Seti (5 Kitap) | Cihangir Defterdar | Unknown | 0.741 | ✓ |
| 10 | Dark Dedektif-suç Öyküleri | Kolektif | literature | 0.740 | — |
| 11 | Buz Yürekler | Gençosman Denizci | Unknown | 0.739 | ✓ |
| 12 | Tanışma | Harun Korucuoğulları | literature | 0.738 | — |
| 13 | Kusursuz Plan (Dedektif Aynes) | Jean Luc Luciani | Unknown | 0.737 | ✓ |
| 14 | Şukalski’nin Sağ Gözündeki Kara Leke | Yiğit Kahraman | Unknown | 0.737 | ✓ |
| 15 | Sebaste Katili | Tolga Çağlayan | literature | 0.736 | — |
| 16 | Karanlığın Ritmi | Okan Gülüstan | Unknown | 0.735 | — |

### MMR açık (λ=0.7)

| # | Kitap | Yazar | Kategori | Benzerlik | Diğer listede |
|---|---|---|---|---|---|
| 1 | Dedektif Sensin Katil Kim? | Ali Onur Bahçeci | literature | 0.749 | ✓ |
| 2 | Morgue Sokağı Cinayetleri | Edgar Allan Poe | Unknown | 0.734 | — |
| 3 | Konur Sokak Cinayet | Erkan Öztürk | Unknown | 0.748 | ✓ |
| 4 | Kızıl Dosya (Ciltli) | Sir Arthur Conan Doyle | Unknown | 0.748 | ✓ |
| 5 | Genç Poe / Mary Roget'in Sırrı 2 | Cuca Canals | Unknown | 0.744 | ✓ |
| 6 | Kanıt Peşinde Seti (5 Kitap) | Cihangir Defterdar | Unknown | 0.741 | ✓ |
| 7 | Ölümsüz Cümleler | Polat Onat | literature | 0.748 | ✓ |
| 8 | Şukalski’nin Sağ Gözündeki Kara Leke | Yiğit Kahraman | Unknown | 0.737 | ✓ |
| 9 | Peder Brown’ın Masumiyeti | G.K. Chesterton | Unknown | 0.733 | — |
| 10 | Kusursuz Plan (Dedektif Aynes) | Jean Luc Luciani | Unknown | 0.737 | ✓ |
| 11 | Kardeşimin Bekçisi | Zeynep Ergun | academic | 0.732 | — |
| 12 | Çok Becerikli Bir Yardımcı / Dedektif Çito ve Çin Ce-Sur'un Maceraları -1 | Antonio G. Iturbe | Unknown | 0.729 | — |
| 13 | Buz Yürekler | Gençosman Denizci | Unknown | 0.739 | ✓ |
| 14 | Yarım Ay Dedektiflik | Eoin Colfer | Unknown | 0.733 | — |
| 15 | Dark Polisiye - İkinci Kitap | Osman Aysu | literature | 0.747 | ✓ |
| 16 | Operadaki Hayalete Karşı / Özel Dedektif Bogart | Zeynep Alpaslan | Unknown | 0.731 | — |

## 3. Yapay zeka ve insanlığın geleceğini sorgulayan bilim kurgu

Ortak kitap: **11/16** · MMR'nin çıkardığı: 5 · MMR'nin eklediği: 5

### MMR kapalı (ilk sonuçlar)

| # | Kitap | Yazar | Kategori | Benzerlik | Diğer listede |
|---|---|---|---|---|---|
| 1 | Yaşam 3.0 Yapay Zeka Çağında İnsan Olmak | Max Tegmark | science_and_engineering | 0.758 | ✓ |
| 2 | Yapay Zeka ve İnsanlığın Geleceği (4 Kitap Set) | Garry Kasparov | Unknown | 0.751 | — |
| 3 | Yapay Zeka Yerimizi Alacak mı? | Shelly Fan | science_and_engineering | 0.744 | ✓ |
| 4 | Yapay Zeka ve Robotik | Peter J. Bentley | science_and_engineering | 0.742 | ✓ |
| 5 | Son Sapiens | Aydın Özbek | literature | 0.741 | ✓ |
| 6 | Aklın Mucizeleri | Salih Kaya | literature | 0.741 | ✓ |
| 7 | Yapay Zeka Oyunları | Ülker Kurtcan | Unknown | 0.739 | ✓ |
| 8 | Dijital Gelecekte İnsan Kalmak | Sinan Canan | science_and_engineering | 0.738 | — |
| 9 | Filanca Operasyon | Feyza Şahin | Unknown | 0.738 | ✓ |
| 10 | Model Evren | Varlık Ergen | Unknown | 0.736 | ✓ |
| 11 | Akıllı Makineler | Ulrich Eberl | science_and_engineering | 0.734 | — |
| 12 | Yapay Zeka Etiği | Abdurrahman Ali Öncel | science_and_engineering | 0.733 | — |
| 13 | İnsan ve Makine | Daniel Newman | science_and_engineering | 0.733 | ✓ |
| 14 | Dakikalar İçinde Gelecek | Keith Mansfield | science_and_engineering | 0.733 | — |
| 15 | Yapay Zeka Bilge İle Bilime Yolculuk 2 - İnsanın Oluşumu ve Bilim Tarihi Üzerine Bir Söyleşi Roman | Kadir Can Aydemir | science_and_engineering | 0.732 | ✓ |
| 16 | Robot İmparatorluğu | Polat Onat | literature | 0.732 | ✓ |

### MMR açık (λ=0.7)

| # | Kitap | Yazar | Kategori | Benzerlik | Diğer listede |
|---|---|---|---|---|---|
| 1 | Yaşam 3.0 Yapay Zeka Çağında İnsan Olmak | Max Tegmark | science_and_engineering | 0.758 | ✓ |
| 2 | İntihar ve Bilimkurgu | Carlos Gutierrez-Jones | literature | 0.723 | — |
| 3 | Filanca Operasyon | Feyza Şahin | Unknown | 0.738 | ✓ |
| 4 | Model Evren | Varlık Ergen | Unknown | 0.736 | ✓ |
| 5 | Aklın Mucizeleri | Salih Kaya | literature | 0.741 | ✓ |
| 6 | Robot İmparatorluğu | Polat Onat | literature | 0.732 | ✓ |
| 7 | İnsan ve Makine | Daniel Newman | science_and_engineering | 0.733 | ✓ |
| 8 | Yapay Zeka Oyunları | Ülker Kurtcan | Unknown | 0.739 | ✓ |
| 9 | Yapay Tanrı | Margit Ruile | Unknown | 0.725 | — |
| 10 | Son Sapiens | Aydın Özbek | literature | 0.741 | ✓ |
| 11 | İleri Sar: Gelecekten Öyküler | Veronica Roth | literature | 0.724 | — |
| 12 | Yapay Zeka Bilge İle Bilime Yolculuk 2 - İnsanın Oluşumu ve Bilim Tarihi Üzerine Bir Söyleşi Roman | Kadir Can Aydemir | science_and_engineering | 0.732 | ✓ |
| 13 | Yapay Zeka Yerimizi Alacak mı? | Shelly Fan | science_and_engineering | 0.744 | ✓ |
| 14 | Yapay Zeka ve Robotik | Peter J. Bentley | science_and_engineering | 0.742 | ✓ |
| 15 | Starbul | Süleyman Sönmez | literature | 0.729 | — |
| 16 | Zeka Fetişizmine Karşı | Ulaş Başar Gezgin | science_and_engineering | 0.729 | — |

## 4. Osmanlı döneminde geçen, aşk ve entrika dolu tarihi roman

Ortak kitap: **12/16** · MMR'nin çıkardığı: 4 · MMR'nin eklediği: 4

### MMR kapalı (ilk sonuçlar)

| # | Kitap | Yazar | Kategori | Benzerlik | Diğer listede |
|---|---|---|---|---|---|
| 1 | Saraylarda Mecnunlar | Fazlı Necip | literature | 0.748 | ✓ |
| 2 | Haremin Büyüsü | Murat Aykaç Erginöz | Unknown | 0.746 | ✓ |
| 3 | Görev | Uğur Çivi | literature | 0.741 | ✓ |
| 4 | Son Yeniçeri - İsyan | Sıtkı Öztürk | literature | 0.738 | ✓ |
| 5 | Gülistan-ı Aşk | Özlem Doğan | literature | 0.735 | — |
| 6 | Cezmi | Namık Kemal | Unknown | 0.735 | ✓ |
| 7 | Safiye Sultan | M. Turhan Tan | literature | 0.734 | ✓ |
| 8 | San Gotar’ın Gölgesinde Aşk | Maurus Jokai | literature | 0.734 | ✓ |
| 9 | Surlardan Sızan Aşk | Abdullah Ayata | literature | 0.733 | ✓ |
| 10 | Sultanın Rüyası | Mine Sultan Ünver | Unknown | 0.731 | ✓ |
| 11 | Alemdar - Ejderin Kükreyişi | Reşit Saraçoğlu | Unknown | 0.730 | — |
| 12 | Alev Dudaklı Kadın | Suat Derviş | Unknown | 0.729 | ✓ |
| 13 | Nurbanu | Teoman Ergül | literature | 0.729 | ✓ |
| 14 | Siyah Lale | Cengiz Günkut | literature | 0.728 | — |
| 15 | Zaferlere Veda / Hikayelerle Osmanlı Macerası -4 | İsmail Çolak | Unknown | 0.727 | ✓ |
| 16 | Şamanın Doğuşu  & Külden Kılıçlar Altında Alevden Aşklar | Adnan Kurt | Unknown | 0.727 | — |

### MMR açık (λ=0.7)

| # | Kitap | Yazar | Kategori | Benzerlik | Diğer listede |
|---|---|---|---|---|---|
| 1 | Saraylarda Mecnunlar | Fazlı Necip | literature | 0.748 | ✓ |
| 2 | Görev | Uğur Çivi | literature | 0.741 | ✓ |
| 3 | Haremin Büyüsü | Murat Aykaç Erginöz | Unknown | 0.746 | ✓ |
| 4 | Safiye Sultan | M. Turhan Tan | literature | 0.734 | ✓ |
| 5 | Cezmi | Namık Kemal | Unknown | 0.735 | ✓ |
| 6 | Bir Aşkın Tarihi | Mehmet  Rauf | Unknown | 0.723 | — |
| 7 | Surlardan Sızan Aşk | Abdullah Ayata | literature | 0.733 | ✓ |
| 8 | San Gotar’ın Gölgesinde Aşk | Maurus Jokai | literature | 0.734 | ✓ |
| 9 | Alev Dudaklı Kadın | Suat Derviş | Unknown | 0.729 | ✓ |
| 10 | Sultanın Rüyası | Mine Sultan Ünver | Unknown | 0.731 | ✓ |
| 11 | Edep Ya Hu | Mehmet Anıl | Unknown | 0.723 | — |
| 12 | Son Yeniçeri - İsyan | Sıtkı Öztürk | literature | 0.738 | ✓ |
| 13 | Şehir Düştü | Naci Adıgüzel | Unknown | 0.726 | — |
| 14 | Zaferlere Veda / Hikayelerle Osmanlı Macerası -4 | İsmail Çolak | Unknown | 0.727 | ✓ |
| 15 | Nurbanu | Teoman Ergül | literature | 0.729 | ✓ |
| 16 | Kelebeğin Sevdası | Erol Yıldız | Unknown | 0.725 | — |

## 5. Kişisel gelişim, alışkanlıklar ve motivasyon üzerine pratik bir kitap

Ortak kitap: **13/16** · MMR'nin çıkardığı: 3 · MMR'nin eklediği: 3

### MMR kapalı (ilk sonuçlar)

| # | Kitap | Yazar | Kategori | Benzerlik | Diğer listede |
|---|---|---|---|---|---|
| 1 | Sorunlarımı Çözebilirim | Mehmet Eskin | psychology | 0.758 | ✓ |
| 2 | Çalışma Yaşamında Motivasyon | Aşkın Keser | business_and_economy | 0.757 | ✓ |
| 3 | Bilişsel Davranışçı Terapiler’de Motivasyon Temel Psikolojik İhtiyaçlar ve Kültürümüze Uyumlu Motivasyonel Bilişsel Duygucu Terapi’ye Giriş | Murat Artıran | psychology | 0.756 | ✓ |
| 4 | Minik Adımlar Büyük Kazanımlar | Nil Gün | Unknown | 0.754 | ✓ |
| 5 | Atomik Alışkanlıklar | James Clear | psychology | 0.748 | ✓ |
| 6 | Kendilik ve Güdülenme Sistemleri | Frank M. Lachmann | psychology | 0.747 | ✓ |
| 7 | Motivasyon ve Duyguyu Anlamak | Unknown | psychology | 0.747 | ✓ |
| 8 | Kişisel Gelişim (Temel Konular) | Feyzullah Budak | Unknown | 0.747 | ✓ |
| 9 | Profesyonel Patronların Başarı Sırları | Abdülkadir Akgündüz | business_and_economy | 0.747 | ✓ |
| 10 | Çalışma Yaşamında Motivasyon | Aşkın Keser | business_and_economy | 0.746 | — |
| 11 | Bu İş Kafada Bitiyor! | Elif Ezgi Uzmansel | business_and_economy | 0.744 | ✓ |
| 12 | İş Hayatında Kendini Geliştir | M. Kemal İmrek | business_and_economy | 0.742 | — |
| 13 | Başarı Bilimi / Büyük Başarı Araştırmaları 1 | Mümin Sekman | Unknown | 0.741 | ✓ |
| 14 | Başarı Dikkat İster | Mehmet Polatoğlu | Unknown | 0.740 | — |
| 15 | Her Gün 1 Adım & Hedeflerini Gerçekleştirme Rehberi | Tuğçe Sabaz | Unknown | 0.740 | ✓ |
| 16 | Kendinize ve Başkalarına Yaşam Koçluğu | Joseph  Luciani | Unknown | 0.739 | ✓ |

### MMR açık (λ=0.7)

| # | Kitap | Yazar | Kategori | Benzerlik | Diğer listede |
|---|---|---|---|---|---|
| 1 | Sorunlarımı Çözebilirim | Mehmet Eskin | psychology | 0.758 | ✓ |
| 2 | Atomik Alışkanlıklar | James Clear | psychology | 0.748 | ✓ |
| 3 | Bu İş Kafada Bitiyor! | Elif Ezgi Uzmansel | business_and_economy | 0.744 | ✓ |
| 4 | Kendilik ve Güdülenme Sistemleri | Frank M. Lachmann | psychology | 0.747 | ✓ |
| 5 | Minik Adımlar Büyük Kazanımlar | Nil Gün | Unknown | 0.754 | ✓ |
| 6 | Çalışma Yaşamında Motivasyon | Aşkın Keser | business_and_economy | 0.757 | ✓ |
| 7 | Mükemmellik Rehberi | Robin Sharma | Unknown | 0.736 | — |
| 8 | Motivasyon ve Duyguyu Anlamak | Unknown | psychology | 0.747 | ✓ |
| 9 | Başarı Bilimi / Büyük Başarı Araştırmaları 1 | Mümin Sekman | Unknown | 0.741 | ✓ |
| 10 | İnan ve Başar | Şerif Başak | Unknown | 0.739 | — |
| 11 | Bilişsel Davranışçı Terapiler’de Motivasyon Temel Psikolojik İhtiyaçlar ve Kültürümüze Uyumlu Motivasyonel Bilişsel Duygucu Terapi’ye Giriş | Murat Artıran | psychology | 0.756 | ✓ |
| 12 | Başarma Alışkanlığı | Bernard Roth | Unknown | 0.733 | — |
| 13 | Her Gün 1 Adım & Hedeflerini Gerçekleştirme Rehberi | Tuğçe Sabaz | Unknown | 0.740 | ✓ |
| 14 | Kendinize ve Başkalarına Yaşam Koçluğu | Joseph  Luciani | Unknown | 0.739 | ✓ |
| 15 | Kişisel Gelişim (Temel Konular) | Feyzullah Budak | Unknown | 0.747 | ✓ |
| 16 | Profesyonel Patronların Başarı Sırları | Abdülkadir Akgündüz | business_and_economy | 0.747 | ✓ |
