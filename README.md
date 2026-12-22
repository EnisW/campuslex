# Yönetmelik Asistanı

Üniversite yönetmeliklerini PDF olarak yükleyip Türkçe soru sorabildiğin, cevabı kaynak madde ve sayfa numarasıyla veren bir asistan. Modeller [Microsoft Foundry Local](https://github.com/microsoft/Foundry-Local) ile kendi bilgisayarında çalışır, belgeler dışarı gönderilmez.

> **In English:** A local RAG assistant for Turkish university regulations. It splits PDFs by legal article, retrieves relevant passages with embeddings, and answers with article and page citations. Built with Python, Foundry Local, SQLite and Streamlit.

![Uygulama, staj süresi sorusunu MADDE 4'ü kaynak göstererek yanıtlıyor](docs/ekran.jpg)

## Neden?

"Staj en az kaç gün?" gibi basit bir sorunun cevabı çoğu zaman onlarca sayfalık bir PDF'in içindedir. Genel amaçlı bir sohbet botu ise üniversitenin kuralını bilmeden tahmin yürütebilir. Bu proje cevabı yalnızca yüklenen belgede arar, bulamazsa bunu söylemeye çalışır.

## Nasıl çalışır?

```mermaid
flowchart LR
    PDF --> M[Maddelere bölme] --> E1[Embedding] --> DB[(SQLite)]
    Soru --> E2[Embedding] --> A[Benzerlik araması]
    DB --> A --> LLM[Yerel dil modeli] --> C[Cevap ve kaynaklar]
```

1. **Bölme:** Metin `MADDE` sınırlarından bölünür. Uzun maddeler örtüşen pencerelere ayrılır.
2. **Saklama:** Her parçanın embedding'i, sayfa ve madde bilgisiyle SQLite'a yazılır.
3. **Arama:** Soruya kosinüs benzerliğiyle en yakın 4 parça seçilir. Benzerlik eşiğin altındaysa model hiç çağrılmaz.
4. **Yanıt:** Model yalnızca bu parçalara dayanarak cevap verir.

## Kurulum

Python 3.11 - 3.14 gerekir. 16 GB RAM ve RTX 3060 ekran kartlı bir Windows bilgisayarda denendi. Uygun ekran kartı varsa WebGPU kullanılır, yoksa modeller işlemcide daha yavaş çalışır.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

İlk açılışta modeller indirilir ve sonraki açılışlar için saklanır. Denemek için `examples/ornek_yonerge.pdf` dosyasını yükleyebilirsin (kurgusal bir yönergedir).

### Farklı model kullanma

`python -m asistan.models` kullanılabilir modelleri listeler. Seçim ortam değişkenleriyle yapılır:

| Değişken | Varsayılan |
|---|---|
| `CHAT_MODEL` | `qwen2.5-7b` |
| `EMBEDDING_MODEL` | `qwen3-embedding-0.6b` |

Embedding modelini değiştirirsen `data/` klasörünü silip belgeleri yeniden ekle.

## Test ve ölçüm

```bash
pip install -r requirements-dev.txt
pytest
python evaluate.py
```

`pytest` sahte bir modelle çalışır, indirme gerektirmez. `evaluate.py` gerçek embedding modeliyle farklı parça boyutlarını karşılaştırır: doğru madde kaç soruda ilk sırada, kaçında ilk 4'te geliyor? Kendi belgen için: `python evaluate.py belge.pdf sorular.json`

`python compare_models.py MODEL [MODEL ...]` ise sohbet modellerini aynı sorularla dener: beklenen bilgi cevapta geçiyor mu, cevabı olmayan soruda model bunu söylüyor mu?

### Sonuçlar

`examples/` içindeki kurgusal yönerge ve 12 soruyla (9'unun cevabı belgede var, 3'ünün yok) ölçüldü:

| Sohbet modeli | Beklenen cevap | Soru başına süre |
|---|---|---|
| `qwen2.5-1.5b` | 5/12 | 10,4 sn |
| `qwen2.5-7b` | **11/12** | 2,5 sn |

- Arama, cevabı olan 9 sorunun 7'sinde doğru maddeyi ilk sırada, hepsinde ilk 4'te getirdi.
- 7B model, itiraz süreci sorusunda (MADDE 10) cevabı bulamadı.
- Üç parça boyutu (300, 900, 1800) aynı sonucu verdi, çünkü örnekteki maddeler zaten kısa.

Bu küçük bir ölçümdür, eşik de aynı sorularla seçilmiştir. Gerçek yönetmeliklerdeki başarıyı göstermez.

## Tasarım kararları

- **Madde bazlı bölme:** Sabit uzunlukta bölmek iki farklı kuralı aynı parçada karıştırabilir. Madde sınırı, kaynağı da net gösterir.
- **SQLite ve NumPy:** Birkaç yüz sayfalık belgede tüm vektörleri taramak yeterlidir, ayrı bir vektör veritabanı gerekmez.
- **Her soruda yeni oturum:** Önceki cevaplar yeni cevabı etkilemez. Karşılığında "peki ya ikincisi?" gibi takip soruları desteklenmez.

## Sınırlar

- Taranmış (resim) PDF'ler okunmaz, OCR yoktur.
- Küçük modeller hata yapabilir. Önemli kararlarda kaynak madde okunmalıdır.
- Benzerlik eşiği (`min_score`), 12 soruluk örnek ölçüme göre seçildi. Kendi belgelerinde `evaluate.py` ile kontrol edilmelidir.

## Geliştirme notu

Proje, yapay zekâ destekli kodlama araçlarıyla geliştirildi.
