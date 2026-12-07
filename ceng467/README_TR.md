# CENG467 HW1 — Kullanım kılavuzu (Colab)

## 1. Hazırlık (bir kez)
1. Google Drive'da `MyDrive/CENG467/` klasörü oluştur. `ceng467_code.zip` dosyasını bu klasöre yükle.
2. `CENG467_HW1_colab.ipynb` dosyasını Colab'da aç. Runtime → Change runtime type → **GPU** seç.
3. Notebook'u yukarıdan aşağıya çalıştır:
   - OLMES sabit bir commit'te Drive'a klonlanır.
   - Kod `olmes/oe_eval/ceng467/` altına açılır.
   - İki kayıt satırı (hook) eklenir.
   - `pip install -e ".[gpu]"` çalışır (her yeni oturumda ~5–10 dk).

## 2. Çalıştırma sırası
| Adım | Komut | Ödevdeki karşılığı |
|---|---|---|
| Kurulum kontrolü | `olmes ... arc_challenge::olmes --inspect`, `olmes ... game24:cot::ceng467` | Setup 1, 4 |
| Prompt geliştirme | `run.py ... --dev --limit 5` (test setine dokunmaz) | Setup 3 |
| Part 1 | `run.py baselines --seed {1234,42,2026}` | IO, CoT, CoT-SC k=1/5/10/20, 3 seed |
| Part 2 | `run.py tot_game24 --b 1 3 5`, `run.py tot_crosswords [--no_backtrack]` | ToT + ablasyonlar |
| Q18 | `run.py cotsc_matched --bench game24/mini_crosswords --k auto` | ToT ile eşit token bütçesinde CoT-SC |
| Part 3 | `pot.py --limit 20` ve `pot.py --limit 20 --no_update` | PoT + aynı bütçede kontrol koşusu |
| Analiz | `analyze.py` → `SUBMISSION/{REPORT,FIGURES,LOGS}` | Q4–Q15 tabloları, grafikleri ve logları |
| Teslim | `make_submission.py --name --id` | 5 MB altında zip; dosya başlıklarına ad/no yazar |

- Bir koşu biterse `summary.json` yazılır ve aynı komut tekrar çalıştırıldığında o koşu atlanır. Yeniden çalıştırmak için `--overwrite` ekle.
- ToT koşuları her örnekten sonra kaydedilir. Colab bağlantısı koparsa aynı hücreyi yeniden çalıştırman yeterli, kaldığı yerden devam eder.
- Önce **Qwen3-1.7B** ile her şeyi bitir (PoT de bu modelle), sonra **OLMo-2-1B** ile tekrarla.

## 3. Sorun giderme
- **vLLM T4'te açılmıyor veya derleme hatası veriyor:** komuta `--enforce_eager` ekle. Bellek hatasında `--gpu_mem 0.7` dene.
- **Çıkarım hatası %2'nin üstünde:** dev örneklerdeki ham çıktılara bak (notebook'taki inceleme hücresi). Ardından `game24_core.py` / `crosswords_core.py` içindeki talimat cümlesini düzelt ve yine **sadece dev** örneklerle dene.
- **Sonuçlar 0'a çok yakın:** küçük modeller için bu normal ve ödev de bunu kabul ediyor. Q13 ve Q18'de tartış.
- **Zip 5 MB'ı aşıyor:** `SUBMISSION/LOGS/runs/*/*predictions.jsonl` dosyalarının bir kısmını sil ve `make_submission.py`'yi tekrar çalıştır.

## 4. Rapor
Rapor **elle yazılacak**. `REPORT_GUIDE.md` her soru için taslak ve dosya yollarını içeriyor. `[...]` yerlerini kendi sonuçlarınla doldur. En sona **AI Disclosure** bölümünü eklemeyi unutma: Claude kullanıldığını ve verdiğin promptları kısaca yaz.
