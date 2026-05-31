# Büyük Dil Modelleri Çoktan Seçmeli Soru Üretimi (MCQ Generation)

Bu repo, Büyük Dil Modelleri (LLM) kullanılarak Türkçe çoktan seçmeli sorular (MCQ) üretilmesi amacıyla geliştirilmiştir. Modeller QLoRA (Quantized Low-Rank Adaptation) tekniği ile eğitilmiş olup, verilen metinlerden bağlam ve bilgi düzeyinde test soruları çıkarmak üzere fine-tune edilmiştir.

## Kullanılan Modeller
Bu projede performans, hız ve kaynak kullanımı açısından üç farklı model test edilip karşılaştırılmıştır:
- **Qwen2.5-1.5B**: 1.5 Milyar parametreli, güçlü performans.
- **SmolLM2-360M**: 360 Milyon parametreli, hafif ve hızlı.
- **TinyLlama-1.1B**: 1.1 Milyar parametreli verimli bir alternatif.

## Veri Seti
Projede TQuAD (Turkish Question Answering Dataset) kullanılmıştır. Veriler modele sunulurken şu prompt yapısı ile biçimlendirilmiştir:
- **Talimat**: (Örn: Verilen metne dayanarak 'Bilgi' düzeyinde çoktan seçmeli bir soru üret.)
- **Girdi**: (Sorunun türetileceği bilgi veya metin paragrafı.)
- **Çıktı**: (Doğru ve çeldirici şıklarıyla beraber JSON/Metin formatında üretilen soru.)

## Kurulum
Projenin bağımlılıklarını kurmak için öncelikle bir Python sanal ortamı oluşturmanız ve ardından aşağıdaki komutu çalıştırmanız önerilir:

```bash
pip install -r requirements.txt
```

## Dosya Yapısı
- `01_train_qlora.py`: Modellerin TQuAD veri seti üzerinde QLoRA ile ince ayar (fine-tuning) yapıldığı ana eğitim kodu.
- `02_zeroshot_inference.py`: Modellerin eğitilmeden önceki (ham) halleri ile soru üretim performanslarını ölçmek için test kodu.
- `03_benchmark_and_test.py`: Eğitilmiş modellerin (adaptörlerin) yüklenip, 5 örnek üzerinden çıkarım sürelerinin (ms) ölçüldüğü ve sonuçların karşılaştırıldığı test ve hız ölçüm scripti.
