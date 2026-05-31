import os
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ================= AYARLAR ================= #
# Burayı sırayla test edeceğin modele göre değiştir:
base_model_id = "Qwen/Qwen2.5-1.5B"
# base_model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
# base_model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# Kaggle'a yüklediğin datasetin klasör adı. Modele göre klasör adını değiştirin:
adapter_dir_name = "qwen-lora-model" 
# adapter_dir_name = "smollm-lora-model"
# adapter_dir_name = "tinyllama-lora-model"

# =========================================== #

print(f"🚀 {base_model_id} için Benchmark başlatılıyor...")

# Radar ile yolu bul (Kaggle'ın dosyayı sakladığı gerçek yolu otomatik bulan radar)
adapter_path = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "adapter_config.json" in files and adapter_dir_name in root:
        adapter_path = root
        break

if not adapter_path:
    # adapter_dir_name eşleşmezse en azından bir adapter_config.json bulmaya çalış
    for root, dirs, files in os.walk("/kaggle/input"):
        if "adapter_config.json" in files:
            adapter_path = root
            break

if not adapter_path:
    print(f"❌ HATA: '{adapter_dir_name}' veya herhangi bir adapter_config.json Kaggle'da bulunamadı!")
else:
    print(f"✅ Adaptör klasörü başarıyla bulundu: {adapter_path}")
    print("⏳ Model ve Tokenizer belleğe alınıyor...")
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    tokenizer.pad_token = tokenizer.eos_token
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id, quantization_config=bnb_config, device_map="auto"
    )
    
    # Eğitilen adaptörü ana modele giydir
    model = PeftModel.from_pretrained(base_model, adapter_path)
    print(f"🚀 Eğitilmiş {base_model_id} Modeli teste hazır!\n")

    # Hocanın istediği 5 hatalı örneği yakalamak için örnek veri setimiz
    test_metinleri = [
        "Osmanlı İmparatorluğu'nun kurucusu Osman Gazi'dir.",
        "Dünyanın en yüksek dağı olan Everest, Asya kıtasında yer alır.",
        "Fotosentez, bitkilerin güneş enerjisini kullanarak besin üretmesidir.",
        "Alexander Graham Bell telefonu icat eden bilim insanıdır.",
        "İnsan vücudundaki en büyük organ deridir."
    ]

    print("🧠 Modellerden çıkarım yapılıyor (Inference). Lütfen bekleyin...")
    uretilen_cevaplar = []
    toplam_sure = 0

    for metin in test_metinleri:
        prompt = f"### Talimat:\nVerilen metne dayanarak 'Bilgi' düzeyinde çoktan seçmeli bir soru üret.\n\n### Girdi:\nMetin: {metin}\n\n### Çıktı:\n"
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        
        baslangic = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=150, 
                temperature=0.3, 
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        bitis = time.time()
        
        toplam_sure += (bitis - baslangic)
        
        cikti = tokenizer.decode(outputs[0], skip_special_tokens=True).split("### Çıktı:")[-1].strip()
        uretilen_cevaplar.append(cikti)
    
    avg_inference_time = (toplam_sure / len(test_metinleri)) * 1000 # milisaniye
    model_size_mb = base_model.get_memory_footprint() / (1024 * 1024)
    
    print("\n" + "="*50)
    print("📊 BENCHMARK SONUÇLARI 📊")
    print("="*50)
    print(f"⏱️ Ortalama Çıkarım Süresi: {avg_inference_time:.2f} ms/örnek")
    print(f"💾 Yaklaşık Model Boyutu: {model_size_mb:.2f} MB")
    
    print("\n🔍 Hata Analizi İçin Üretilen İlk Örnek:")
    print(uretilen_cevaplar[0])
