import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ================= MODEL SEÇİMİ =================
base_model_id = "Qwen/Qwen2.5-1.5B" 
# base_model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
# base_model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print(f"⏳ ZERO-SHOT TESTİ: {base_model_id} (Eğitimsiz Ham Model) yükleniyor...")
tokenizer = AutoTokenizer.from_pretrained(base_model_id)
tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

# DİKKAT: Burada PeftModel (Adaptör) YOK! Sadece ham modeli yüklüyoruz.
model = AutoModelForCausalLM.from_pretrained(
    base_model_id, quantization_config=bnb_config, device_map="auto"
)

metin = "Osmanlı İmparatorluğu'nun kurucusu Osman Gazi'dir."
prompt = f"### Talimat:\nVerilen metne dayanarak 'Bilgi' düzeyinde çoktan seçmeli bir soru üret.\n\n### Girdi:\nMetin: {metin}\n\n### Çıktı:\n"

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

print("🧠 Ham modelden çıkarım yapılıyor (Eğitimsiz)...")
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=100, temperature=0.3, pad_token_id=tokenizer.eos_token_id)
    
cikti = tokenizer.decode(outputs[0], skip_special_tokens=True).split("### Çıktı:")[-1].strip()

print("\n🎯 ZERO-SHOT (EĞİTİMSİZ) ÇIKTI:")
print(cikti)
