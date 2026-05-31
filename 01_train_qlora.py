import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    BitsAndBytesConfig, 
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# ================= 1. VERİ SETİ HAZIRLIĞI =================
# Veri setini yükle (TQuAD tabanlı MCQ veri seti)
dataset_path = '/kaggle/input/datasets/melihkaanarac/tquad-mcq/tquad_mcq_dataset.jsonl'
dataset = load_dataset("json", data_files=dataset_path, split="train")

# Modeli soru üretmeye zorlayan Prompt şablonu
def format_instruction(example):
    prompt = f"""### Talimat:
{example['instruction']}

### Girdi:
{example['input']}

### Çıktı:
{example['output']}"""
    return {"text": prompt}

formatted_dataset = dataset.map(format_instruction)

# ================= 2. MODEL VE KULLANILAN MİMARİ =================
# Seçilen model (Test edilecek modele göre yorum satırından çıkarılır)
# model_id = "Qwen/Qwen2.5-1.5B" 
# model_id = "HuggingFaceTB/SmolLM2-360M-Instruct" 
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# 4-bit NF4 Kuantizasyon Ayarları (Bellek Optimizasyonu için)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

# Tokenizer Yükleme
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# Temel Modeli Yükleme
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

# ================= 3. QLoRA ADAPTÖR AYARLARI =================
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=16, 
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Modeli LoRA adaptörleri ile sarmala
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# ================= 4. EĞİTİM (FINE-TUNING) HİPERPARAMETRELERİ =================
training_args = TrainingArguments(
    output_dir="./mcq_finetuned_model",
    num_train_epochs=1,                 # Rapordaki Epoch değeri
    per_device_train_batch_size=2,      # Rapordaki Batch Size
    gradient_accumulation_steps=4,      # Rapordaki Gradient Accumulation
    learning_rate=2e-4,                 # Rapordaki Learning Rate
    optim="paged_adamw_32bit",          # Rapordaki Optimizer
    seed=42,                            # Rapordaki Tekrarlanabilirlik Seed'i
    save_steps=50,                    
    logging_steps=10,                 
    weight_decay=0.001,
    fp16=False,
    bf16=True,                        
    max_grad_norm=0.3,
    warmup_steps=10,                  
    lr_scheduler_type="cosine",
    report_to="none"                 
)

# ================= 5. EĞİTİM DÖNGÜSÜ =================
trainer = SFTTrainer(
    model=model,                     
    train_dataset=formatted_dataset,
    processing_class=tokenizer,      
    args=training_args,
)

print("🚀 Eğitim Başlıyor...")
trainer.train()

# ================= 6. MODELİ KAYDETME =================
trainer.model.save_pretrained("./mcq_model_final_adapter")
tokenizer.save_pretrained("./mcq_model_final_adapter")
print("✅ Eğitim başarıyla tamamlandı ve yeni adaptör kaydedildi!")
