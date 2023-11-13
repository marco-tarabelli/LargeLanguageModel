from datasets import load_dataset
import torch
import wandb
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from transformers import TrainingArguments
from trl import SFTTrainer
wandb.init()
# Carica il dataset
dataset_name = "Sesamoo/pdf-3dsimulation"
dataset = load_dataset(dataset_name, split="train")
# Specifica il percorso locale del tuo dataset
#dataset_local_path = "C:\\Users\\marco\\OneDrive\\Desktop\\dataset tex###human###assistantforfalcon"

# Carica il dataset dal percorso locale
#dataset = load_dataset("text", data_files={"text": f"{dataset_local_path}/falacondataseteval.json"})

print("PyTorch version:", torch.__version__)

# Imposta il modello e il tokenizer
model_name = "ybelkada/falcon-7b-sharded-bf16"
bnb_config = BitsAndBytesConfig(
    llm_int8_enable_fp32_cpu_offload=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    use_int8=False,
    llm_int8_use_gpu=False  #aggiunta per non usare gpu
)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    trust_remote_code=True
)
model.config.use_cache = False
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, device='cpu')
#tokenizer.pad_token = tokenizer.eos_token

# Configurazione di Lora
lora_alpha = 16
lora_dropout = 0.1
lora_r = 64
peft_config = LoraConfig(
    lora_alpha=lora_alpha,
    lora_dropout=lora_dropout,
    r=lora_r,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "query_key_value",
        "dense",
        "dense_h_to_4h",
        "dense_4h_to_h",
    ]
)

# Configurazione di addestramento
# Definizione del percorso della cartella di output per i risultati dell'addestramento
output_dir = "./results"

# Numero di esempi di addestramento per batch su ogni dispositivo
per_device_train_batch_size = 4

# Numero di passaggi di accumulazione del gradiente prima dell'aggiornamento del modello
gradient_accumulation_steps = 4

# Tipo di ottimizzatore utilizzato per l'addestramento (paged_adamw_32bit)
optim = "paged_adamw_32bit"

# Frequenza con cui salvare il modello durante l'addestramento (ogni 10 passi)
save_steps = 10

# Frequenza con cui scrivere i log durante l'addestramento (ogni 10 passi)
logging_steps = 10

# Tasso di apprendimento iniziale per l'ottimizzatore
learning_rate = 2e-4

# Norma massima per il gradiente durante la fase di backpropagation
max_grad_norm = 0.3

# Numero massimo di passaggi di addestramento
max_steps = 500

# Percentuale di passaggi di addestramento da utilizzare per il warm-up del tasso di apprendimento
warmup_ratio = 0.03

# Tipo di scheduler del tasso di apprendimento (costante nel tempo)
lr_scheduler_type = "constant"

training_arguments = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=per_device_train_batch_size,
    gradient_accumulation_steps=gradient_accumulation_steps,
    optim=optim,
    save_steps=save_steps,
    logging_steps=logging_steps,
    learning_rate=learning_rate,
    #fp16=True,
    fp16=False,
    max_grad_norm=max_grad_norm,
    max_steps=max_steps,
    warmup_ratio=warmup_ratio,
    group_by_length=True,
    lr_scheduler_type=lr_scheduler_type,
    gradient_checkpointing=True,
)

# Inizializza il trainer
max_seq_length = 512
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    tokenizer=tokenizer,
    args=training_arguments,
    
)

# Imposta il tipo di dati su float32 per i moduli con "norm" nel nome
for name, module in trainer.model.named_modules():
    if "norm" in name:
        module = module.to(torch.float32)

# Avvia l'addestramento
trainer.train()