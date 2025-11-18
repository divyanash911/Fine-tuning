from transformers import AutoConfig, AutoModelForCausalLM

config = AutoConfig.from_pretrained("google/gemma-3-1b-pt")
config.vocab_size = 64000  # set vocab size to match the trained SentencePiece model
model = AutoModelForCausalLM.from_config(config)
print("Model initialized with fresh weights and custom vocab size:", config.vocab_size)
