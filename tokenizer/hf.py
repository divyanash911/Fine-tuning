from transformers import PretrainedConfig # Or a specific config like BertConfig, etc.
import json

    # Example: Assuming your .model file contains a dictionary-like configuration
    # Replace this with your actual loading mechanism
with open("spm_multilang.model", "r") as f:
    model_config_data = json.load(f) # Or parse your custom format

    # Create a Hugging Face PretrainedConfig object
    # Replace PretrainedConfig with the specific config class for your model
config = PretrainedConfig(**model_config_data)

    # Save the configuration to a config.json file
config.to_json_file("config.json")
