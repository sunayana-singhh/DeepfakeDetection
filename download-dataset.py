from datasets import load_dataset

# Download from Hugging Face
dataset = load_dataset("OpenRL/DeepFakeFace")

# Save locally
dataset.save_to_disk("./hf_datasets/OpenRL___DeepFakeFace_saved")
