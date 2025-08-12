from datasets import load_from_disk

dataset = load_from_disk("./hf_datasets/OpenRL___deep_fake_face")
print(dataset)
