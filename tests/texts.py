import os
# 设置模型缓存路径
os.environ["TRANSFORMERS_CACHE"] = "C:/Users/99569/Local model"
os.environ["HF_HOME"] = "C:/Users/99569/Local model"
# 使用国内镜像加速下载
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
import torch

model_name = "BAAI/bge-m3"

print(f"正在下载/加载模型: {model_name}")
print(f"缓存路径: C:/Users/99569/Local model")
print(f"使用镜像: https://hf-mirror.com")

# 先加载 tokenizer
print("加载 tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
print("tokenizer 加载完成")

# 配置 INT8 量化
print("配置 INT8 量化...")
quantization_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0,
)

# 加载模型 - 使用 INT8 量化
print("加载模型（INT8 量化，这可能需要一些时间）...")
model = AutoModel.from_pretrained(
    model_name,
    quantization_config=quantization_config,
    device_map="auto",
    trust_remote_code=True,
)

model.eval()

print("模型加载完成（INT8 量化）")

def encode(texts):
    """编码文本为向量"""
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=8192,
        return_tensors="pt"
    )
    # 移动到相同设备
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        # 使用 [CLS] token 的向量作为句子向量
        embeddings = outputs.last_hidden_state[:, 0]
        # L2 归一化
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    return embeddings.cpu().numpy()

if __name__ == "__main__":
    print("\n测试编码...")
    vec = encode(["测试指定路径下载模型", "这是一个测试句子"])
    print(f"向量形状: {vec.shape}")
    print(f"向量维度: {vec.shape[1]}")
    print("测试完成！模型已保存到: C:/Users/99569/Local model")
