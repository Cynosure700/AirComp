import torch
import torch.nn as nn
import torch.multiprocessing as mp
from einops import rearrange
import time


class PatchEmbedding(nn.Module):
    def __init__(self, img_size, patch_size, in_channels, embed_dim):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.projection = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.projection(x)  # [B, embed_dim, num_patches_h, num_patches_w]
        x = x.flatten(2)  # [B, embed_dim, num_patches]
        x = x.transpose(1, 2)  # [B, num_patches, embed_dim]
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0])
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return x


class VisionTransformer(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=1000,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + self.patch_embed.num_patches, embed_dim))
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.Sequential(
            *[TransformerEncoder(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)  # [B, num_patches, embed_dim]
        B, N, _ = x.shape
        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, embed_dim]
        x = torch.cat((cls_tokens, x), dim=1)  # [B, 1 + num_patches, embed_dim]
        x = x + self.pos_embed  # Add positional embeddings
        x = self.dropout(x)
        x = self.encoder(x)
        x = self.norm(x)
        cls_token_final = x[:, 0]  # Extract the CLS token
        logits = self.head(cls_token_final)  # [B, num_classes]
        return logits


def parallel_inference(rank, model, inputs, results, timing):
    """
    Function executed by each process.
    """
    start_time = time.time()
    with torch.no_grad():  # Disable gradient computation for inference
        outputs = model(inputs[rank]).detach()  # Detach tensors to prevent autograd tracking
    end_time = time.time()

    # Convert outputs to a format that can be shared across processes
    results[rank] = outputs.cpu().numpy()
    timing[rank] = end_time - start_time


if __name__ == "__main__":
    img_size = 224
    patch_size = 16
    num_classes = 10
    num_cpus = 4  # Number of CPUs to use for parallelization
    batch_size = 8  # Total batch size

    # Instantiate the model
    model = VisionTransformer(img_size=img_size, patch_size=patch_size, num_classes=num_classes)
    model.share_memory()  # Allow the model to be shared across processes

    # Create dummy input and split across CPUs
    dummy_input = torch.randn(batch_size, 3, img_size, img_size)  # Batch of 8 images
    inputs_split = dummy_input.chunk(num_cpus)  # Split input across CPUs

    # Create shared memory for results and timing
    manager = mp.Manager()
    results = manager.dict()
    timing = manager.dict()

    # Start parallel processing
    processes = []
    for rank in range(num_cpus):
        p = mp.Process(target=parallel_inference, args=(rank, model, inputs_split, results, timing))
        processes.append(p)
        p.start()

    for p in processes:
        p.join()

    # Combine results and calculate total execution time
    outputs = torch.cat([torch.tensor(results[i]) for i in range(num_cpus)])  # Convert back to tensor
    total_time = sum(timing.values()) / num_cpus  # Average time across processes

    print("Output shape:", outputs.shape)  # Should be [8, num_classes]
    print(f"Average execution time across {num_cpus} CPUs: {total_time:.6f} seconds")