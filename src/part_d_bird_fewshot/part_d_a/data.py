"""Part D-a datasets, transforms and episode samplers. Inputs are Part C detected-bird crops.

Every image is first padded to a square with black borders (src.data.preprocessing.pad_to_square,
the team convention for Parts A/D/E), so birds are never stretched.

  train   pad -> RandomResizedCrop(224, scale 0.75-1.0) -> horizontal flip -> mild ColorJitter
          -> tensor -> normalise -> RandomErasing(p 0.25)
          RandomResizedCrop also jitters the crop framing, which covers the ~0.034 IoU gap
          between crops of detector-training images and crops of unseen images (Part C).
  eval    pad -> resize to 224x224 -> tensor -> normalise

Normalisation uses the fixed mean/std constants from src.data.config (plain numbers, not
learned weights).
"""
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from torchvision import transforms

from src.data.config import imagenet_mean, imagenet_std, img_size_fewshot
from src.data.preprocessing import load_rgb, pad_to_square

SIZE = img_size_fewshot[0]  # 224


def train_transform():
    return transforms.Compose([
        transforms.Lambda(pad_to_square),
        transforms.RandomResizedCrop(SIZE, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])


def eval_transform():
    return transforms.Compose([
        transforms.Lambda(pad_to_square),
        transforms.Resize((SIZE, SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])


class CropDataset(Dataset):
    """Rows of a protocol role table; label = index of the species in `classes`."""

    def __init__(self, table, transform, classes=None):
        self.df = table.reset_index(drop=True)
        self.classes = classes or sorted(self.df["subclass"].unique())
        idx = {c: i for i, c in enumerate(self.classes)}
        self.labels = np.array([idx[c] for c in self.df["subclass"]], dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = load_rgb(self.df["crop_file"][i])
        return self.transform(img), int(self.labels[i])


class EpisodeSampler(Sampler):
    """Yields index lists for N-way K-shot Q-query episodes: the first n_way*k_shot indices are
    the support set (class-major), the rest the queries. Labels are re-mapped per episode by
    split_episode(). Uses its own seeded generator so the episode stream is reproducible."""

    def __init__(self, labels, n_way, k_shot, q_query, n_episodes, seed):
        self.by_class = {c: np.flatnonzero(labels == c) for c in np.unique(labels)}
        self.classes = np.array(sorted(self.by_class))
        self.n_way, self.k_shot, self.q_query, self.n_episodes = n_way, k_shot, q_query, n_episodes
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n_episodes

    def __iter__(self):
        for _ in range(self.n_episodes):
            cls = self.rng.choice(self.classes, self.n_way, replace=False)
            picks = [self.rng.choice(self.by_class[c], self.k_shot + self.q_query, replace=False) for c in cls]
            support = [i for p in picks for i in p[:self.k_shot]]
            query = [i for p in picks for i in p[self.k_shot:]]
            yield support + query

    def state(self):
        return self.rng.bit_generator.state

    def set_state(self, s):
        self.rng.bit_generator.state = s


def split_episode(images, n_way, k_shot, q_query):
    """(support images, support labels 0..n-1, query images, query labels) for one episode batch."""
    ns = n_way * k_shot
    s_lbl = torch.arange(n_way).repeat_interleave(k_shot)
    q_lbl = torch.arange(n_way).repeat_interleave(q_query)
    return images[:ns], s_lbl, images[ns:], q_lbl


@torch.no_grad()
def embed_dataset(encoder, dataset, device, batch_size=64, workers=0):
    """Unit-length embeddings for every row (eval mode, no augmentation); returns (emb, labels)."""
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    encoder.eval()
    embs, lbls = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            e = encoder(x.to(device, non_blocking=True))
        embs.append(e.float().cpu())
        lbls.append(y)
    return torch.cat(embs), torch.cat(lbls)
