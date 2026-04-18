import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import hashlib


def load_image(image_path, image_size=None):
    image = Image.open(image_path).convert('RGB')
    original_size = image.size
    
    if image_size is not None:
        transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
        ])
    else:
        transform = transforms.ToTensor()
    
    image_tensor = transform(image).unsqueeze(0)
    return image_tensor, original_size


def save_image(image_tensor, output_path, original_size=None):
    image_tensor = image_tensor.squeeze(0).clamp(0, 1)
    transform = transforms.ToPILImage()
    image = transform(image_tensor)
    
    if original_size is not None:
        image = image.resize(original_size, Image.LANCZOS)
    
    image.save(output_path)
    return image


def generate_key_from_password(password, key_length=256):
    password_bytes = password.encode('utf-8')
    hash_object = hashlib.sha256(password_bytes)
    key = hash_object.digest()
    
    while len(key) * 8 < key_length:
        hash_object = hashlib.sha256(key + password_bytes)
        key += hash_object.digest()
    
    key = key[:key_length // 8]
    return key


def key_to_tensor(key, channels=3):
    key_array = np.frombuffer(key, dtype=np.uint8)
    key_array = key_array.astype(np.float32) / 255.0
    key_tensor = torch.from_numpy(key_array)
    key_tensor = key_tensor.view(1, -1, 1, 1)
    key_tensor = key_tensor.repeat(1, 1, 1, 1)
    return key_tensor


def tensor_to_bytes(tensor):
    tensor = tensor.clamp(0, 1)
    array = (tensor.squeeze(0).cpu().numpy() * 255).astype(np.uint8)
    return array.tobytes()


def pad_image(image_tensor, block_size=32):
    _, _, h, w = image_tensor.size()
    pad_h = (block_size - h % block_size) % block_size
    pad_w = (block_size - w % block_size) % block_size
    
    if pad_h > 0 or pad_w > 0:
        pad = (0, pad_w, 0, pad_h)
        image_tensor = torch.nn.functional.pad(image_tensor, pad, mode='reflect')
    
    return image_tensor, (h, w)


def unpad_image(image_tensor, original_size):
    h, w = original_size
    return image_tensor[:, :, :h, :w]


def save_encrypted_data(encrypted_tensor, output_path, original_size, key_hash):
    save_dict = {
        'encrypted_tensor': encrypted_tensor,
        'original_size': original_size,
        'key_hash': key_hash
    }
    torch.save(save_dict, output_path)


def load_encrypted_data(input_path):
    save_dict = torch.load(input_path, weights_only=False)
    return (
        save_dict['encrypted_tensor'],
        save_dict['original_size'],
        save_dict['key_hash']
    )


def compute_key_hash(key):
    hash_object = hashlib.sha256(key)
    return hash_object.hexdigest()
