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


def encrypt_tensor_to_visual(encrypted_tensor, min_val=None, max_val=None):
    if min_val is None:
        min_val = encrypted_tensor.min().item()
    if max_val is None:
        max_val = encrypted_tensor.max().item()
    
    normalized = (encrypted_tensor - min_val) / (max_val - min_val + 1e-8)
    
    return normalized, min_val, max_val


def visual_tensor_to_encrypt(visual_tensor, min_val, max_val):
    original = visual_tensor * (max_val - min_val) + min_val
    return original


def save_visual_encrypted(encrypted_tensor, output_path, original_size, key_hash):
    visual_tensor, min_val, max_val = encrypt_tensor_to_visual(encrypted_tensor)
    
    visual_tensor = visual_tensor.squeeze(0).cpu().clamp(0, 1)
    transform = transforms.ToPILImage()
    image = transform(visual_tensor)
    
    metadata = {
        'min_val': min_val,
        'max_val': max_val,
        'original_width': original_size[0],
        'original_height': original_size[1],
        'key_hash': key_hash
    }
    
    metadata_str = str(metadata)
    exif_data = image.getexif()
    exif_data[0x9286] = metadata_str
    
    image.save(output_path, exif=exif_data, format='PNG')
    
    return output_path


def load_visual_encrypted(input_path):
    image = Image.open(input_path).convert('RGB')
    
    exif_data = image.getexif()
    metadata_str = exif_data.get(0x9286, None)
    
    if metadata_str is None:
        raise ValueError("无法从图像中找到加密元数据，请确保这是一个有效的加密图像")
    
    try:
        metadata = eval(metadata_str)
    except:
        raise ValueError("无法解析加密元数据")
    
    min_val = metadata['min_val']
    max_val = metadata['max_val']
    original_size = (metadata['original_width'], metadata['original_height'])
    key_hash = metadata['key_hash']
    
    transform = transforms.ToTensor()
    visual_tensor = transform(image).unsqueeze(0)
    
    encrypted_tensor = visual_tensor_to_encrypt(visual_tensor, min_val, max_val)
    
    return encrypted_tensor, original_size, key_hash


def is_visual_encrypted_file(file_path):
    try:
        image = Image.open(file_path)
        exif_data = image.getexif()
        metadata_str = exif_data.get(0x9286, None)
        return metadata_str is not None
    except:
        return False
