import torch
import os
from typing import Optional, Tuple

from inn import InvertibleNeuralNetwork
from utils import (
    load_image,
    save_image,
    generate_key_from_password,
    key_to_tensor,
    pad_image,
    unpad_image,
    save_encrypted_data,
    load_encrypted_data,
    compute_key_hash,
    save_visual_encrypted,
    load_visual_encrypted,
    is_visual_encrypted_file
)


class ImageEncryptor:
    def __init__(
        self,
        hidden_channels: int = 64,
        num_blocks: int = 4,
        device: Optional[str] = None
    ):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model = InvertibleNeuralNetwork(
            in_channels=3,
            hidden_channels=hidden_channels,
            num_blocks=num_blocks
        ).to(self.device)
        
        self.model.eval()

    def encrypt(
        self,
        image_path: str,
        password: str,
        output_path: str,
        image_size: Optional[Tuple[int, int]] = None,
        visual: bool = False
    ) -> str:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        key = generate_key_from_password(password)
        key_hash = compute_key_hash(key)
        key_tensor = key_to_tensor(key).to(self.device)
        
        image_tensor, original_size = load_image(image_path, image_size)
        image_tensor = image_tensor.to(self.device)
        
        padded_tensor, original_pad_size = pad_image(image_tensor)
        
        with torch.no_grad():
            encrypted_tensor = self.model.encrypt(padded_tensor, key_tensor)
        
        if visual:
            save_visual_encrypted(
                encrypted_tensor=encrypted_tensor.cpu(),
                output_path=output_path,
                original_size=original_size,
                key_hash=key_hash
            )
        else:
            save_encrypted_data(
                encrypted_tensor=encrypted_tensor.cpu(),
                output_path=output_path,
                original_size=original_size,
                key_hash=key_hash
            )
        
        return output_path

    def decrypt(
        self,
        encrypted_path: str,
        password: str,
        output_path: str
    ) -> str:
        if not os.path.exists(encrypted_path):
            raise FileNotFoundError(f"Encrypted file not found: {encrypted_path}")
        
        key = generate_key_from_password(password)
        key_hash = compute_key_hash(key)
        
        is_visual = is_visual_encrypted_file(encrypted_path)
        
        if is_visual:
            encrypted_tensor, original_size, saved_key_hash = load_visual_encrypted(encrypted_path)
        else:
            encrypted_tensor, original_size, saved_key_hash = load_encrypted_data(encrypted_path)
        
        if key_hash != saved_key_hash:
            raise ValueError("Invalid password! The provided password does not match the encryption key.")
        
        key_tensor = key_to_tensor(key).to(self.device)
        encrypted_tensor = encrypted_tensor.to(self.device)
        
        with torch.no_grad():
            decrypted_tensor = self.model.decrypt(encrypted_tensor, key_tensor)
        
        decrypted_tensor = unpad_image(decrypted_tensor, (original_size[1], original_size[0]))
        
        save_image(decrypted_tensor.cpu(), output_path, original_size)
        
        return output_path

    def encrypt_with_key(
        self,
        image_tensor: torch.Tensor,
        key: bytes
    ) -> torch.Tensor:
        key_tensor = key_to_tensor(key).to(self.device)
        image_tensor = image_tensor.to(self.device)
        
        with torch.no_grad():
            encrypted_tensor = self.model.encrypt(image_tensor, key_tensor)
        
        return encrypted_tensor

    def decrypt_with_key(
        self,
        encrypted_tensor: torch.Tensor,
        key: bytes
    ) -> torch.Tensor:
        key_tensor = key_to_tensor(key).to(self.device)
        encrypted_tensor = encrypted_tensor.to(self.device)
        
        with torch.no_grad():
            decrypted_tensor = self.model.decrypt(encrypted_tensor, key_tensor)
        
        return decrypted_tensor


def encrypt_image(
    image_path: str,
    password: str,
    output_path: str,
    hidden_channels: int = 64,
    num_blocks: int = 4,
    image_size: Optional[Tuple[int, int]] = None,
    device: Optional[str] = None,
    visual: bool = False
) -> str:
    encryptor = ImageEncryptor(
        hidden_channels=hidden_channels,
        num_blocks=num_blocks,
        device=device
    )
    return encryptor.encrypt(
        image_path=image_path,
        password=password,
        output_path=output_path,
        image_size=image_size,
        visual=visual
    )


def decrypt_image(
    encrypted_path: str,
    password: str,
    output_path: str,
    hidden_channels: int = 64,
    num_blocks: int = 4,
    device: Optional[str] = None
) -> str:
    encryptor = ImageEncryptor(
        hidden_channels=hidden_channels,
        num_blocks=num_blocks,
        device=device
    )
    return encryptor.decrypt(
        encrypted_path=encrypted_path,
        password=password,
        output_path=output_path
    )
