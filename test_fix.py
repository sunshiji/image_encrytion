import torch
import numpy as np
from PIL import Image
import io
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import (
    generate_key_from_password,
    key_to_tensor,
    pad_image,
    unpad_image
)
from inn import InvertibleNeuralNetwork


def create_test_image(size=(64, 64)):
    data = np.random.randint(0, 256, size + (3,), dtype=np.uint8)
    img = Image.fromarray(data)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    return Image.open(buf)


def test_inn_forward_backward():
    print("测试1: 可逆神经网络的前向和反向传播...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    model = InvertibleNeuralNetwork(
        in_channels=3,
        hidden_channels=16,
        num_blocks=2,
        key_channels=32
    ).to(device)
    model.eval()
    
    x = torch.randn(1, 3, 32, 32).to(device)
    
    password = "test_password_123"
    key = generate_key_from_password(password)
    key_tensor = key_to_tensor(key).to(device)
    
    print(f"输入形状: {x.shape}")
    print(f"密钥张量形状: {key_tensor.shape}")
    
    try:
        with torch.no_grad():
            y = model.forward(x, key_tensor)
            print(f"前向传播成功，输出形状: {y.shape}")
            
            x_recovered = model.inverse(y, key_tensor)
            print(f"反向传播成功，输出形状: {x_recovered.shape}")
        
        max_diff = torch.max(torch.abs(x - x_recovered)).item()
        print(f"输入与恢复输出的最大差异: {max_diff}")
        
        if max_diff < 1e-5:
            print("✓ 测试通过: 可逆性验证成功！")
            return True
        else:
            print("✗ 测试失败: 可逆性验证失败，差异过大")
            return False
            
    except Exception as e:
        print(f"✗ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_encryption_flow():
    print("\n测试2: 完整的加密解密流程...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    print("创建测试图像...")
    test_img = create_test_image((64, 64))
    
    import torchvision.transforms as transforms
    transform = transforms.ToTensor()
    image_tensor = transform(test_img).unsqueeze(0).to(device)
    
    print(f"原始图像形状: {image_tensor.shape}")
    
    padded_tensor, original_size = pad_image(image_tensor, block_size=32)
    print(f"填充后图像形状: {padded_tensor.shape}")
    
    password = "my_secure_password"
    key = generate_key_from_password(password)
    key_tensor = key_to_tensor(key).to(device)
    
    print(f"密钥张量形状: {key_tensor.shape}")
    
    model = InvertibleNeuralNetwork(
        in_channels=3,
        hidden_channels=32,
        num_blocks=3,
        key_channels=32
    ).to(device)
    model.eval()
    
    try:
        print("\n开始加密...")
        with torch.no_grad():
            encrypted_tensor = model.encrypt(padded_tensor, key_tensor)
        print(f"加密成功，加密张量形状: {encrypted_tensor.shape}")
        
        print("\n开始解密...")
        with torch.no_grad():
            decrypted_tensor = model.decrypt(encrypted_tensor, key_tensor)
        print(f"解密成功，解密张量形状: {decrypted_tensor.shape}")
        
        unpadded_tensor = unpad_image(decrypted_tensor, original_size)
        print(f"反填充后形状: {unpadded_tensor.shape}")
        
        max_diff = torch.max(torch.abs(image_tensor - unpadded_tensor)).item()
        print(f"原始图像与解密图像的最大差异: {max_diff}")
        
        if max_diff < 1e-5:
            print("✓ 测试通过: 加密解密流程成功！")
            return True
        else:
            print("✗ 测试失败: 加密解密流程失败，图像恢复不完美")
            return False
            
    except Exception as e:
        print(f"✗ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_wrong_password():
    print("\n测试3: 错误密码测试...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    image_tensor = torch.randn(1, 3, 32, 32).to(device)
    
    correct_password = "correct_password"
    wrong_password = "wrong_password"
    
    correct_key = generate_key_from_password(correct_password)
    wrong_key = generate_key_from_password(wrong_password)
    
    correct_key_tensor = key_to_tensor(correct_key).to(device)
    wrong_key_tensor = key_to_tensor(wrong_key).to(device)
    
    model = InvertibleNeuralNetwork(
        in_channels=3,
        hidden_channels=16,
        num_blocks=2,
        key_channels=32
    ).to(device)
    model.eval()
    
    try:
        with torch.no_grad():
            encrypted = model.encrypt(image_tensor, correct_key_tensor)
            
            decrypted_correct = model.decrypt(encrypted, correct_key_tensor)
            correct_diff = torch.max(torch.abs(image_tensor - decrypted_correct)).item()
            
            decrypted_wrong = model.decrypt(encrypted, wrong_key_tensor)
            wrong_diff = torch.max(torch.abs(image_tensor - decrypted_wrong)).item()
        
        print(f"正确密码解密差异: {correct_diff}")
        print(f"错误密码解密差异: {wrong_diff}")
        
        if correct_diff < 1e-5 and wrong_diff > 0.1:
            print("✓ 测试通过: 错误密码无法正确解密！")
            return True
        else:
            print("✗ 测试失败: 密码验证机制可能有问题")
            return False
            
    except Exception as e:
        print(f"✗ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    print("=" * 60)
    print("开始测试修复后的可逆神经网络图像加密工具")
    print("=" * 60)
    
    results = []
    
    results.append(("可逆神经网络前向反向", test_inn_forward_backward()))
    results.append(("完整加密解密流程", test_encryption_flow()))
    results.append(("错误密码测试", test_wrong_password()))
    
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("所有测试通过！修复成功！")
    else:
        print("部分测试失败，请检查代码。")
    print("=" * 60)
