import click
import os
from typing import Optional, Tuple

from crypto import encrypt_image, decrypt_image, ImageEncryptor


@click.group()
@click.version_option(version='1.0.0')
def cli():
    """
    基于可逆神经网络的图像加密工具
    
    支持图像的加密与解密操作。
    """
    pass


@cli.command()
@click.option('--input', '-i', required=True, type=click.Path(exists=True),
              help='输入图像文件路径（支持 PNG, JPG 等格式）')
@click.option('--output', '-o', required=True, type=click.Path(),
              help='输出加密图像路径（建议使用 .png 扩展名）')
@click.option('--password', '-p', required=True, prompt=True, hide_input=True,
              confirmation_prompt=True, help='加密密码')
@click.option('--binary', '-B', is_flag=True, default=False,
              help='二进制模式，输出为 .enc 格式（无法用图像查看器打开）')
@click.option('--hidden-channels', '-c', default=64, type=int,
              help='神经网络隐藏层通道数（默认：64）')
@click.option('--num-blocks', '-b', default=4, type=int,
              help='可逆块数量（默认：4）')
@click.option('--image-size', '-s', default=None, type=str,
              help='调整图像大小，格式：宽x高（例如：256x256），不指定则保持原尺寸')
@click.option('--device', '-d', default=None, type=str,
              help='计算设备（cpu 或 cuda，不指定则自动选择）')
@click.option('--verbose', '-v', is_flag=True, default=False,
              help='显示详细信息')
def encrypt(input, output, password, binary, hidden_channels, num_blocks, image_size, device, verbose):
    """
    加密图像
    
    使用可逆神经网络加密图像，默认输出为可查看的 PNG 图像（噪声图）。
    
    默认模式（推荐）：
    - 输入：普通图像（PNG, JPG 等）
    - 输出：加密后的 PNG 图像（看起来像噪声，但可以用任何图像查看器打开）
    - 解密时可以从这张噪声图恢复原始图像
    
    二进制模式（--binary）：
    - 输出：PyTorch 专用格式（.enc），无法用图像查看器打开
    - 优点：无精度损失
    """
    visual = not binary
    
    try:
        if verbose:
            click.echo(f'开始加密图像: {input}')
            click.echo(f'输出文件: {output}')
            click.echo(f'加密模式: {"可视化 (PNG)" if visual else "二进制 (.enc)"}')
        
        size_tuple = None
        if image_size:
            try:
                width, height = map(int, image_size.lower().split('x'))
                size_tuple = (height, width)
                if verbose:
                    click.echo(f'调整图像大小为: {width}x{height}')
            except ValueError:
                click.echo('错误: 图像大小格式错误，请使用 "宽x高" 格式，例如: 256x256')
                return
        
        if verbose:
            click.echo(f'神经网络配置: 隐藏通道={hidden_channels}, 可逆块={num_blocks}')
            click.echo(f'计算设备: {device if device else "自动选择"}')
        
        output_path = encrypt_image(
            image_path=input,
            password=password,
            output_path=output,
            hidden_channels=hidden_channels,
            num_blocks=num_blocks,
            image_size=size_tuple,
            device=device,
            visual=visual
        )
        
        click.echo(f'✓ 图像加密成功！')
        click.echo(f'  输入: {input}')
        click.echo(f'  输出: {output_path}')
        
        if visual:
            click.echo('  模式: 可视化加密（可作为图像查看，看起来像噪声图）')
        else:
            click.echo('  模式: 二进制加密（.enc 格式，无法用图像查看器打开）')
        
        if verbose:
            file_size = os.path.getsize(output_path)
            click.echo(f'  文件大小: {file_size} 字节')
            
    except Exception as e:
        click.echo(f'✗ 加密失败: {str(e)}')
        raise click.Abort()


@cli.command()
@click.option('--input', '-i', required=True, type=click.Path(exists=True),
              help='输入加密文件路径（支持标准 .enc 格式和可视化 .png 格式）')
@click.option('--output', '-o', required=True, type=click.Path(),
              help='输出解密图像路径')
@click.option('--password', '-p', required=True, prompt=True, hide_input=True,
              help='解密密码')
@click.option('--hidden-channels', '-c', default=64, type=int,
              help='神经网络隐藏层通道数（默认：64）')
@click.option('--num-blocks', '-b', default=4, type=int,
              help='可逆块数量（默认：4）')
@click.option('--device', '-d', default=None, type=str,
              help='计算设备（cpu 或 cuda，不指定则自动选择）')
@click.option('--verbose', '-v', is_flag=True, default=False,
              help='显示详细信息')
def decrypt(input, output, password, hidden_channels, num_blocks, device, verbose):
    """
    解密图像
    
    使用可逆神经网络解密加密文件，恢复原始图像。
    自动检测加密文件类型（标准 .enc 格式或可视化 .png 格式）。
    """
    try:
        if verbose:
            click.echo(f'开始解密图像: {input}')
            click.echo(f'输出文件: {output}')
        
        if verbose:
            click.echo(f'神经网络配置: 隐藏通道={hidden_channels}, 可逆块={num_blocks}')
            click.echo(f'计算设备: {device if device else "自动选择"}')
        
        output_path = decrypt_image(
            encrypted_path=input,
            password=password,
            output_path=output,
            hidden_channels=hidden_channels,
            num_blocks=num_blocks,
            device=device
        )
        
        click.echo(f'✓ 图像解密成功！')
        click.echo(f'  输入: {input}')
        click.echo(f'  输出: {output_path}')
        
        if verbose:
            file_size = os.path.getsize(output_path)
            click.echo(f'  文件大小: {file_size} 字节')
            
    except ValueError as e:
        if 'Invalid password' in str(e):
            click.echo('✗ 密码错误！请检查密码是否正确。')
        else:
            click.echo(f'✗ 解密失败: {str(e)}')
        raise click.Abort()
    except Exception as e:
        click.echo(f'✗ 解密失败: {str(e)}')
        raise click.Abort()


@cli.command()
@click.option('--input', '-i', required=True, type=click.Path(exists=True),
              help='输入图像文件路径')
@click.option('--encrypted', '-e', required=True, type=click.Path(),
              help='加密文件路径（默认使用 .png 格式）')
@click.option('--output', '-o', required=True, type=click.Path(),
              help='输出解密图像路径（用于验证）')
@click.option('--password', '-p', required=True, prompt=True, hide_input=True,
              confirmation_prompt=True, help='加密/解密密码')
@click.option('--binary', '-B', is_flag=True, default=False,
              help='使用二进制模式进行测试（输出 .enc 格式）')
@click.option('--hidden-channels', '-c', default=64, type=int,
              help='神经网络隐藏层通道数（默认：64）')
@click.option('--num-blocks', '-b', default=4, type=int,
              help='可逆块数量（默认：4）')
@click.option('--device', '-d', default=None, type=str,
              help='计算设备（cpu 或 cuda，不指定则自动选择）')
def test(input, encrypted, output, password, binary, hidden_channels, num_blocks, device):
    """
    测试加密解密功能
    
    执行完整的加密和解密流程，验证功能是否正常工作。
    默认使用可视化模式（输出 PNG 图像），可使用 --binary 切换到二进制模式。
    """
    visual = not binary
    
    try:
        click.echo('开始测试加密解密功能...')
        click.echo('-' * 50)
        click.echo(f'测试模式: {"可视化 (PNG)" if visual else "二进制 (.enc)"}')
        
        click.echo('\n步骤 1: 加密图像')
        encrypt_image(
            image_path=input,
            password=password,
            output_path=encrypted,
            hidden_channels=hidden_channels,
            num_blocks=num_blocks,
            device=device,
            visual=visual
        )
        click.echo('✓ 加密成功')
        
        if visual:
            click.echo('  提示: 加密文件是一张噪声图，可以用图像查看器打开')
        
        click.echo('\n步骤 2: 解密图像')
        decrypt_image(
            encrypted_path=encrypted,
            password=password,
            output_path=output,
            hidden_channels=hidden_channels,
            num_blocks=num_blocks,
            device=device
        )
        click.echo('✓ 解密成功')
        
        click.echo('\n' + '-' * 50)
        click.echo('✓ 测试完成！加密解密功能正常工作。')
        click.echo(f'  原始图像: {input}')
        click.echo(f'  加密文件: {encrypted}')
        click.echo(f'  解密图像: {output}')
        
        if visual:
            click.echo('\n  可视化模式说明:')
            click.echo('  - 加密文件是一张看起来像噪声的 PNG 图像')
            click.echo('  - 可以用任何图像查看器打开，但无法识别原始内容')
            click.echo('  - 解密时会自动检测这是可视化加密文件')
        else:
            click.echo('\n  二进制模式说明:')
            click.echo('  - 加密文件是 .enc 格式，无法用图像查看器打开')
            click.echo('  - 优点：无精度损失')
        
        click.echo('\n请比较原始图像和解密图像，确认质量是否一致。')
        
    except Exception as e:
        click.echo(f'✗ 测试失败: {str(e)}')
        raise click.Abort()


if __name__ == '__main__':
    cli()
