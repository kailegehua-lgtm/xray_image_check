import tkinter as tk
from tkinter import filedialog, messagebox
import json
import os
from pathlib import Path

def test_save_functionality():
    print("测试保存功能...")
    
    root = tk.Tk()
    root.withdraw()
    
    try:
        print("  ✓ Tkinter创建成功")
        
        test_data = {
            'image_path': 'test_image.png',
            'image_size': [1000, 500],
            'annotations': [
                {
                    'class': '主板',
                    'bbox': [10, 20, 100, 200]
                },
                {
                    'class': '电池',
                    'bbox': [150, 250, 300, 350]
                }
            ]
        }
        
        print("  ✓ 测试数据创建成功")
        
        file_path = filedialog.asksaveasfilename(
            title="测试保存",
            defaultextension=".json",
            filetypes=[("JSON文件", "*.json")]
        )
        
        if file_path:
            print(f"  ✓ 用户选择保存路径: {file_path}")
            
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(test_data, f, ensure_ascii=False, indent=2)
                
                print(f"  ✓ 文件写入成功")
                
                with open(file_path, 'r', encoding='utf-8') as f:
                    loaded_data = json.load(f)
                
                print(f"  ✓ 文件读取验证成功")
                print(f"  ✓ 数据验证: {len(loaded_data['annotations'])} 个标注")
                
                messagebox.showinfo("成功", f"保存功能测试通过！\n文件: {os.path.basename(file_path)}")
                return True
                
            except Exception as e:
                print(f"  ✗ 文件操作失败: {e}")
                messagebox.showerror("错误", f"保存失败: {e}")
                return False
        else:
            print("  ⚠ 用户取消了保存")
            return False
            
    except Exception as e:
        print(f"  ✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        messagebox.showerror("错误", f"测试失败: {e}")
        return False

def main():
    print("=" * 60)
    print("标注工具保存功能测试")
    print("=" * 60)
    
    success = test_save_functionality()
    
    print("\n" + "=" * 60)
    if success:
        print("✓ 保存功能测试通过！")
        print("\n如果标注工具中仍然无法保存，可能是以下原因：")
        print("1. 标注工具中的数据格式问题")
        print("2. 文件路径权限问题")
        print("3. 数据序列化问题")
        print("\n建议：")
        print("- 检查保存路径是否有写入权限")
        print("- 尝试保存到桌面或文档文件夹")
        print("- 检查是否有防火墙或安全软件阻止")
    else:
        print("✗ 保存功能测试失败！")
        print("\n请检查系统环境和权限设置")
    print("=" * 60)

if __name__ == '__main__':
    main()