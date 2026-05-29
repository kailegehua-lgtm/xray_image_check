# 成对 X 光图漏检复核脚本

脚本文件：`pair_compare.py`

适用场景：
- 一张大图中左边是参考图，右边是同型号质检图
- 质检图上可能已经有红框、红字、绿字等已检出标记
- 目标是找出未被标记覆盖的新增疑似差异

## 当前流程

1. 按左右半区自动切分
2. 在每个半区内定位手机主体框
3. 识别彩色标注区域并生成忽略 mask
4. 将右图配准到左图
5. 在结构纹理区域内做差异检测
6. 输出可视化图、差异 mask、结果 JSON

## 单张运行

```bash
python pair_compare.py --image your_image.png
```

默认输出目录：

```text
outputs/pair_compare/
```

输出内容：
- `*_aligned_right.png`：右图配准结果
- `*_ignore_mask.png`：忽略区域
- `*_diff_mask.png`：差异区域
- `*_visualization.png`：在原图上画出的疑似差异框
- `*_result.json`：结构化结果

## 批量运行

```bash
python pair_compare.py --input-dir your_folder --glob *.png
```

批量模式会额外生成：

- `outputs/pair_compare/summary.csv`

字段包括：
- 图片路径
- 差异数量
- JSON 结果路径
- 可视化结果路径

## 当前版本的边界

这是首版规则方案，优点是：
- 不依赖型号标注
- 可直接处理“左参考、右质检”的固定版式
- 能自动忽略大部分彩色已标注区域

当前仍需要结合你的真实批量样本继续调参，重点通常包括：
- 忽略区膨胀范围
- 配准稳定性
- 结构区域阈值
- 差异面积阈值

如果后续样本里版式固定，这个脚本适合作为第一版漏检复核基线。
