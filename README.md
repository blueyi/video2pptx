# video2pptx

> 从 PPT 讲解录屏视频中**还原幻灯片**并生成 `.pptx` 文件。
>
> 视频中长时间不动的画面 → 1 张 slide；出现 N 次真正的画面切换 → N 张 slide。
> 对鼠标移动、播放器进度条、讲者摄像头小窗、逐条动画、内嵌播放视频等噪声具备鲁棒性。

## 安装

```bash
pip install -e .            # 本地开发
# 或
pip install -e .[dev]       # 含测试依赖
```

依赖：`opencv-python`（或 headless）、`numpy`、`python-pptx`。

## 命令行用法

```bash
# 1. 默认参数
video2pptx lecture.mp4 -o lecture.pptx

# 2. 指定采样帧率
video2pptx lecture.mp4 --fps 2

# 3. 调整"两张 slide 之间"的相似度阈值（全部可选，带默认值）
video2pptx lecture.mp4 \
    --sim-phash 0.025 \      # pHash 归一化汉明距离上限，默认 0.025
    --sim-ssim  0.97  \      # SSIM 下限，默认 0.97
    --sim-hist  0.05  \      # 直方图差上限（前置过滤），默认 0.05
    --merge-gap-sec 60 \     # 允许合并的最大时间间隔（秒），默认 60
    --merge-policy  normal   # strict | normal | loose，默认 normal

# 4. 仅分析不出 PPT（调试/盘点 slide 数量）
video2pptx lecture.mp4 --analyze-only
```

### 相似度阈值调参速查

| 目标 | 参数建议 |
|------|---------|
| 更细（宁可多切）  | `--sim-phash 0.01 --sim-ssim 0.99 --merge-policy strict` |
| 更粗（宁可合并）  | `--sim-phash 0.05 --sim-ssim 0.93 --merge-policy loose`  |
| 禁止跨时间合并    | `--merge-gap-sec 0`                                      |

详见根仓库 `docs/video-to-ppt-extraction-design.md`。

## Python API

```python
from video2pptx import extract_slides, build_pptx, DedupConfig

slides = extract_slides(
    "lecture.mp4",
    fps_sample=2.0,
    dedup=DedupConfig(sim_phash=0.025, sim_ssim=0.97,
                      sim_hist=0.05, merge_gap_sec=60.0,
                      policy="normal"),
)
build_pptx(slides, "lecture.pptx")
```

## 核心设计

1. **采样与预处理**：OpenCV 按 `fps_sample` 抽帧 → 灰度 → 底部进度条遮罩 → 高斯模糊。
2. **双指标变化度量**：归一化直方图差 + pHash 汉明距离。
3. **状态机切分（STABLE / TRANSITION）+ 防抖**：差异超阈值进过渡；需连续 `K_stable` 帧稳定才开新 slide。
4. **切分阈值自适应**：取全视频差异序列的 98 分位数作为 `τ_high`。
5. **稳定期后 1/3 medoid 选代表帧**。
6. **全局相似度去重**：pHash + SSIM + 直方图联合判定；参数见上。
7. **python-pptx 组装**：按代表帧原始宽高比设置 slide 大小。

## 测试

```bash
pytest -q
# 含：哈希/直方图/SSIM 单元测试、状态机切分测试、去重阈值测试、
#     合成视频端到端测试（验证 "1 画面→1 slide"、"5 画面→5 slides"）
```

## 许可

MIT
