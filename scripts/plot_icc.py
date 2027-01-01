import os
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 设置 Times New Roman 字体
config = {
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 30,
}
plt.rcParams.update(config)


def draw_icc_plot_v4(output_path="images/icc_curve.pdf"):
    # 数据准备
    b = 0
    c = 0.2
    d = 0.9
    a_param = 1.7

    theta = np.linspace(-3.78, 3.6, 500)
    p = c + (d - c) / (1 + np.exp(-a_param * (theta - b)))
    mid_y = (c + d) / 2

    fig, ax = plt.subplots(figsize=(14, 10))

    # --- 画坐标系 ---
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.tick_params(axis="both", which="both", length=0)

    # 加粗坐标轴箭头
    arrow_kwargs = dict(fc="k", ec="k", linewidth=2.5, zorder=5)
    ax.arrow(-3.8, 0, 0, 1.05, head_width=0.15, head_length=0.04, **arrow_kwargs)
    ax.arrow(-3.8, 0, 7.8, 0, head_width=0.03, head_length=0.2, **arrow_kwargs)

    # ---------------------------
    # 加粗辅助线（渐近线和中线）
    line_kwargs = dict(color="darkorange", linestyle="--", linewidth=2.5, zorder=0)
    ax.hlines(y=c-0.02, xmin=-3.8, xmax=4.0, **line_kwargs)
    ax.hlines(y=d+0.02, xmin=-3.8, xmax=4.0, **line_kwargs)

    ax.vlines(
        x=b, ymin=0, ymax=mid_y, color="gray", linestyle="--", linewidth=2.5, zorder=0
    )
    ax.hlines(
        y=mid_y,
        xmin=-3.8,
        xmax=b,
        color="gray",
        linestyle="--",
        linewidth=2.5,
        zorder=0,
    )

    # 绘制主曲线
    ax.plot(theta, p, color="#1f77b4", linewidth=5.0, zorder=2)

    # 红色高亮部分
    idx_red = (theta >= b - 0.4) & (theta <= b + 0.4)
    ax.plot(
        theta[idx_red], p[idx_red], color="red", linewidth=3.5, zorder=3
    )

    # 绘制点 'a'
    ax.scatter([b], [mid_y], color="black", s=80, zorder=10)
    ax.text(b - 0.3, mid_y + 0.03, "a", fontsize=60, fontname="Times New Roman")

    # Y 轴标签：放在 x = -3.85（略左于你的 Y 轴箭头位置 -3.8）
    label_x = -3.85
    ax.text(label_x, c, "c", fontsize=60, va="center", ha="right")
    ax.text(label_x, mid_y, r"$\frac{c+d}{2}$", fontsize=70, va="center", ha="right")
    ax.text(label_x, d, "d", fontsize=60, va="center", ha="right")

    # X 轴标签：放在 y = -0.05（略低于 X 轴箭头 y=0）
    ax.text(b, -0.05, "b", fontsize=60, va="top", ha="center")
    ax.set_xticks([])
    ax.set_yticks([])

    # 缩短标签到坐标轴的距离
    ax.tick_params(axis="x", pad=0.01)
    ax.tick_params(axis="y", pad=0.01)

    # 添加轴标题
    ax.text(-4.1, 1.05, "P", fontsize=60, fontweight="bold", ha="right", va="center")
    ax.text(
        4.2, -0.05, r"$\theta$", fontsize=60, fontweight="bold", ha="center", va="top"
    )

    # 设置显示范围
    ax.set_xlim(-4.6, 4.5)
    ax.set_ylim(-0.1, 1.15)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    print(f"ICC 曲线已保存到 {output_path}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=str, default='images/icc_curve.pdf')
    args = parser.parse_args()
    draw_icc_plot_v4(output_path=args.output)
