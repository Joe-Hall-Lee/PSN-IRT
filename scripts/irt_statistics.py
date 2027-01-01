# -*- coding: utf-8 -*-
import os
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# 数据集索引配置
DATASET_INDICES = {
    "ARC-C": 0,
    "BBH": 295,
    "Chinese SimpleQA": 6806,
    "GPQA Diamond": 9806,
    "GSM8K": 10004,
    "HellaSwag": 11323,
    "HumanEval": 21365,
    "MATH": 21529,
    "MBPP": 26529,
    "MMLU": 27029,
    "TheoremQA": 41071,
}


def calculate_icc(ability, difficulty, discrimination, guessing, feasibility):
    """计算四参数 Logistic 模型的项目特征曲线 (ICC)。"""
    exponent = discrimination * (ability - difficulty)
    exp_val = np.exp(-exponent)
    if np.isinf(exp_val):
        return guessing
    icc = guessing + (feasibility - guessing) / (1 + exp_val)
    return icc


def calculate_leh_at_ability(
    difficulty, discrimination, guessing, feasibility, ability=3.7716236
):
    """计算在给定能力值处的局部估计 Headroom (LEH) 分数。"""
    icc_at_ability = calculate_icc(
        ability, difficulty, discrimination, guessing, feasibility
    )
    if discrimination == 0 or (feasibility - guessing) == 0:
        return 0, icc_at_ability
    delta = 0.0001
    icc_slightly_lower = calculate_icc(
        ability - delta, difficulty, discrimination, guessing, feasibility
    )
    leh = (icc_at_ability - icc_slightly_lower) / delta
    if np.abs(leh) > 1e5:
        pass
    return leh, icc_at_ability


def calculate_fisher_information_at_ability(
    discrimination, p_theta, guessing, feasibility
):
    """计算在给定能力值 theta 处的 Fisher 信息。"""
    if (feasibility - guessing) == 0 or p_theta <= guessing or p_theta >= feasibility:
        return 0
    if p_theta == 0 or p_theta == 1:
        if (guessing == 0 and p_theta == 0) or (feasibility == 1 and p_theta == 1):
            pass
        else:
            return 0
    numerator = (
        discrimination**2 * (p_theta - guessing) ** 2 *
        (feasibility - p_theta) ** 2
    )
    denominator_factor = p_theta * (1 - p_theta)
    if denominator_factor == 0:
        return 0
    denominator = (feasibility - guessing) ** 2 * denominator_factor
    if denominator == 0:
        return 0
    return numerator / denominator


def analyze_irt_results(
    item_file="results/item_parameters.csv",
    output_file="results/dataset_analysis.csv",
    plot_boxplots=False,
    ability_for_leh_fisher=3.7716236,
):
    try:
        item_df = pd.read_csv(item_file)
    except FileNotFoundError as e:
        print(f"错误: 输入文件未找到 - {e.filename}")
        return None
    except pd.errors.EmptyDataError as e:
        print(f"错误: 输入文件为空 - {e.filename}")
        return None
    except Exception as e:
        print(f"读取输入文件时发生错误: {e}")
        return None

    required_columns = ["difficulty",
                        "discrimination", "guessing", "feasibility"]
    if not all(col in item_df.columns for col in required_columns):
        print(
            f"错误: Item file '{item_file}' 必须包含列: {required_columns}. 当前列: {item_df.columns.tolist()}"
        )
        return None

    sorted_indices = sorted(DATASET_INDICES.items(), key=lambda x: x[1])
    dataset_ranges = []
    actual_end_df = len(item_df) - 1
    for i in range(len(sorted_indices)):
        dataset_name, start = sorted_indices[i]
        next_start = (
            sorted_indices[i +
                           1][1] if i < len(sorted_indices) - 1 else len(item_df)
        )
        end = min(next_start - 1, actual_end_df)
        if start <= actual_end_df and start <= end:
            dataset_ranges.append((dataset_name, start, end))
        else:
            print(
                f"警告: 数据集 '{dataset_name}' 的索引范围 [{start}-{end}] 无效或部分超出数据实际范围 {actual_end_df}。跳过此数据集。"
            )

    if not dataset_ranges:
        print("错误：没有有效的数据集范围可供分析。")
        return None

    analysis_results = []
    all_datasets_for_plot = pd.DataFrame()

    for dataset_name, start_idx, end_idx in dataset_ranges:
        dataset_items = item_df.iloc[start_idx: end_idx + 1].copy()
        if dataset_items.empty:
            print(f"警告: 数据集 '{dataset_name}' 在切片后为空。跳过。")
            continue

        leh_p_theta = dataset_items.apply(
            lambda row: calculate_leh_at_ability(
                row["difficulty"],
                row["discrimination"],
                row["guessing"],
                row["feasibility"],
                ability=ability_for_leh_fisher,
            ),
            axis=1,
            result_type="expand",
        )
        dataset_items["LEH"] = leh_p_theta[0]
        dataset_items["P_at_ability"] = leh_p_theta[1]

        dataset_items["Fisher Information"] = dataset_items.apply(
            lambda row: calculate_fisher_information_at_ability(
                row["discrimination"],
                row["P_at_ability"],
                row["guessing"],
                row["feasibility"],
            ),
            axis=1,
        )

        dataset_items_for_plot_slice = dataset_items.copy()
        dataset_items_for_plot_slice["Dataset"] = dataset_name
        all_datasets_for_plot = pd.concat(
            [all_datasets_for_plot, dataset_items_for_plot_slice]
        )

        item_stats = {
            "Dataset": dataset_name,
            "Difficulty": dataset_items["difficulty"].mean(),
            "Discrimination": dataset_items["discrimination"].mean(),
            "Guessing Rate": dataset_items["guessing"].mean(),
            "Feasibility": dataset_items["feasibility"].mean(),
            "LEH": dataset_items["LEH"].mean(),
            "Fisher Information": dataset_items["Fisher Information"].mean(),
        }
        analysis_results.append(item_stats)

    result_df = pd.DataFrame(analysis_results)
    if result_df.empty:
        print("错误：未能生成任何分析结果。")
        return None

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    result_df.to_csv(output_file, index=False)
    print(f"Analysis results saved to {output_file}")

    rank_df = result_df.copy()
    if not rank_df.empty:
        rank_df["Difficulty_Rank"] = rank_df["Difficulty"].rank(
            ascending=False)
        rank_df["Discrimination_Rank"] = rank_df["Discrimination"].rank(
            ascending=False)

        if "Guessing Rate" in rank_df.columns:
            rank_df["Guessing_Rank"] = rank_df["Guessing Rate"].rank(
                ascending=True)
        else:
            print("警告：Guessing Rate 列不存在，无法计算 Guessing_Rank。")

        rank_df["Feasibility_Rank"] = rank_df["Feasibility"].rank(
            ascending=False)
        rank_df["LEH_Rank"] = rank_df["LEH"].rank(ascending=False)
        rank_df["Fisher Information_Rank"] = rank_df["Fisher Information"].rank(
            ascending=False
        )

        rank_cols_for_total = [
            "Difficulty_Rank",
            "Discrimination_Rank",
            "Guessing_Rank",
            "Feasibility_Rank",
            "LEH_Rank",
            "Fisher Information_Rank",
        ]
        existing_rank_cols = [
            col for col in rank_cols_for_total if col in rank_df.columns
        ]

        if len(existing_rank_cols) == len(rank_cols_for_total):
            rank_df["Total_Rank"] = rank_df[existing_rank_cols].sum(axis=1)
            rank_df = rank_df.sort_values(by="Total_Rank")
        else:
            print(
                f"警告: 由于部分排名列缺失，无法计算 Total_Rank。缺失的列可能为: {set(rank_cols_for_total) - set(existing_rank_cols)}"
            )

        rank_output_file = output_file.replace(".csv", "_rankings.csv")
        rank_df.to_csv(rank_output_file, index=False)
        print(f"Ranking results saved to {rank_output_file}")
    else:
        print("警告：result_df 为空，跳过排名计算。")

    if plot_boxplots:
        if (
            all_datasets_for_plot.empty
            or "Dataset" not in all_datasets_for_plot.columns
        ):
            print(
                "错误: 用于箱线图的数据 (all_datasets_for_plot) 为空或缺少 'Dataset' 列。无法绘制。"
            )
        else:
            sns.set(style="whitegrid")
            plt.rcParams.update(
                {
                    # 使用 Type 42 字体 (TrueType)
                    "pdf.fonttype": 42,
                    "ps.fonttype": 42,           # 确保 PostScript 也使用 42
                    "font.family": "Times New Roman",
                    "font.weight": "bold",
                    "axes.labelweight": "bold",  # 轴标题
                    "axes.titleweight": "bold",  # 图标题
                }
            )

            num_boxplot_rows = 2
            num_boxplot_cols = 3

            # 增大图像尺寸，尤其高度，以容纳大字体和完整数据集名称
            fig_width = num_boxplot_cols * 7
            fig_height = num_boxplot_rows * 7
            fig, axes = plt.subplots(
                num_boxplot_rows, num_boxplot_cols, figsize=(
                    fig_width, fig_height)
            )

            params_to_plot = [
                "difficulty",
                "discrimination",
                "guessing",
                "feasibility",
                "LEH",
                "Fisher Information",
            ]

            # 保留完整数据集名称
            unique_datasets_in_plot_data = all_datasets_for_plot["Dataset"].unique(
            )
            dataset_order = [
                name
                for name, _ in sorted(DATASET_INDICES.items(), key=lambda x: x[1])
                if name in unique_datasets_in_plot_data
            ]

            ax_flat = axes.flatten()

            for i, param in enumerate(params_to_plot):
                if i >= len(ax_flat):
                    break
                ax = ax_flat[i]

                sns.boxplot(
                    ax=ax,
                    x="Dataset",
                    y=param,
                    data=all_datasets_for_plot,
                    palette="Set3",
                    order=dataset_order
                )

                title = param.capitalize().replace("_", " ")
                if param == "LEH":
                    title = "LEH"
                elif param == "Fisher Information":
                    title = "Fisher Information"
                elif param == "guessing":
                    title = "Guessing Rate"
                elif param == "discrimination":
                    title = "Discriminability"

                ax.set_title(title, fontsize=22)
                # 保留完整名称，rotation=45，但增大图像高度以避免重叠
                # Y 轴设置（所有行都保留）
                ax.tick_params(axis="y", labelsize=22)
                ax.set_ylabel(title, fontsize=22)

                # X 轴设置：仅最后一行显示标签和标题
                current_row = i // num_boxplot_cols
                if current_row == (num_boxplot_rows - 1):  # 最后一行
                    ax.set_xticklabels(
                        ax.get_xticklabels(), rotation=45, ha="right", fontsize=22
                    )
                    ax.set_xlabel("Dataset", fontsize=24)
                else:  # 上面的行：隐藏 X 轴标签
                    ax.set_xticklabels([])  # 清空 X 轴刻度标签
                    ax.set_xlabel("")  # 不显示 X 轴标题

            # 隐藏多余子图
            total_subplots = num_boxplot_rows * num_boxplot_cols
            for j in range(len(params_to_plot), total_subplots):
                if j < len(ax_flat):
                    fig.delaxes(ax_flat[j])

            # 先 tight_layout
            plt.tight_layout(pad=3.0, h_pad=4.0, w_pad=2.0)
            # 为旋转的 X 轴标签预留底部空间
            fig.subplots_adjust(bottom=0.22)

            try:
                os.makedirs("images", exist_ok=True)
                plt.savefig("images/benchmark_analysis.pdf",
                            bbox_inches="tight", format="pdf")
                print("箱线图已保存到 images/benchmark_analysis.pdf。")
            except Exception as e:
                print(f"保存箱线图时发生错误: {e}")
            plt.close(fig)

    return result_df if "result_df" in locals() and result_df is not None else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--item_file", type=str,
                        default="results/item_parameters.csv")
    parser.add_argument("--output_file", type=str,
                        default="results/dataset_analysis.csv")
    parser.add_argument("--no_plot", action="store_true",
                        help="Skip generating the boxplot figure")
    args = parser.parse_args()
    df_results = analyze_irt_results(
        plot_boxplots=not args.no_plot,
        item_file=args.item_file,
        output_file=args.output_file,
    )
    if df_results is not None and not df_results.empty:
        print("\nSummary Analysis DataFrame:")
        print(df_results.to_string(index=False))
