# 超市销售数据分析与预测

🔗 **在线体验**: https://ike8zrvqmujschbzdxsxw2.streamlit.app/


## 项目简介

基于超市销售数据，通过**描述性统计分析**和**机器学习预测模型**，挖掘销售规律、客户行为和商业洞察，为经营决策提供数据支持。

## 分析内容

### 1. 描述性分析
- **品类分析**: 各品类销售额、客单价、评分对比
- **客群分析**: 会员 vs 普通客户消费差异、性别消费偏好
- **时间趋势**: 按小时/星期/月份的销售波动规律
- **支付方式**: 不同支付渠道的使用占比与客单价
- **门店对比**: 各分店业绩差异与品类结构

### 2. 预测模型
- **模型对比**: 线性回归 vs 随机森林 vs 梯度提升
- **评估指标**: RMSE、MAE、R2、5折交叉验证
- **特征重要性**: 识别影响消费额的关键因素
- **应用演示**: 新客户消费额预测

## 技术栈

| 类别 | 工具 |
|------|------|
| 数据处理 | Pandas, NumPy |
| 可视化 | Matplotlib, Seaborn |
| 机器学习 | Scikit-learn |
| 开发环境 | Jupyter Notebook |

## 项目结构

    supermarket-sales-analysis/
    ├── README.md
    ├── data/
    │   └── supermarket_sales.csv
    ├── notebook/
    │   └── sales_analysis.ipynb
    ├── report/
    │   └── analysis_report.md
    └── requirements.txt

## 快速开始

1. 克隆项目:
        git clone https://github.com/你的用户名/supermarket-sales-analysis.git
        cd supermarket-sales-analysis

2. 安装依赖:
        pip install -r requirements.txt

3. 运行分析:
        jupyter notebook notebook/sales_analysis.ipynb

## 关键发现

- 品类销售额差异显著，重点关注高销售额品类的库存和促销策略
- 会员与普通客户消费行为存在差异，可通过会员权益优化提升客户价值
- 销售存在明显的时间规律（高峰/低谷时段），可优化排班和促销节奏
- 随机森林模型在消费额预测中表现最优，关键特征为单价和数量

## 作者

GOATKD35 | Python数据分析 & 机器学习项目实战

---

*本项目仅用于学习和作品展示*
