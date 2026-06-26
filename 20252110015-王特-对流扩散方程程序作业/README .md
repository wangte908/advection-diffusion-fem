# 一维对流扩散方程有限元作业说明
## 一、运行环境
Python 3.8 及以上版本
需要安装依赖库，打开cmd输入：
pip install numpy matplotlib scipy

## 二、文件介绍
1. advection_diffusion_FEM.py 主程序
实现标准Galerkin、迎风格式、SUPG三种有限元格式；
自动组装单元刚度矩阵、施加Dirichlet边界、求解方程组；
自动绘制3张结果图，控制台输出全部误差数据。

## 三、运行方法
1. 将所有文件放在同一个文件夹内；
2. cmd进入该文件夹路径；
3. 执行命令：python advection_diffusion_FEM.py

## 四、程序自动输出内容
1. Pe0p1_compare.png：Pe=0.1扩散占优多格式对比图
2. Pe3p0_compare.png：Pe=3.0对流占优振荡对比图
3. convergence_curve.png：网格加密收敛对数误差曲线
4. 控制台打印完整误差汇总表格

## 五、补充说明
1. 解析解使用np.expm1函数，解决高Pe下指数溢出问题；
2. 代码内置函数计算矩阵对称误差，验证矩阵非对称特性；
3. 本代码AI辅助搭建函数与绘图框架，单元矩阵、有限元离散、边界处理逻辑由本人独立推导并可完整讲解。