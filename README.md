# PN 结偏压扫描（晶圆产线）

面向晶圆产线的 PN 结偏压扫描功能：一维漂移-扩散求解器输出 I-V 曲线，
并在每个偏压点标注**载流子密度跨越量级（10 的整数次幂）的位置**。
批次服务对坏器件做故障隔离，单点数据入库 p99 < 12 ms，
单进程 120 万未知量求解峰值内存 < 1.1 GiB。

## 快速开始

```bash
python3 -m venv .venv && .venv/bin/pip install numpy scipy pytest
.venv/bin/python -m pytest tests/            # 全部验收测试
PYTHONPATH=. .venv/bin/python scripts/run_demo.py --out /tmp/pn_demo
```

演示产物：`iv.db`（SQLite）、`iv_curve.json/csv`、`report.html`
（I-V 曲线 + 各偏压点载流子密度分布与量级跨越标注，自包含 HTML）。

## 物理模型

- 方程：Poisson + 电子/空穴连续性（稳态漂移-扩散）
- 离散：Scharfetter-Gumm（指数拟合，热平衡下电流严格为零）
- 复合/产生：SRH 复合 + Selberherr 碰撞电离（雪崩击穿）
- 边界：两端欧姆接触（Dirichlet）；阳极（p 侧）接地，二极管电压
  V = V_anode − V_cathode，正偏 V > 0
- 求解：耦合牛顿法（全解析 Jacobian，含雪崩 dα/dE 与 dG/dJ 耦合），
  电位更新阻尼 + 弱线搜索；平衡态用非线性 Poisson（Boltzmann 统计）引导
- 变量缩放：u=ψ/Vt，ν=n/n₀，ρ=p/n₀（n₀=最大掺杂），Jacobian 行缩放残差判敛

## 关键约束与达标情况

| 约束 | 实现 | 实测 |
|---|---|---|
| 120 万未知量，进程峰值 ≤ 1.1 GiB | 带状 Jacobian（11 条对角线）直接组装 + LAPACK `solve_banded`，无 CSR/COO 拷贝；求解器内置 `MemoryGuard` 超限即抛 `MemoryBudgetExceeded` | **0.637 GiB**（58% 预算），4.5 s（`tests/test_memory_budget.py`，子进程测量 ru_maxrss） |
| 单点入库 p99 < 12 ms | SQLite WAL + synchronous=NORMAL，单点独立事务，预编译语句 | p99 ≈ 0.2–1 ms（`tests/test_db_ingest.py`，2000 点） |
| 坏器件不整批失败 | `BatchService` 逐器件 try/except 隔离：参数校验失败→`invalid`，求解失败→`failed`，未预期异常→兜底隔离；批次继续，每器件结果落库标记状态 | `tests/test_batch_service.py`（含崩溃注入） |

## 验收覆盖

| 验收项 | 测试 | 判据 |
|---|---|---|
| 零偏热平衡 | `test_equilibrium.py` | J≈0、准费米能级平坦（<1 µV）、Vbi 与解析值 <2%、耗尽宽度 <15%、体内电中性 |
| 反向击穿 | `test_breakdown.py` | 雪崩开启时电流陡升 ≥4 个量级、BV 与单边突变结估计在因子 2 内、末 5 V 内上升 ≥2 个量级；雪崩关闭对照组不击穿 |
| 极窄耗尽区 | `test_narrow_depletion.py` | 5e19 cm⁻³ 对称掺杂（W≈8 nm）：结区网格 ≤ W/20、W 数值/解析 ∈ [0.75,1.25]、跨越点定位于结区 ±3W 内、正反向扫描收敛且整流 |
| 扫描电压方向反转 | `test_reversal.py` | 链式扫描 0→+0.8→−10 V 与独立正向/反向扫描逐点一致（显著电流 2% 内，近零电流绝对容差 1e-9 A/cm²）；电压路径单调性分段正确；非法步长符号拒绝 |

## 量级跨越标注

`crossings.find_decade_crossings(x, density)`：对 log₁₀(密度) 扫描，
整数级跨越处按对数线性插值出位置，输出
`{carrier, decade, x_m, direction}`。每个偏压点的跨越列表随 I-V 数据
一并入库（`iv_points.crossings_json`）并写入 JSON/CSV/HTML 报告。

## 批次服务

```python
from pnjunction import BatchService, DeviceJob, DeviceSpec, IVStore, SweepSegment

store = IVStore("line.db")
svc = BatchService(store)                    # 默认内存预算 1.1 GiB/进程
report = svc.run_batch([
    DeviceJob("wafer-01", DeviceSpec(length_m=2e-6, na=1e23, nd=1e22),
              [SweepSegment(0.0, 0.8, 0.05), SweepSegment(0.8, -5.0, -0.2)]),
    ...
])
# report.outcomes: 每器件 status(ok/failed/invalid)、run_id、n_points、error
```

- 每器件可选独立时间预算（默认 600 s），超时按失败隔离
- 器件间做 RSS 检查 + GC，求解器内部每牛顿迭代检查内存预算
- 扫描引擎：续接（上一收敛解作初值）+ 失败步长减半（至最小步长），
  方向反转天然支持（段列表任意升降）；电流超过阈值或上升 ≥3 个量级后
  失敛判定为击穿（电压控制无法越过 BV，属正常终止）

## 已知限制

- 一维、恒定迁移率、全电离、非简并统计；高注入/简并效应未建模
- 反向漏电流 ~1e-15 A/cm² 以下时受数值噪声底限制（对超高掺杂器件
  反向电流符号不可分辨，测试按阻断+整流比验收）
- 击穿电压为电压控制续接的终止点估计，精度受步长与网格影响
  （验收取因子 2 容差带）

## 代码结构

```
pnjunction/
  constants.py   物理常数与硅材料参数（SI 单位）
  device.py      器件规格、校验、解析估计（Vbi/W/BV）
  mesh.py        均匀/结区几何加密网格
  solver.py      漂移-扩散牛顿求解器（SG 离散、SRH+雪崩、MemoryGuard）
  sweep.py       扫描引擎（续接、自适应子步、方向反转、击穿判定）
  crossings.py   载流子密度量级跨越检测
  models.py      数据模型（BiasPoint/SweepResult/Crossing…）
  db.py          SQLite 入库（WAL，单点事务）
  service.py     批次服务（故障隔离）
  memutil.py     RSS 监控与预算守卫
  plot.py        自包含 HTML 报告（I-V + 密度分布 + 跨越标注）
scripts/
  memory_benchmark.py   120 万未知量内存基准（子进程测量）
  run_demo.py           端到端演示
tests/                  验收与单元测试
```
