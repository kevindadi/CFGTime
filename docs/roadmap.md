# CFGTime 下一代实现规划：前沿二进制静态时序分析与 PrioritizedTPN 协同调度规划

本文档定义 **CFGTime**（`https://github.com/kevindadi/CFGTime`）在聚焦 **Rust `#![no_std]`**（`riscv32`、`riscv64`、`aarch64`、`x86-64`）后的下一阶段技术实现路线图。

整个静态性能与实时性验证体系由**两个职责边界清晰、通过标准化 TDG JSON 契约深度咬合的自研引擎**组成：

1. **底层二进制时序与并发切片引擎 —— `CFGTime`（本仓库，Rust）**：
   对标国际最前沿二进制静态 WCET 分析器（参考 AbsInt aiT、OTAWA v2、SWEET、Platin 的核心静态分析方法论，并针对 Rust `#![no_std]` 零成本抽象与 `async` 协程状态机做深度特化），从编译链接后的 ELF + DWARF + Board Profile 出发，静态证明并输出**双界执行时间区间 `[BCET, WCET]`**、**按锁切分的 `2k + 1` 段精确时序与可抢占性标记**、**抢占缓存恢复开销（CRPD / `recovery_cost`）** 以及**任务依赖拓扑（TDG JSON）**。
2. **上层优先级时间 Petri 网验证与调度规划引擎 —— [`PrioritizedTPN` (`ptpn`)](https://github.com/kevindadi/PrioritizedTPN)（协同仓库，C++20）**：
   读取 `CFGTime` 生成或回填认证（`"wcet_kind": "certified"`）的 **扩展任务依赖图（TDG JSON）**，经最小同构降级 $\mathcal{L}_{\min}$ 转换为 **11 元组优先级时间 Petri 网（P-TPN）** 及语义追踪表 `LoweringTrace`，利用 SIMD 加速的符号 **DBM 状态类图（State-Class Graph）**、双极 $T_S \uplus T_{NS}$ 抢占/非抢占核锁定语义、自旋锁忙占语义以及内置 **HiGHS `solve_scg_window_lp`**，精确认证单任务与端到端链路的 `wcrt` / `bcrt`、`WitnessDecomposition`（排队/服务/抢占中断/恢复/自旋等待/锁阻塞精确分解）、死锁与永久挂起证明，并通过 `ptpn allocate` 完成多核分配与调度规划。

> [!IMPORTANT]
> **核心架构原则：绝不重复造轮子。** `CFGTime` 不在 Rust 侧重复实现一套 DBM 状态类可达性或 Petri 网 LP 求解器；现有 `crates/cfgtime/src/system_model.rs` 仅保留为单二进制轻量级快速粗检摘要，所有精确的**优先级时间 Petri 网状态空间探索、抢占恢复见证分解与多核调度规划**统一交由 `PrioritizedTPN` (`ptpn`) 承载，`CFGTime` 专注于把二进制级静态时序精度推向极致并无缝产出/消费 `ptpn` 的认证契约。

---

## 1. 双仓库现状基线与精准咬合点分析

### 1.1 `CFGTime` 当前已落地基线（`v0.1` / `cfg_schema_version = "2.45"`）

| 模块 | 当前已实现能力 | 代码位置 |
|---|---|---|
| **ELF 与 CFG 前端** | ELF 加载、Capstone 四架构解码（`riscv32`/`riscv64`/`aarch64`/`x86-64`）、`FunctionCfg` + `ProgramCfg`、跳转表/函数指针表/返回指针/栈槽间接调用恢复 | `loader.rs`, `arch.rs`, `cfg.rs`, `origin.rs`, `analysis.rs` |
| **DWARF 与 Rust `no_std` 规则** | `gimli` 行号/内联帧（`DW_TAG_inlined_subroutine`）/结构体与 `&dyn` vtable 恢复；`embassy-executor`（`Spawner::spawn` -> `TaskStorage::poll`）、`rtic`、`critical-section`、`embassy-sync`、`spin` 识别 | `dwarf.rs`, `rules.rs`, `runtime.rs` |
| **微架构时序与 IPET** | Board Profile v2；LRU I/D-Cache（行切分、CCG、冲突图）、分支预测 + BTB + RAS 状态乘积、顺序多发射 `[pipeline]`；`longest-path` 与 `microlp` `cfg-ipet`（含 SESE 分区压缩）；F4/FFX 流事实与规范计数循环上界推断 | `timing.rs`, `icache.rs`, `dcache.rs`, `branch_prediction.rs`, `btb.rs`, `ras.rs`, `ipet.rs`, `loop_bounds.rs`, `flow_facts/` |

### 1.2 `PrioritizedTPN` (`ptpn`) 已具备的上层能力与天然接口契约

审视 `PrioritizedTPN` 代码库可见，其前端 `ptpn::tdg::Graph` 与验证器 `ptpn::verify` **已经预留了与底层二进制 WCET 工具对接的完整形式化契约**：

1. **五级 WCET 溯源状态机（诊断码 `E-VAL-012` 与 `--require-certified-wcet`）**：
   - `TaskSpec::wcet`（`wcet_kind`, `wcet_method`, `wcet_artifact`）原生支持 `pending` -> `estimated` / `measured` / `model` -> **`certified`**；
   - 设计阶段架构师可用 `"wcet_kind": "pending", "time": []` 通过 `ptpn check` 验证拓扑，待 Rust `#![no_std]` 固件编译后由 **`CFGTime` 自动回填实证双界并升级为 `"wcet_kind": "certified"`**，从而解锁 `ptpn allocate --require-certified-wcet` 的全认证多核搜索！
2. **`2k + 1` 锁分段时序契约（诊断码 `E-VAL-015`）**：
   - `PrioritizedTPN` 要求声明了 $k$ 把锁 `"locks": [l_1, ..., l_k]` 的任务必须提供 **`2*k + 1` 个执行时间段** `time: [[min_0, max_0, pre_0], [min_1, max_1, pre_1], ..., [min_{2k}, max_{2k}, pre_{2k}]]`（分别对应临界区前 Pre-CS、各段临界区 CS、临界区间及临界区后 Post-CS），且每段支持独立的 `preemptible` 与 `priority` 覆盖！
   - 这恰恰是手工测量极难获得、而 **`CFGTime` 在 `FunctionCfg` 上沿 `locks` 获取/释放节点做子图切片 IPET 能够全自动精确产出**的核心数据！
3. **双极 $T_S \uplus T_{NS}$ 语义与自旋锁忙占语义**：
   - `PrioritizedTPN` 的 11 元组 $\mathcal{N} = (P, T, \text{Pre}, \text{Post}, M_0, \text{Cap}, \text{SI}, \text{prio}, \text{core}, \text{susp}, \vartheta)$ 原生区分可挂起抢占段（$T_S$，秒表冻结 $\dot{h}_t = 0$ 或重启 $h_t := 0$）与**不可挂起核锁定段**（$T_{NS}$，`preemptible: false`，无条件保有核槽直至完成，完美对应 Rust `critical-section` 关中断段与 Embassy 同核不可抢占轮询步！）；
   - `resources: [{"id": "...", "kind": "mutex" | "spin"}]` 原生区分挂起让核锁（`mutex`，配合 `pip`/`pcp`/`srp`）与多核忙等自旋锁（`spin`，`spin::Mutex` 占用本地核槽且无 `[0,0]` Zeno 死循环）。
4. **观测无关状态类图（Observation-Free SCG）+ HiGHS `solve_scg_window_lp` + `WitnessDecomposition`**：
   - 原生支持 `--reduction {none, upper-bound, cone, symmetry, screen}` 降维、`--recovery-cost` 抢占恢复变迁注入、端到端 `EndToEndChain` 延迟认证、精确响应时间分解（`initial_queue`, `service_time`, `interruption_time`, `recovery_time`, `spin_wait`, `lock_wait`, `inter_segment_wait`）以及 `ptpn allocate` 多核 Pareto 分配优化。

### 1.3 当前需要补齐的关键能力缺口

1. **`CFGTime` 底层静态时序侧**：
   - 缺少**二进制值域与栈帧抽象解释**（导致 D-Cache 栈访问存在 `unresolved`、Rust `slice::Iter` 双指针循环未自动定界、`panic_bounds_check` 死分支未自动剪枝）；
   - 仅求解单目标 `maximize`（WCET），**尚未求解 `minimize`（BCET）**，无法填满 `ptpn` `TimeSegment` 所需的双界 `[min, max]`；
   - 尚未实现沿锁边界的 **`2k + 1` 子图分段时序切片** 与 **Embassy `TaskStorage<F>::poll` 协程判别式状态步拆解**；
   - 缺少跨函数 Must/May/Persistence 缓存抽象解释、内存 PMA 可缓存属性、**可过 `--require-safe` 的健全顺序流水线抽象域**以及喂给 `ptpn --recovery-cost` 的 **ECB/UCB 抢占缓存开销（CRPD）量化**。
2. **`CFGTime <-> PrioritizedTPN` 衔接与反馈侧**：
   - 缺少 TDG JSON 导出器（`ELF -> TDG`）、`pending` TDG JSON 自动回填器（`ELF + pending.tdg.json -> certified.tdg.json`）、周期到整数时间单位的**向外健全舍入器**，以及将 `ptpn` 的 `worst_case_path` / `WitnessDecomposition` / `R-ANA-*` 诊断反向映射回 Rust 源码行与 `.await` 挂起点的闭环诊断器。

---

## 2. 端到端双引擎协同架构蓝图

```mermaid
flowchart TD
    subgraph DesignAndBuild["输入与设计契约"]
        ELF["Rust #![no_std] ELF + DWARF\n(riscv32/64, aarch64, x86-64)"]
        BP["Board Profile v3\n(Clocks / PMA Memory / Cache / Pipeline / Bus / System)"]
        PTDG["可选设计期骨架: pending.tdg.json\n(wcet_kind = 'pending', 经 ptpn check 校验)"]
    end

    subgraph CFGTime["底层引擎: CFGTime (Rust 二进制静态时序与并发提取)"]
        VAI["Phase 1A: 二进制值域与栈帧抽象解释\n(Strided Interval + 栈地址消解 + 切片循环定界 + 死 panic 剪枝)"]
        RLIFT["Phase 1B: Rust no_std 语义与分段切片\n(2k+1 锁子图切片 / Embassy Poll 状态步拆解 / RTIC 提取 / 最大栈深)"]
        UARCH["Phase 2: 可认证微架构与双界 IPET\n([BCET, WCET] 最小-最大求解 / 跨函数 Must-May-Persist Cache / 健全顺序流水线 / ECB-UCB CRPD)"]
        BRIDGE["Phase 3: TDG 编译器与回填桥接层\n(向外健全时间单位量化 / wcet_kind='certified' 签发)"]
    end

    subgraph PTPN["上层引擎: PrioritizedTPN / ptpn (C++20 优先级时间 Petri 网验证与规划)"]
        LOWER["lower_tdg (最小同构降级 L_min + LoweringTrace)\n双极 T_S / T_NS 核锁定 + SpinLock 忙占 + 抢占恢复变迁"]
        SCG["SIMD DBM 状态类图探索 (StateClassExplorer)\n(cone / screen / symmetry / upper-bound / PIP-PCP-SRP-EDF-FIFO)"]
        SCGLP["HiGHS solve_scg_window_lp 精确认证\n(wcrt / bcrt / EndToEndChain / WitnessDecomposition / 死锁与永久挂起证明)"]
        ALLOC["ptpn allocate & 调度规划综合\n(MILP 种子 + 多核 Pareto 核分配 + 优先级/执行器分层建议)"]
    end

    FEEDBACK["Phase 4: 源码级闭环反馈与规划报告\n(最坏响应分解映射至 Rust 函数/源码行/.await 点 + 甘特图与架构调优建议)"]

    ELF --> VAI --> RLIFT --> UARCH --> BRIDGE
    BP --> VAI
    BP --> UARCH
    BP --> BRIDGE
    PTDG --> BRIDGE
    BRIDGE -->|"certified.tdg.json + recovery_cost"| LOWER
    LOWER --> SCG --> SCGLP --> ALLOC --> FEEDBACK
    ELF -. "DWARF 行号与内联帧映射" .-> FEEDBACK
```

---

## 3. 第一阶段（Phase 1）：`CFGTime` 二进制抽象解释与 Rust `no_std` 分段语义提升

本阶段消除底层二进制分析的 `unresolved` 盲区，并提取 `PrioritizedTPN` 所需的细粒度任务段与并发同步结构。

### M1.1 可执行事实驱动 Pass 调度器（改造 `crates/cfgtime/src/passes.rs`）

- 将声明式 `BUILTIN_PASSES` 升级为类型化 `PassContext` DAG 调度器：每个 Pass 显式声明输入/输出 `FactKey<T>`、`Soundness` 等级（`model-only` / `model-dependent` / `safe-upper-bound` / `estimate`）与配置哈希，为后续产出 `TaskSpec::wcet`（`wcet_kind`, `wcet_method`, `wcet_artifact`）提供可审计的认证溯源链。

### M1.2 二进制值域与栈帧地址抽象解释（新增 `crates/cfgtime/src/value_ai.rs`）

对标 AbsInt aiT 与 SWEET 的二进制抽象解释器，在四架构机器码上运行不动点迭代：

1. **跨步区间与同余域（Strided Interval）**：将每个通用寄存器与栈槽抽象为 $s \cdot [l, u] + o \pmod{2^w}$，精确追踪位与掩码（`idx & 3`）、移位寻址与结构体字段偏移；
2. **过程内/跨内联抽象栈帧（Abstract Stack Store）**：以入口 `sp_0` 为基准追踪 `[sp_0 + disp]` 的存取与溢出恢复，并结合调用图计算每个执行根的确定性栈地址区间；
3. **双指针差值域（Two-Pointer Slice Invariant）**：针对 Rust `#![no_std]` 最核心的 `for x in slice.iter()` 编译产物（`ptr` 每次递增 `elem_size` 直至 `ptr == end`），追踪 `end - ptr` 线性递减关系。

**三项核心收益**：
- **D-Cache / Data-Memory 栈访问全消解**：消除局部栈访问导致的 `unresolved_memory_accesses`，打通带 D-Cache 固件的 `--require-safe` 认证；
- **通用循环上界与下界推断（升级 `loop_bounds.rs`）**：同时推断循环最少迭代次数 `mincount`（服务于 BCET！）与最多迭代次数 `maxcount`（服务于 WCET！），并补齐 `x86-64` 标志位比较循环支持；
- **Rust 死分支自动剪枝**：自动识别抽象域下恒不成立的 `core::panicking::panic_bounds_check` / 算术溢出检查分支，作为零执行计数约束注入 IPET。

### M1.3 面向 `PrioritizedTPN` 契约的 Rust `no_std` 语义提升（新增 `crates/cfgtime/src/rust_lifting.rs`）

1. **`2k + 1` 锁临界区 CFG 自动分段切片（Lock-Span CFG Slicing，直通 `ptpn` `E-VAL-015` 契约）**：
   - 识别任务调用子图中的有界锁序列 $\vec{L}_i = (\ell_{i,1}, \dots, \ell_{i,k_i})$：
     - `critical_section::acquire/release` 及硬件关中断指令对（RISC-V `csrrc/csrrs mstatus, MIE`、AArch64 `msr daifset/daifclr`）$\longrightarrow$ 标记该临界区段 **`preemptible = false`**（触发 `ptpn` 的 $T_{NS}$ 核锁定定律）；
     - `spin::Mutex::lock` / drop 释放 $\longrightarrow$ 导出为 `ResourceSpec { id, kind: "spin" }`（触发 `ptpn` 多核自旋忙占语义）；
     - `embassy_sync::blocking_mutex` / RTIC 共享资源锁 $\longrightarrow$ 导出为 `ResourceSpec { id, kind: "mutex" }`（配合 `srp` / `pcp` / `pip` 策略）；
   - 以每个锁的 `acquire` 基本块与 `release` 基本块为切分边界，将任务 CFG 精确划分为 **`2*k_i + 1` 个单入口-多出口区域（Pre-CS, CS_1, Inter-CS, ..., Post-CS）**，供 Phase 2 逐段求解 `[BCET_s, WCET_s, preemptible_s]`！（对于分支条件加锁或循环内重复加锁情形，自动拆分为子任务节点或报诊断提示，严守 `ptpn` `2k+1` 不变量）。
2. **Embassy `TaskStorage<F>::poll` 协程状态机分步拆解**：
   - 解析 `poll()` 入口对协程状态判别式（discriminant）的分发跳转与写回目标状态，把单一 `async fn` 拆解为状态步节点集 $\{\tau_{i,\sigma_0 \to \sigma_1}, \dots\}$；
   - 每个状态步代表一次从被唤醒到下一个 `.await` 挂起点的连续执行：在同一线程级 `Executor` 内部天然不可被同级任务抢占，但可被更高优先级的 `InterruptExecutor` 或硬件 ISR 抢占；
   - 自动追踪状态步内的 `Spawner::spawn`、`Signal::signal`、`Channel::send`、`embassy_futures::join` 与 `Timer::after`，直接生成 TDG 的 `Precedence`（AND 广播）、`Branch`（XOR 分支）、`join_policy: "and"` 及带延迟边 `[d_min, d_max]`！
3. **RTIC 任务属性提取与静态最坏栈深（`stack_usage.rs`）**：
   - 从 RTIC 符号/DWARF 提取硬件中断号、静态优先级、软件任务消息队列容量（直接映射为 `ptpn` 的 `task_place_capacity`！）与 SRP 资源组；
   - 同步输出每任务与单核中断嵌套的最坏栈空间上界。

---

## 4. 第二阶段（Phase 2）：可认证微架构时序、`[BCET, WCET]` 双界与 CRPD 提取

本阶段将 `CFGTime` 的微架构时序引擎升级为同时满足 **安全下界（BCET）** 与 **安全上界（WCET）** 的工业级认证引擎。

### M2.1 双目标 `[BCET, WCET]` 分区 IPET 求解器（扩展 `ipet.rs` & `wcet.rs`）

- **`PrioritizedTPN` 强需求**：`ptpn` 的每个 `TimeSegment` 都接收闭区间 `[min, max]`（即 $[\alpha_t, \beta_t]$）。在多核与抢占式系统中，高优先级或前驱任务的执行时间越接近 `min`（BCET），有时反而会构造出更早的锁竞争或跨核唤醒干涉相位；若只填 `[0, wcet]`，既放大状态类图规模又丢失真实 `bcrt` 与 `jitter`（`wcrt - bcrt`）精度。
- **实现方案**：
  - 为每个基本块、CFG 边与状态乘积节点同时构建**下界代价 $c^{\min}$**（乐观但绝不高估，如 `may-hit` 取 hit、流水线取最小发射延迟）与**上界代价 $c^{\max}$**（悲观但绝不低估，如 `may-hit` 取 miss）；
  - 结合循环上下界 `[mincount, maxcount]` 与 FFX 非循环约束，在 `ipet.rs` 中对每个任务及每个 `2k + 1` 锁切片子图分别求解 `minimize`（得 `bcet_cycles`）与 `maximize`（得 `wcet_cycles`）；
  - 引入可选 Cargo feature `--features highs`（与 `PrioritizedTPN` 统一生态，接入高性能 HiGHS MILP 求解器，同时保留纯 Rust `microlp` 作为零 C 依赖默认后端）。

### M2.2 跨函数 Must / May / Persistence 缓存抽象解释与 PMA 属性（新增 `crates/cfgtime/src/cache_ai.rs`）

- 实现 Ferdinand & Wilhelm 经典三域缓存抽象解释：
  - **Must Domain**（最大可能年龄）证明 `always-hit` $\longrightarrow$ 压紧 `WCET` 上界；
  - **May Domain**（最小可能年龄）证明 `always-miss` $\longrightarrow$ 抬高并收紧 `BCET` 下界！
  - **跨调用图与多层循环 Persistence Domain** $\longrightarrow$ 消除当前 `invalidate_on_call = true` 在每次子函数调用处清空缓存状态的过度悲观假设；
- 在 Board Profile `[[memory]]` 中新增 `cacheable = bool`、`write_policy` 与 `mmio = bool`，确保外设寄存器访问不污染 D-Cache 抽象状态并严格计入总线等待周期。

### M2.3 健全顺序流水线抽象域（新增 `crates/cfgtime/src/pipeline_ai.rs`）

- 将当前 `statistical` 级别的单轨迹顺序流水线升级为**区间/集合化抽象流水线状态域**：当指令命中/缺失不确定时，追踪流水线资源占用区间包络（对经验证满足无时序反常单调性的顺序 RISC-V / AArch64 核直接合并状态上/下包络；对潜在反常资源分裂有限状态集），使开启 `[pipeline]` 的顺序嵌入式核能够获得 `determinism = bounded` 并通过 `--require-safe` 认证门禁。

### M2.4 抢占缓存足迹（ECB/UCB -> CRPD）与多核总线干扰（新增 `crates/cfgtime/src/crpd.rs`, 升级 `multicore.rs`）

- 从缓存 May/Must 域提取每个任务与 ISR 的 **驱逐缓存块集（ECB）** 与程序点 **有用缓存块集（UCB）**，计算系统最大或任务级的抢占缓存重填周期，换算为目标时间单位后直接作为 **`ptpn analyze --recovery-cost <delta>`**（以及后续扩展的任务对级恢复开销）传入 `PrioritizedTPN`！
- 在 `[multicore]` 中补充 `tdma` / `round-robin` / `fixed-priority` 共享总线仲裁等待上界，保证送入 `ptpn` 的单核段执行时间区间已健全包含跨核访存争用最坏延迟。

---

## 5. 第三阶段（Phase 3）：`CFGTime <-> PrioritizedTPN` TDG 认证桥接与语义映射

本阶段打通 `CFGTime` 与 `PrioritizedTPN` (`E:\local-repos\PrioritizedTPN`) 的双向数据链路（新增 `crates/cfgtime/src/tdg_export.rs` 与 `crates/cfgtime/src/tdg_populate.rs`）。

### M3.1 时间单位向外健全量化与溯源签发（Outward-Rounded Time Quantization & Provenance）

`PrioritizedTPN` 的 `TimeSegment` 采用整数时间单位（`int min, max`，例如纳秒 `ns`、微秒 `us` 或硬件时钟节拍 `ticks`）。`CFGTime` 在将周期区间 $[C_{\min}, C_{\max}]$ 与主频 $f_{\text{core}}$ 转换为 TDG 整数时间单位 $\Delta t$ 时，必须严格执行**向外健全舍入（Outward Sound Rounding）**：

$$\text{seg.min} = \left\lfloor \frac{C_{\min} \cdot S_{\text{unit}}}{f_{\text{core}}} \right\rfloor, \qquad \text{seg.max} = \left\lceil \frac{C_{\max} \cdot S_{\text{unit}}}{f_{\text{core}}} \right\rceil$$

并按 `--require-safe` 判定结果自动填充 `PrioritizedTPN` 原生 `WcetProvenance` 字段：
- 当该任务的全部 `2k + 1` 段均满足 `bounded` + 完整指令/访存覆盖时：
  - `"wcet_kind": "certified"`（直接通过 `ptpn` `all_wcet_certified` 与 `ptpn allocate --require-certified-wcet` 校验！）
  - `"wcet_method": "cfgtime-ipet"`
  - `"wcet_artifact": "<elf-name>#<fn-id>@sha256:<profile+elf-hash>"`
- 当存在 `partial`（如未配置外部流事实或统计型模型）时：
  - 降级标记为 `"wcet_kind": "model"` 或 `"estimated"`，绝不伪造 `"certified"` 标签（若任务为 `unbounded` 则保持 `"pending"` 并阻断认证，与 `ptpn` `E-VAL-015` 语义严格一致）。

### M3.2 Rust `#![no_std]` 并发模型向 `PrioritizedTPN` TDG JSON 的标准映射规范

| Rust `#![no_std]` 结构（`CFGTime` 识别） | `PrioritizedTPN` TDG JSON 映射表示 | 触发的 `ptpn` 底层 P-TPN 语义 |
|---|---|---|
| 普通抢占式任务 / RTIC 软件任务 | `nodes[]`: `{"type": "task", "core": c, "priority": p, "deadline": D, "preemptible": true, "time": [...]}` | $\mathcal{L}_{\min}$ 零开销降级（无锁单段 = 1 库所 + 1 变迁，$T_S$ 秒表冻结/恢复） |
| 硬件 ISR（`.trap` / `.vectors`）与 RTIC 硬件任务 | 高优先级 `task` 节点 + `configuration.sporadic` / `periodic`（`period` = 最小到达间隔，`jitter`） | 独立周期/偶发发生器变迁 `core = -1`，抢占同核低优先级 $T_S$ 变迁 |
| `critical-section` / 硬件关中断临界区 | 任务时间段切片 `[min_cs, max_cs, false]`（段级 `preemptible = false`） | **双极 $T_{NS}$ 核锁定定律**：执行完该临界区前阻塞同核一切高优先级任务与 ISR 抢占 |
| `spin::Mutex` 跨核自旋锁 | `configuration.resources`: `{"id": "spin_x", "kind": "spin"}` + 任务 `"locks": ["spin_x"]` 及 `2k+1` 段 `time` | **SpinLock Busy-Occupancy**：等待期间占用本地核槽，精确统计 `spin_wait` 且无 Zeno 环 |
| `embassy_sync` / RTIC 共享锁资源 | `configuration.resources`: `{"id": "mutex_x", "kind": "mutex"}` + `policy: "srp" \| "pcp" \| "pip"` | `ext_schedulers/pip_pcp_srp` 动态优先级天花板/继承与 `lock_wait` 认证 |
| Embassy 同执行器协作式异步状态步 | 每个 `.await` 步映射为子任务节点；单层协作核配置 `core_policies: {"0": "fifo"}` 或同执行器共享段级 `preemptible: false`；`InterruptExecutor` 绑定更高优先级层级（或双层互斥锁建模同级非抢占 + 跨级可抢占） | 精确复现同 `Executor` 内 run-to-`.await` FIFO 协作阻塞 + `InterruptExecutor`/ISR 跨级抢占 |
| `Spawner::spawn` / `Signal` / 多路并发唤醒 | `edges[]` 默认 `Precedence`（AND 广播）或显式 `{"type": "fork"}` / `{"type": "join"}`（`"join_policy": "and"`） | 直接后置多弧广播 / 合取汇合 `entry_places` |
| 条件唤醒（`match` / `select` 分支唤醒） | `edges[]`: `{"source": u, "target": v, "kind": "branch"}` | 共享互斥选择库所（XOR 分支语义） |
| `embassy_time::Timer::after(d)` | `edges[]`: `{"source": step_a, "target": step_b, "label": "[d_min, d_max]"}` | 延迟桥接变迁 `core = -1, SI = [d_min, d_max]` |
| 端到端实时控制链路（如 `IRQ -> sensor -> ctrl`） | `configuration.chains`: `[{"id": "...", "tasks": [...], "deadline": D_e2e}]` | `EndToEndChain` 跨任务窗口 SCG-LP 端到端延迟认证 |

### M3.3 两种核心工作流命令设计

1. **设计骨架回填模式（Design-to-Binary Back-Annotation，`--populate-tdg`）**：
   ```sh
   # 架构师先用 ptpn check 验证带 "wcet_kind": "pending" 的架构图，再由 cfgtime 从 ELF 自动填入 2k+1 段实证区间
   cfgtime firmware.elf --board-profile board.toml --path-analysis ipet --require-safe \
     --populate-tdg design/system-pending.tdg.json \
     --time-unit ns \
     --output build/system-certified.tdg.json
   ```
2. **全自动二进制提取模式（Direct ELF-to-TDG Synthesis，`--view tdg`）**：
   ```sh
   # 直接从 ELF 执行根、锁切片、Embassy/RTIC 并发注解与 Board Profile [system] 生成完整 TDG JSON
   cfgtime firmware.elf --board-profile board.toml --path-analysis ipet \
     --view tdg --time-unit us --output build/firmware.tdg.json
   ```

---

## 6. 第四阶段（Phase 4）：基于 `PrioritizedTPN` 的联合验证、源码级归因与调度规划闭环

在打通 TDG JSON 契约后，构建跨 `CFGTime` 与 `PrioritizedTPN` 的一键式验证、源码级性能瓶颈归因与调度参数规划层（新增 `crates/cfgtime/src/ptpn_bridge.rs` 与 `PrioritizedTPN` 侧轻量协同增强）。

### M4.1 跨进程联合验证与源码级反例归因（`cfgtime verify-system`）

- **零编译耦合调用**：`CFGTime` 通过 `--ptpn-bin <path/to/ptpn>`（或环境变量 `PTPN_BIN`）以子进程调用 `ptpn check`、`ptpn analyze --export-metrics ... --diagnostics json` 与 `ptpn allocate`，保持 Rust 与 C++20 各自独立极速构建；
- **源码级 `WitnessDecomposition` 反向映射**：
  读取 `ptpn` 产出的 `metrics.json`（含 `wcrt`, `wcrt_lb`, `bcrt`, `worst_case_path`, `WitnessDecomposition`, `SuspensionEpisodeWitness`, `R-ANA-001/002/003`）：
  - 将 `worst_case_path` 中的变迁序列（如 `sensor_cs1_exec`、`fusion_spin_wait`、`poll_step_2_exec`）通过 `CFGTime` 保留的二进制符号、DWARF 行号与 `inline_frames` **直接还原为具体的 Rust 函数名、`file.rs:line` 源码位置、锁变量名与 `.await` 挂起点**！
  - 在 `cfgtime --format text` 与 Mermaid 甘特时间轴中直观打印：某任务超截止期（`R-ANA-002`）究竟有多少纳秒消耗在自身指令执行（`service_time`）、被哪个 ISR/高优任务抢占了多少次（`interruption_time` + `recovery_time`）、在哪把跨核 `spin::Mutex` 上忙等了多久（`spin_wait`）、或被哪段同核 `critical_section` / 协作轮询步阻塞了多久（`initial_queue` / `lock_wait`）。

### M4.2 多核分配、优先级综合与 Embassy 执行器分层规划（`cfgtime plan-system` + `ptpn` 协同扩展）

1. **直接复用并联动 `ptpn allocate` 多核 Pareto 规划**：
   - `CFGTime` 为每个任务填好 `certified` 的 `[BCET, WCET]` 与候选核域 `allowed_cores` 后，直接调用 `ptpn allocate --objective {max-wcrt, max-utilization, max-load} --require-certified-wcet`，输出 Pareto 最优且保证无死锁、无截止期违背的任务到核绑定方案，并可一键回写生成优化后的 Board Profile / RTIC 核映射建议。
2. **Embassy 执行器分层与 `yield_now().await` 切分规划顾问**：
   - 当 `ptpn` 的 `WitnessDecomposition` 显示某紧迫任务因同执行器协作队列排队（`initial_queue`）违背 Deadline 时，`CFGTime` 自动定位阻塞它的最长 `poll` 状态步 CFG 路径，定量给出两套可验证修复方案：
     - **架构分层方案**：将该紧迫任务提升至高优先级 `InterruptExecutor`，自动重新生成 TDG JSON 并调 `ptpn analyze` 验证全系统双侧均可调度；
     - **代码切分方案**：计算该长 `poll` 步允许的最大非抢占周期预算 $B_{\max}$，在 CFG 最长路径上指出应当插入 `embassy_futures::yield_now().await` 的循环或函数调用位置。
3. **`PrioritizedTPN` 侧高价值协同微扩展（在 `E:\local-repos\PrioritizedTPN` 演进）**：
   - **细粒度抢占恢复开销支持**：在现有全局标量 `--recovery-cost`（`workflows.cpp` 中 `add_recovery_transition`）基础上，允许 TDG JSON `TaskSpec` 或 `TimeSegment` 携带由 `CFGTime` ECB/UCB 算出的任务级 `"recovery_cost": [min_crpd, max_crpd]`；
   - **优先级与相位偏移自动综合子命令（`ptpn synthesize`）**：与现有 `ptpn allocate`（搜索 `allowed_cores`）互补，集成 Audsley 最优优先级分配（OPA）与周期任务 `offset` 搜索，借助 `StateClassExplorer` + `--stop-on-miss` 快速剪枝，自动求取最优静态优先级与释放相位。

---

## 7. 分阶段里程碑总表与验证基准

| 阶段 / 里程碑 | 归属仓库 | 核心交付物 | Soundness / 认证级别 | 验证与交叉基准 |
|---|---|---|---|---|
| **Phase 1: 二进制 AI 与 Rust `no_std` 分段切片**<br>(`M1.1` – `M1.3`) | `CFGTime` | `PassContext` 调度器；`value_ai.rs` 跨步区间+抽象栈帧+死分支剪枝；`rust_lifting.rs` **`2k+1` 锁临界区 CFG 切片**、Embassy `poll` 状态步拆解、RTIC 提取、`stack_usage.rs` 栈深分析 | `model-dependent` -> `safe-upper-bound` | Rust `no_std` 算法基准集（切片迭代、滤波器、状态机）；验证 D-Cache 栈访问零 `unresolved`、锁分段数严格满足 `2*locks + 1` |
| **Phase 2: 可认证微架构与 `[BCET, WCET]` 双界**<br>(`M2.1` – `M2.4`) | `CFGTime` | `[BCET, WCET]` 双目标 IPET + 可选 `highs` 后端；跨函数 Must/May/Persistence 缓存 AI + PMA 属性；健全顺序流水线抽象域（可过 `--require-safe`）；ECB/UCB CRPD 与多核 TDMA/RR 仲裁 | `safe-upper-bound` (`--require-safe`) | `cfgtime-bench` 对标 OTAWA 参考周期；RISC-V / AArch64 确定性核仿真轨迹周期 100% 落在 `[BCET, WCET]` 闭区间内 |
| **Phase 3: TDG JSON 认证桥接层**<br>(`M3.1` – `M3.3`) | `CFGTime` | `--view tdg`（ELF 直接提取 TDG JSON）与 `--populate-tdg`（回填 `pending` TDG 并签发 `"wcet_kind": "certified"`）；向外健全时间单位量化器 | 契约零损衔接 (`ptpn check` 100% 通过) | 生成的 `certified.tdg.json` 通过 `ptpn check` 零 `E-SYN-*` / `E-VAL-*` 错误，并在 `ptpn allocate --require-certified-wcet` 中识别为 `all_certified: true` |
| **Phase 4: 联合验证、源码归因与调度规划**<br>(`M4.1` – `M4.2`) | `CFGTime` + `PrioritizedTPN` | `cfgtime verify-system` / `plan-system` 子进程协同；`ptpn` `WitnessDecomposition` 反向映射至 Rust 源码行与 `.await` 点；Embassy 执行器分层顾问；`ptpn` 任务级 CRPD 与 OPA 优先级综合扩展 | 全栈认证闭环 (`--require-safe` + `ptpn` `wcrt_exact`) | 在多核 / 混合中断 + Embassy + `spin::Mutex` 真实 Rust `#![no_std]` 固件上端到端跑通 `ELF -> certified.tdg.json -> ptpn analyze & allocate -> 源码级优化闭环` |

---

## 8. 近期开发启动顺序建议（Next Actions）

待准备启动开发时，推荐按**最短闭环路径**推进：

1. **第一步（最快跑通双仓库联调闭环）**：
   在 `CFGTime` 中先实现 **M2.1 双目标 `[BCET, WCET]` IPET** + **M1.3 的单锁/无锁 `2k+1` 分段切片** + **M3.1/M3.3 `--populate-tdg` / `--view tdg` 导出器**。完成后即可拿现有 `examples/rust-concurrency`（RV32 Embassy）和 `examples/aarch64-baremetal-isr` 直接生成 `"wcet_kind": "certified"` 的 TDG JSON，送入本地 `E:\local-repos\PrioritizedTPN` 的 `ptpn analyze` 与 `ptpn allocate` 跑通第一条端到端实证流水线！
2. **第二步（攻克底层静态分析硬核精度）**：
   推进 **M1.2 `value_ai.rs` 二进制值域与栈帧抽象解释** 及 **M2.2/M2.3 跨函数 Must/May 缓存与健全顺序流水线抽象域**，彻底消除栈访存 `unresolved`、自动剪枝 Rust `panic` 死路径并收紧 `[BCET, WCET]` 区间宽度。
3. **第三步（深化异步状态步与源码级规划反馈）**：
   落地 **Embassy `poll` 状态机判别式分步拆解**、**M2.4 ECB/UCB CRPD 提取** 以及 **Phase 4 `WitnessDecomposition` 源码级归因与执行器/优先级自动规划顾问**。
