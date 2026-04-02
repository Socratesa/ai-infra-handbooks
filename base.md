# GPU 特性与 CUDA 基础手册

> 面向 AI infra 初学者，目标不是“背 API”，而是先建立一套能听懂组内讨论的心智模型。你现在听到的 `grid`、`CTA`、`load/store`、`occupancy`、`Tensor Core`、`TMA`，本质上都在围绕同一件事：如何让 GPU 持续、高效地把数据搬到合适的位置，并让大量并行计算单元别闲着。
>
> 文中把“`H 卡`”统一理解为 **Hopper 家族** 的数据中心 GPU（典型如 H100/H200，也常延伸到同代 Hopper 系列产品）。你真正要理解的不是某一块卡的营销名，而是它背后的 **计算能力、内存层级、异步搬运能力、Tensor Core 路径**。

## 0. 先给结论：你现在最该建立的 5 个直觉

1. **GPU 不是“很多核心的 CPU”**。GPU 的目标是高吞吐，不是低延迟单线程。
2. **CUDA 的核心编程模型其实很稳定**。线程、block、grid、shared memory 这些概念很多年没变；变的是每代 GPU 提供了更强的矩阵单元、更快的内存、更复杂的异步搬运和同步机制。
3. **AI 算子的核心矛盾通常不是“有没有算力”，而是“能不能把数据及时喂到算力单元”**。所以 TMA、cp.async、shared memory、L2、HBM、coalescing、bank conflict 这些词会高频出现。
4. **现代 NVIDIA GPU 的演进主线非常清晰**：更多低精度高吞吐计算、更多片上数据复用、更强的异步数据搬运、更强的多 GPU 通信。
5. **如果你能把 GEMM 看懂，很多 AI infra 优化都会豁然开朗**。因为卷积、Attention、MLP、MoE 的很多核心路径最终都在向 GEMM 靠拢，或者复用 GEMM 的设计思想。

---

## 1. GPU 常见术语：先把嘴里这些词对上号

### 1.1 从一张图看 CUDA 执行层级

```mermaid
flowchart TB
    host["Host / CPU"] -->|"launch kernel"| grid["Grid"]

    subgraph exec["GPU 执行层级"]
        grid --> cluster["Cluster（Hopper+，可选）"]
        cluster --> cta["CTA / Thread Block"]
        cta --> warp["Warp = 32 threads"]
        warp --> thread["Thread"]
    end

    cta --> sm["一个 CTA 始终驻留在同一个 SM 上执行"]
```

这张图里最重要的不是名词本身，而是“**协作粒度**”：

- `Thread` 是最小逻辑工作单元。
- `Warp` 是 NVIDIA GPU 最重要的硬件执行粒度，固定为 **32 个线程**。
- `CTA`（Cooperative Thread Array）基本等价于 **thread block**，是共享 shared memory、做 `__syncthreads()` 的协作单元。
- `Grid` 是一次 kernel launch 的全部 block。
- `Cluster` 是 **Hopper 引入**的更高一级协作层级：多个 block 被保证一起调度，并能访问分布式 shared memory。CUDA Programming Guide 里给出的可移植 cluster 大小上限是 **8 个 block**。[1]

### 1.2 你最常听到的基础术语

| 术语 | 一句话定义 | 你在开发里怎么理解 |
| --- | --- | --- |
| `host` | CPU 侧 | 启动 kernel、分配显存、发起拷贝、做控制流 |
| `device` | GPU 侧 | 真正执行并行计算的地方 |
| `kernel` | 在 GPU 上执行的函数 | 一次 kernel launch 会生成很多线程并行执行同一份代码 |
| `thread` | 最小逻辑线程 | 往往处理一个或一小块数据元素 |
| `threadIdx` | 线程在 block 内的索引 | 常用于定位当前线程负责哪个元素 |
| `block` | CUDA 编程模型里的线程块 | block 内线程可共享 shared memory，可同步 |
| `CTA` | Cooperative Thread Array | 基本就是 block 的另一种叫法，底层/PTX/性能讨论里经常这么说 |
| `blockIdx` | 当前 block 在 grid 中的索引 | 配合 `threadIdx` 算全局下标 |
| `grid` | 一个 kernel 启动出来的所有 block | 用于覆盖大规模数据范围 |
| `warp` | 32 个线程组成的执行组 | 分支发散、访存合并、shuffle 等基本都围绕 warp 发生 |
| `warpgroup` | 4 个连续 warp 组成的组（128 线程） | Hopper 上很多高级 Tensor Core 路径会用到，例如 `wgmma` |
| `SM` | Streaming Multiprocessor | GPU 的基本计算单元，负责驻留 CTA、调度 warp、提供 shared memory/L1/register file/Tensor Core |
| `GPC` | GPU Processing Cluster | 更上层硬件结构，Hopper 的 cluster 保证会在同一个 GPC 中协作调度 |
| `register` | 每线程私有、最快的存储 | 最理想的工作数据放这里，但数量非常有限 |
| `shared memory` | 每个 SM 上的片上显存 | 一个 CTA 内线程可共享，速度远快于 HBM |
| `distributed shared memory` | cluster 内多个 CTA 的 shared memory 组成的分布式地址空间 | Hopper 的新玩法，支持跨 CTA 的 shared memory load/store/atomic |
| `local memory` | 名字叫 local，但通常落在片外内存 | 常见于寄存器不够导致的 spill，不要被名字骗了 |
| `global memory` | GPU 全局显存 | 容量大，但延迟高；通常就是 HBM 对外暴露的地址空间 |
| `L2 cache` | 整个 GPU 共享的最后一级缓存 | 所有 SM 都会经过它访问 global memory |
| `HBM` | High Bandwidth Memory | 数据中心 GPU 的主显存，高带宽，但毕竟仍是片外 |
| `load` | 读数据 | 比如从 global/shared 读进寄存器或片上缓冲 |
| `store` | 写数据 | 比如把寄存器结果写回 shared/global |
| `coalescing` | 合并访存 | 一个 warp 的线程访问连续地址时，硬件可合成更少内存事务 |
| `bank conflict` | shared memory bank 冲突 | 一个 warp 同时打到同一 bank 的不同地址，访问会串行化 |
| `occupancy` | 活跃 warp 数占理论最大活跃 warp 数的比例 | 是“能否隐藏延迟”的指标，不是性能本身 |
| `latency hiding` | 用别的 warp 去填补等待时间 | GPU 高吞吐的关键机制 |
| `warp divergence` | 同一 warp 内线程走了不同控制流 | 会让一个 warp 分多趟执行不同分支，降低效率 |
| `throughput` | 单位时间做多少事 | GPU 最看重这个 |
| `latency` | 单次操作需要多久 | GPU 不擅长优化单线程低延迟 |

### 1.3 为什么 `CTA`、`warp`、`SM` 这么重要

因为它们对应了三层完全不同的问题：

- **`warp` 级问题**：分支发散、访存是否合并、warp shuffle、warp-level reduction。
- **`CTA` 级问题**：shared memory 怎么分块、`__syncthreads()` 怎么放、一个 block 要多大。
- **`SM` 级问题**：一个 SM 能同时驻留多少 CTA、寄存器和 shared memory 会不会把 occupancy 压低、Tensor Core 是否吃满。

一句话记忆：

- **warp 是硬件执行粒度**
- **CTA 是程序协作粒度**
- **SM 是硬件资源承载粒度**

### 1.4 `load` / `store` 到底是什么

这两个词你会反复听到，必须彻底搞清楚。

- `load`：从某个存储层级把数据读出来。
- `store`：把数据写回某个存储层级。

在 GPU kernel 里，最朴素的执行模型其实就是：

1. `load` 输入数据
2. 做算术
3. `store` 输出数据

麻烦在于：**load/store 往往比算术更贵**。

举例：

- 从 `register` 读写，最便宜。
- 从 `shared memory` 读写，也很快，但要注意 bank conflict。
- 从 `global memory / HBM` 读写，最贵，延迟高。

所以很多优化表面上在“写更复杂的 kernel”，本质上是在做三件事：

1. **减少不必要的 global load/store**
2. **让 global load/store 更规整、更合并**
3. **把会重复使用的数据尽量提早搬到 shared memory / registers**

### 1.5 CUDA 代码里这几个索引到底是什么

最经典的一行：

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

它的含义非常直接：

- `threadIdx.x`：你在当前 block 里的第几个线程
- `blockDim.x`：当前 block 一共有多少线程
- `blockIdx.x`：当前是第几个 block

于是：

- `blockIdx.x * blockDim.x` 给出这个 block 覆盖的数据起点
- 再加上 `threadIdx.x` 就得到当前线程处理的全局元素下标

如果数据比启动的线程更多，常见写法是 **grid-stride loop**：

```cpp
for (int i = idx; i < n; i += blockDim.x * gridDim.x) {
  // 当前线程反复处理间隔为整个 grid 宽度的数据
}
```

这套写法非常常见，必须熟。

### 1.6 内存层级：为什么大家总在讨论 shared memory、L2、HBM

```mermaid
flowchart LR
    gmem["HBM / Global Memory<br/>容量大，延迟高"] --> l2["L2 Cache<br/>全芯片共享"]
    l2 --> smem["Shared Memory / L1<br/>每个 SM 本地"]
    smem --> reg["Registers<br/>每线程私有，最快"]
```

理解 GPU 性能时，你要始终问自己：

- 数据现在在哪一层？
- 我是不是反复从更慢的一层拿同一份数据？
- 有没有可能先搬到更快的一层再复用？

这就是为什么 shared memory 对 GPU 编程如此核心：

- 它不像 CPU cache 那样完全由硬件自动管理；
- 你可以显式决定哪些 tile 先搬进去；
- 只要有足够的数据复用，它就能显著减少对 HBM 的访问。

### 1.7 性能相关的常见术语

| 术语 | 含义 | 为什么重要 |
| --- | --- | --- |
| `memory-bound` | 性能被内存带宽/访存延迟卡住 | 算得不慢，但喂不饱算力单元 |
| `compute-bound` | 性能被 ALU/Tensor Core 算力卡住 | 说明数据供应已经不错，瓶颈在算 |
| `arithmetic intensity` | FLOPs / bytes moved | 判断更偏算力瓶颈还是带宽瓶颈的核心指标 |
| `eligible warp` | 当前已准备好可被调度执行的 warp | 少了说明在等数据/等同步/等资源 |
| `stall` | warp 因某种原因停顿 | Nsight Compute 里会大量看到 |
| `register pressure` | 寄存器需求太高 | 可能导致 occupancy 下降，甚至 spill 到 local memory |
| `issue efficiency` | 调度器每周期发出指令的效率 | 反映 SM 是否持续有活干 |
| `utilization` | 单元实际忙碌程度 | 比 occupancy 更接近“有没有吃满硬件” |

**特别重要：occupancy 不是越高越好。**

NVIDIA 官方 Best Practices Guide 明确说过，高 occupancy 不总是意味着更高性能；它只是帮助隐藏延迟的一种手段。高性能 GEMM 往往愿意牺牲 occupancy，换更多 shared memory 和 registers，来换取更高的 Tensor Core 持续吞吐。[3]

### 1.8 AI infra 里经常会冒出来的“专用词”

| 术语 | 大意 | 什么时候会听到 |
| --- | --- | --- |
| `Tensor Core` | 专门做矩阵乘加的硬件单元 | GEMM、Attention、Conv、MoE 几乎都绕不开 |
| `MMA` | Matrix Multiply-Accumulate | 张量核底层最核心的操作 |
| `WMMA` | warp 级 MMA 编程接口 | Volta 时代开始常见 |
| `WGMMA` | warpgroup 级异步 MMA | Hopper 时代更高吞吐的张量核路径 |
| `ldmatrix` | 从 shared memory 取出适合矩阵单元消费的 tile | Tensor Core kernel 里很常见 |
| `cp.async` | Ampere 引入的异步 global->shared copy | 用来做多 stage pipeline |
| `TMA` | Hopper 的 Tensor Memory Accelerator | 做更大的 1D-5D tensor 异步 copy，减轻线程负担 |
| `barrier` / `mbarrier` | 异步 producer-consumer 同步机制 | `cp.async`、TMA、WGMMA 配套使用 |
| `tile` | 一个小块数据 | 高性能 kernel 里所有事情几乎都按 tile 来组织 |
| `double buffering` / `multi-stage` | 一边算当前 tile，一边预取下一个 tile | 用来重叠搬运和计算 |
| `mainloop` | GEMM/Attention 主循环 | 每一轮通常就是“搬一个 tile，算一个 tile” |
| `epilogue` | 主计算后的收尾阶段 | 比如加 bias、scale、激活、量化、写回 |
| `fusion` | 把多个小算子合成一个 kernel | 为的是少一次读写 global memory |
| `persistent kernel` | 让 kernel 长时间驻留，减少启动/调度开销 | 推理和通信重叠里经常见 |

### 1.9 一句话理解 TMA

如果你现在只想先抓住一个最核心的理解：

> **TMA 本质上是把“很多线程自己算地址、自己循环搬 tile”的工作，交给 Hopper 的专用硬件去做。**

这会带来几个非常实际的好处：

1. 更少线程参与搬运，更多线程可以拿去算。
2. 更少寄存器浪费在地址计算和中间搬运上。
3. 更适合 1D-5D tensor 的规则访问。
4. 更容易做 producer-consumer 式的异步 pipeline。

这也是为什么你在 H 卡讨论里会经常听到 TMA。

### 1.10 组里说话速查

| 常见说法 | 实际含义 |
| --- | --- |
| “这个 kernel 走不走 TC” | 有没有真正落到 Tensor Core 路径 |
| “这个 block 配置 occupancy 太低” | 寄存器/shared memory/线程数限制了活跃 warp 数 |
| “这里被带宽卡住了” | 算子算得不差，但 HBM/L2/shared 的数据供给跟不上 |
| “这个 path 是 `sm_90a`” | 专门为 Hopper 某些 specialized feature 编译的路径 |
| “这个 op 开了 TMA” | global/shared 的 tile 搬运由 Hopper TMA 单元承担 |
| “这个 kernel 多 stage pipeline” | 在重叠 copy 和 compute，而不是串行做 |
| “shared 打爆了” | shared memory 用量太大，影响 occupancy 或无法放下想要的 tile |

本节参考：[1][2][3]

---

## 2. NVIDIA GPU 演进架构：聚焦 AI infra 的主线

### 2.1 先看总图：这些年到底在演进什么

```mermaid
flowchart LR
    p["Pascal<br/>HBM2 + NVLink"] --> v["Volta<br/>Tensor Core"]
    v --> a["Ampere<br/>TF32/BF16 + cp.async + MIG"]
    a --> h["Hopper<br/>FP8 + TMA + Cluster + Transformer Engine"]
    h --> b["Blackwell<br/>FP4/NVFP4 + 更强 scale-up / scale-out"]
```

如果只用一句话概括 NVIDIA 面向 AI infra 的演进方向：

> **让“矩阵计算”更快、让“数据搬运”更聪明、让“多 GPU 协同”更大规模。**

### 2.2 为什么从 AI infra 视角可以把重点放在 Pascal 之后

更早期的 Fermi、Kepler、Maxwell 当然也很重要，它们奠定了 CUDA/GPGPU 基础。但如果你的目标是听懂今天组里围绕训练、推理、LLM、Attention、GEMM、TMA 的讨论，真正需要重点掌握的是：

- **Pascal**：把大带宽显存和更强互联带进数据中心 GPU
- **Volta**：把 Tensor Core 带进 AI 主战场
- **Ampere**：把 Tensor Core 从“专用加速器”推进成更通用、更好喂的主力路径
- **Hopper**：把异步搬运、cluster 协作和 Transformer 时代的低精度路径做成一整套系统
- **Blackwell**：进一步围绕大模型训练/推理的能效、精度、规模化做系统级优化

### 2.3 每一代在解决什么问题

| 代际 | 代表产品 | Compute Capability | 核心问题 | 关键答案 | 对算子/内核开发者意味着什么 |
| --- | --- | --- | --- | --- | --- |
| Pascal | P100 | 6.0 | 片外带宽和多 GPU 互联不够 | HBM2、NVLink、改进 Unified Memory | 大模型和更大 batch 终于更像“能跑的工程问题” |
| Volta | V100 | 7.0 | 传统 CUDA Core 做矩阵乘太慢 | 首代 Tensor Core、混合精度 | GEMM/Conv 的世界观变了，矩阵乘开始有专门硬件 |
| Turing | T4 等 | 7.5 | 推理和低精度吞吐需求增强 | 更成熟的低精度推理路径 | 更偏推理，不是本文主线 |
| Ampere | A100 | 8.0 | Tensor Core 更强了，但喂数和易用性仍是瓶颈 | TF32、BF16、2:4 sparsity、`cp.async`、异步 barrier、MIG | 训练更容易迁移到 Tensor Core；kernel 开始重视异步预取和流水线 |
| Hopper | H100/H200/GH200 | 9.0 | Transformer/LLM 规模继续暴涨，Tensor Core 更难喂饱 | FP8、Transformer Engine、TMA、thread block cluster、distributed shared memory、HBM3、更大 L2 | H 卡时代的内核设计不再只是“block + shared memory”，而是“异步搬运 + warp specialization + cluster 协作” |
| Blackwell（数据中心） | B200/GB200/GB300 | 10.0/10.3 | 更大模型、更低延迟推理、更高能效 | 第二代 Transformer Engine、FP4/NVFP4、双 die 超芯片、更强 NVLink 系统能力 | 内核和系统共同优化更重要，精度格式、scale-up、scale-out 更绑定 |

### 2.4 Pascal：先把“喂数据”和“连起来”这件事做大

AI infra 视角下，Pascal 的历史意义主要有三个：

1. **HBM2**：显存带宽大幅提升。
2. **NVLink**：GPU 和 GPU/CPU 之间的通信能力增强。
3. **更成熟的统一内存与系统级可编程性**：开发体验更像一个可扩展的加速平台，而不只是“图形卡”。

为什么这重要？

- 因为深度学习刚开始大规模起飞时，最大的现实问题之一就是：**模型越来越大，数据越来越多，显存/带宽/互联都不够用。**
- Pascal 解决的是“**先把数据中心 GPU 平台打厚**”的问题。[6]

### 2.5 Volta：Tensor Core 把 AI 算力结构改写了

Volta 真正把 NVIDIA GPU 从“通用并行计算器”推进成“深度学习主力算力平台”。

关键变化：

1. **Tensor Core 首次正式进入数据中心 GPU**
2. 用更适合神经网络的 **矩阵乘加单元** 代替大量标量/向量 FMA
3. 混合精度（如 FP16 输入、FP32 累加）成为主流路线

为什么这是一场范式变化？

- 深度学习里最核心的算子，本质上大量都是矩阵乘或者能转成矩阵乘。
- 以前用普通 CUDA Core 做 GEMM，就像拿普通工人一砖一瓦垒楼。
- Tensor Core 则是专门造了一套“矩阵施工机械”。

所以从 Volta 开始：

- `GEMM` 不是“普通算子”，而是最重要的硬件目标。
- `Tensor Core path` 成为性能优化的核心话题。
- `WMMA`、`mma`、`tile`、`fragment` 这些词开始变得重要。[7]

### 2.6 Ampere：让 Tensor Core 更通用，也让搬运更异步

Ampere 对 AI infra 的意义，不只是“更快”，而是“**更容易真正跑出快**”。

关键点：

1. **TF32**：很多原先写 FP32 的训练 workload，可以更容易吃到 Tensor Core 吞吐。
2. **BF16**：进一步成为训练友好的主流精度。
3. **2:4 结构化稀疏**：让特定稀疏模式也能走硬件加速。
4. **`cp.async` + 硬件加速 barrier**：开始系统性支持 global->shared 异步搬运与计算重叠。
5. **MIG**：把一张大卡切成多个实例，更适合云与多租户 infra。

从 kernel 设计角度看，Ampere 一个特别关键的点是：

> **内核开始从“先搬后算”走向“边搬边算”的显式 pipeline。**

以前你可能是：

1. 从 global load 到 register
2. 写到 shared
3. `__syncthreads()`
4. 再读 shared 去算

Ampere 的 `cp.async` 则开始让你能更自然地把“搬运下一块数据”和“计算当前块数据”重叠起来。[8][9]

### 2.7 Hopper：为什么 H 卡时代大家会反复提 TMA、cluster、FP8

Hopper 是你现在最该重点理解的一代。

NVIDIA 官方对 Hopper 的一个核心表述是：它把 GPU 推到了一个更强的 **异步执行** 模式。对 AI infra 来说，Hopper 的价值至少包括：

1. **FP8 + Transformer Engine**
2. **TMA**
3. **thread block cluster**
4. **distributed shared memory**
5. **更大的 shared memory / L2 / HBM3**
6. **更强的 NVLink / 多 GPU 扩展能力**

#### 2.7.1 为什么 FP8 很重要

Transformer/LLM 时代，模型规模和数据流量都极大。低精度的意义不只是“算更快”，更是：

- 参数更省空间
- 激活更省带宽
- cache 更有效
- 吞吐/功耗比更高

Hopper 的 Transformer Engine 就是在“**精度足够可用**”和“**硬件吞吐最大化**”之间找更好的工程平衡。[10]

#### 2.7.2 为什么 TMA 很重要

Ampere 虽然已经有 async copy，但本质上还是线程自己参与很多搬运细节。

Hopper 的 TMA 更进一步：

- 支持 **1D 到 5D tensor** 的 global/shared 之间异步搬运
- 也支持 cluster 内不同 SM 的 shared memory 之间搬运
- 写回 global 时还能做一些 reduction
- 用更少线程发起、更少寄存器参与地址计算

这对于高性能 GEMM/Attention 非常关键，因为它把大量“**搬 tile 的杂务**”从普通 CUDA 线程身上拿掉了。[11]

#### 2.7.3 为什么 cluster 很重要

以前 block 基本就是 shared memory 协作的上限。

Hopper 之后：

- 多个 block 可以组成 **cluster**
- 它们被保证并发调度在同一 GPC 内
- 彼此能访问 distributed shared memory
- 可移植 cluster 大小上限是 **8 个 block**

这意味着很多原来“一个 block 放不下”的局部工作集，现在可以在多个 block 间更自然地协作完成。[1][11]

#### 2.7.4 为什么这对 AI infra 是一整代思维变化

Hopper 的重点不再只是“单个算术单元更强”，而是：

1. 让 Tensor Core 更强
2. 让供数链路更强
3. 让同步/异步模型更适合 producer-consumer pipeline
4. 让多个 CTA 可以围绕一个更大的 tile 协作

所以你在 H 卡上听到的很多优化讨论，已经不是简单的：

- “block 设多大”
- “shared memory 开多少”

而会变成：

- “是不是 TMA path”
- “copy warp 和 compute warp 怎么分工”
- “cluster 要不要开”
- “DSM 能不能省一次 global round-trip”
- “这个 WGMMA/Tensor Core path 有没有真正被喂满”

### 2.8 Blackwell：为什么下一代又继续在低精度、互联和系统规模上发力

Blackwell 的设计目标非常明显：**面向更大规模训练与更低延迟推理的 AI factory**。

从公开资料看，Blackwell 强化的点包括：

1. **第二代 Transformer Engine**
2. **FP4 / NVFP4 等更激进的低精度路径**
3. **双 reticle-limited die 通过 10 TB/s 片间互联组成统一 GPU**
4. **更强的 scale-up / scale-out NVLink 系统能力**

这里的信号很清楚：

- AI infra 的瓶颈已经不是单卡 FLOPs 这么简单；
- 而是 **单卡容量、低精度表示、跨卡互联、系统级吞吐、推理时延** 一起成为问题。[13]

### 2.9 精度格式的演进，本质上也是架构演进

| 时代 | 典型关注精度 | 背后的工程目的 |
| --- | --- | --- |
| Pascal | FP32/FP16 | 先提升带宽利用和基础吞吐 |
| Volta | FP16 + FP32 accumulate | 为训练引入实用混合精度 |
| Ampere | TF32、BF16、FP16 | 降低 Tensor Core 使用门槛，让更多训练直接受益 |
| Hopper | FP8 | 面向 Transformer/LLM 的更高吞吐与更低数据流量 |
| Blackwell | FP4 / NVFP4、块级缩放 | 继续压低存储和带宽成本，提高推理/训练能效 |

本节参考：[4][5][6][7][8][10][11][13]

---

## 3. CUDA 基础：哪些是必须会的，哪些是 H 卡时代新增的

### 3.1 你的理解是对的，但要更精确

你说“CUDA 是随着卡的更新也在更新的”，这个理解 **方向对，但要说得更准确**：

1. **CUDA 的核心编程模型没怎么变**：
   - kernel
   - thread/block/grid
   - shared/global/register
   - host/device

2. **随着 GPU 更新，变得最明显的是这些东西**：
   - compute capability
   - 指令集与硬件能力（Tensor Core、`cp.async`、TMA、cluster 等）
   - 编译目标（`sm_80`、`sm_90a`、`sm_100f` 等）
   - 数学库和框架能调用的新特性
   - 性能工具与调优方法

所以最正确的说法是：

> **CUDA 的“基础语法和模型”相对稳定，但 CUDA 工具链、库、编译目标和可利用的硬件特性，会随着 GPU 架构持续演进。**

### 3.2 CUDA 到底是什么

不要把 CUDA 只理解成一门语言。CUDA 至少包括：

1. **编程模型**：thread/block/grid、memory hierarchy、streams 等。
2. **语言扩展**：`__global__`、`__device__`、`__shared__` 等。
3. **编译工具链**：`nvcc`、`ptxas`、JIT。
4. **运行时/驱动**：CUDA Runtime API、CUDA Driver API。
5. **库**：cuBLAS、cuDNN、NCCL、CUTLASS 等。
6. **工具**：Nsight Systems、Nsight Compute、Compute Sanitizer。

### 3.3 从源码到 GPU 执行，中间发生了什么

```mermaid
flowchart LR
    src["CUDA C++ / 库调用"] --> nvcc["nvcc / ptxas"]
    nvcc --> cubin["cubin<br/>例如 sm_90"]
    nvcc --> ptx["PTX<br/>例如 compute_90"]
    cubin --> driver["NVIDIA Driver"]
    ptx --> driver
    driver --> jit["必要时 JIT 编译"]
    jit --> gpu["GPU 执行"]
    driver --> gpu
```

这里你必须会三个词：

#### 3.3.1 `PTX`

- NVIDIA 的虚拟 ISA
- 不是最终硬件指令
- 更像一个“中间表示”
- 方便前向兼容和 JIT

#### 3.3.2 `cubin`

- 针对某个 compute capability 编好的二进制 GPU 代码
- 例如 `sm_80`、`sm_90`

#### 3.3.3 `JIT`

- Driver 在运行时把 PTX 编成当前 GPU 能跑的实际代码
- 这就是 CUDA 前向兼容能力的关键之一

### 3.4 Compute Capability：为什么它是理解“这张卡能干什么”的关键

NVIDIA 官方把 GPU 的硬件能力抽象成 **Compute Capability（CC）**。

例如：

- `P100`：6.0
- `V100`：7.0
- `A100`：8.0
- `H100/H200/GH200`：9.0
- `B200/GB200`：10.0
- `GB300/B300`：10.3

它本质上定义了：

- 这张 GPU 有哪些硬件特性
- 支持哪些指令
- 编译器能不能针对它生成特定路径

所以当你听到：

- `sm_80`
- `sm_90`
- `sm_90a`
- `sm_100f`

不要慌，它们说的都是“**这份代码想针对哪类 GPU 特性编译**”。

### 3.5 `sm_90`、`sm_90a`、`sm_100f` 到底是什么

这是 H 卡和新卡开发里非常容易混淆的一块。

| 目标 | 直觉理解 | 兼容性特点 |
| --- | --- | --- |
| `sm_90` | Hopper 的常规目标 | 属于正常的 cubin 目标，兼容规则沿用传统同 major、同或更高 minor |
| `compute_90` | Hopper 的 PTX 目标 | 依赖运行时 JIT，可用于前向兼容 |
| `sm_90a` / `compute_90a` | Hopper 的 architecture-specific 目标 | 只能在 **CC 9.0** 设备上运行，不做未来架构前向兼容保证 |
| `sm_100f` / `compute_100f` | Blackwell 的 family-specific 目标 | 面向同一 family 的 10.x 设备 |

NVIDIA 在 2025-05-01 介绍 CUDA 12.9 时明确区分了三类 feature set：

1. **Baseline**：传统那类基础特性
2. **Architecture-specific**：从 Hopper 开始引入的一小部分 specialized 特性
3. **Family-specific**：Blackwell 开始引入，在同 family 内保证存在的特性

这件事对你最大的现实意义是：

> **越“吃架构专用特性”的代码，往往越强，但可移植性越差。**

但要避免另一个误区：

> **不是所有 Hopper kernel 都必须编到 `90a`。**

很多代码只需要 `sm_90` 就够了；只有当你真的使用到那部分 architecture-specific specialized feature 时，`90a` 才有必要。

这也是为什么很多高性能内核都有不同的 code path：

- 通用 path
- Ampere path
- Hopper path
- Hopper specialized path
- Blackwell family path

### 3.6 截至 2026-04-01，CUDA 的更新节奏可以这样理解

几个具体时间点，能帮助你建立时代感：

- **从 CUDA 11 开始**，Toolkit 各组件独立版本化，不再严格完全绑定一个单一整体版本。[14]
- **2025-01-31**，NVIDIA 公开介绍 **CUDA 12.8** 对 Blackwell 的支持。[14]
- **2025-05-01**，NVIDIA 公开介绍 **CUDA 12.9** 的 family-specific 特性与 `f` 后缀目标。[15]
- **2026-03-09**，NVIDIA 公开介绍 **CUDA 13.2** 的一批新特性，包括更完整的 tile 支持等。[17]

所以如果你问“CUDA 是不是随着卡在更新”，答案就是：

- **是**
- 但更新的重点不只是“API 多了几个函数”
- 更重要的是“编译目标、库支持、数值格式、异步执行模型、工具链支持”在跟着架构一起进化

### 3.7 初学者必须掌握的 CUDA 基础

下面这些，我建议你当成“必须会”。

#### 3.7.1 Kernel 基本写法

```cpp
__global__ void saxpy(int n, float a, const float* x, float* y) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  for (int i = idx; i < n; i += stride) {
    y[i] = a * x[i] + y[i];
  }
}
```

你至少要看懂：

- `__global__`：这是一个从 host 发起、在 device 上执行的 kernel
- `blockIdx.x / blockDim.x / threadIdx.x`：怎么定位线程负责的数据
- `grid-stride loop`：为什么线程数不需要和数据量严格一一对应

#### 3.7.2 Kernel launch 语法

```cpp
saxpy<<<grid, block, shared_mem_bytes, stream>>>(n, a, x, y);
```

四个位置分别是：

1. `grid`：多少个 block
2. `block`：每个 block 多少线程
3. `shared_mem_bytes`：动态 shared memory 大小
4. `stream`：放进哪个 stream 执行

最常见的简化形式是：

```cpp
saxpy<<<grid, block>>>(...);
```

#### 3.7.3 内存分配与拷贝

最基础的你要知道：

- `cudaMalloc`
- `cudaFree`
- `cudaMemcpy`
- `cudaMemcpyAsync`

更重要的是要知道：

- `cudaMemcpyAsync` 只有在配合合适的 stream、pinned memory 等条件时，才真正有机会和计算重叠。

#### 3.7.4 同步

基础同步点：

- `cudaDeviceSynchronize()`：等整张 GPU 上之前的工作完成
- `cudaStreamSynchronize(stream)`：等某个 stream 完成
- `__syncthreads()`：block 内同步
- `__syncwarp()`：warp 内同步/重收敛

进阶同步点：

- `cuda::barrier`
- `cuda::pipeline`
- `mbarrier`

这些在 Ampere/Hopper 的 async copy/TMA 场景里非常重要。

#### 3.7.5 Streams 和 Events

必须建立这两个概念：

- **stream**：一条有序工作队列，同一 stream 内操作按顺序执行，不同 stream 之间可并发
- **event**：时间戳和同步点

如果你做训练/推理 infra，不懂 stream，就很难真正理解：

- H2D / D2H copy 和 kernel 重叠
- 多个 kernel 的流水线
- 通信和计算重叠

#### 3.7.6 错误检查

很多 CUDA 新手花大量时间在“结果不对/没报错/偶发崩溃”上。

必须养成习惯：

- 每次 API 调用检查返回值
- kernel launch 后至少在调试阶段做 `cudaGetLastError()`
- 用 `compute-sanitizer` 抓越界和 race

#### 3.7.7 Profiling 工具

你至少要知道三样东西：

- `nvidia-smi`：看卡、显存、功耗、进程
- `nsys`（Nsight Systems）：看系统级时间线，谁在等谁
- `ncu`（Nsight Compute）：看单个 kernel 的细粒度性能瓶颈

一个非常实用的分工是：

- `nsys`：先看大图，确定是不是 launch/通信/框架调度问题
- `ncu`：再看某个热点 kernel 为什么没跑满

### 3.8 H 卡时代必须知道，但可以先不手写的高级概念

这部分你不一定第一天就手写，但必须知道它们在干嘛。

#### 3.8.1 `cp.async`

Ampere 引入的异步 global->shared copy 能力。

重点不是语法，而是思想：

- copy 不再一定阻塞计算
- 可以把搬运和计算流水起来
- 可以减少中间寄存器参与

#### 3.8.2 TMA

Hopper 进一步把异步 copy 做成更强的 tensor 级搬运引擎。

你必须知道它：

- 适合规则 tile 搬运
- 能降低地址计算和搬运线程负担
- 是 Hopper 高性能 kernel 的高频关键字

#### 3.8.3 Thread Block Cluster

Hopper 把“block 是最高协作层级”这件事打开了一个口子。

你需要知道：

- cluster 是可选层级
- 里面的 CTA 会被共同调度
- 可以跨 CTA 访问 distributed shared memory

#### 3.8.4 Tensor Core 编程路径

在真实工程里，你未必直接写裸 PTX，但一定会碰到这些层次：

1. 直接调用 cuBLAS/cuBLASLt
2. 用 CUTLASS / CuTe
3. 编译器或 DSL（如 Triton）自动生成
4. 特殊时候才会下探更底层

所以入门期最务实的建议是：

> **先学会判断一个算子是否走到了 Tensor Core 路径，再考虑自己手写细节。**

### 3.9 CUDA 学习时最容易犯的 6 个误区

1. **把 `local memory` 当成“片上本地内存”**  
   这是错的。很多时候它其实落在片外，常常意味着寄存器 spill。

2. **以为 occupancy 越高越好**  
   不对。occupancy 只是手段，不是目标。

3. **以为 shared memory 一定比 global 快就该无脑用**  
   如果没有数据复用，只是多绕了一层，未必更快。

4. **以为 GPU 优化主要是“多开点线程”**  
   真正难的是数据路径和同步组织，不是单纯线程数。

5. **以为 TMA 只是一个更快的 memcpy**  
   不够准确。它更像是专门为 tensor tile 搬运和异步 pipeline 设计的硬件机制。

6. **以为高性能一定要从 CUDA 裸写开始**  
   工程上很多时候应优先相信 cuBLAS/cuBLASLt/cuDNN/CUTLASS。

本节参考：[1][2][4][11][14][15][16][17][18]

---

## 4. 用一个案例讲清 N 卡为什么这样进化：以 GEMM 为主线

### 4.1 为什么选 GEMM

因为 GEMM 是 AI infra 里最像“总开关”的算子。

很多你熟悉的东西，本质上都和 GEMM 强相关：

- MLP 线性层
- Attention 里的 QK^T、PV
- 卷积的某些实现路径
- MoE expert 计算
- 很多 fused matmul epilogue

你可以近似地认为：

> **如果一代 GPU 能把 GEMM 做得更好，那它对 AI 的意义通常就非常大。**

### 4.2 最朴素的 GEMM：为什么会慢

假设计算：

`C = A x B`

最 naive 的思路是：

- 一个线程负责 `C[i, j]`
- 它去循环读 `A[i, k]` 和 `B[k, j]`
- 做乘加
- 最后写回 `C[i, j]`

问题在哪？

- `A` 的一行元素会被很多线程重复读
- `B` 的一列元素也会被很多线程重复读
- 大量访存都来自 HBM/global memory

这时瓶颈通常不是“不会算”，而是：

> **重复从慢内存取同一份数据。**

### 4.3 第一步进化：CTA 分块 + shared memory 复用

于是有了 tiled GEMM：

1. 一个 CTA 负责输出矩阵 `C` 的一个 tile
2. 先把 `A` 和 `B` 的局部 tile 搬进 shared memory
3. CTA 内线程反复复用这些 tile
4. 算完一个 K 方向 tile，再搬下一个

核心收益：

- 大幅减少对 HBM 的重复访问
- 提高 arithmetic intensity

这一步本质上回答的是：

> **如何用更小的片上存储，换掉很多昂贵的片外访问。**

### 4.4 第二步进化：Tensor Core 改写“算”的单位

Volta 之后，GEMM 的核心已经不再是“每个线程做一堆标量 FMA”，而是：

- 让一整个 warp 或更大的线程组
- 围绕小块矩阵 tile
- 用 Tensor Core 做高吞吐矩阵乘加

这相当于把 GEMM 的计算内核从“标量循环”改成了“矩阵原语”。

意义有两层：

1. **单次计算吞吐更高**
2. **内核组织方式也必须跟着变**  
   因为你不是在喂普通 ALU，而是在喂矩阵计算单元

### 4.5 第三步进化：Ampere 开始更认真地解决“怎么喂饱 Tensor Core”

当 Tensor Core 很强之后，新的难题就变成：

> **算力很猛，但数据供给跟不上。**

Ampere 的回答是：

- `cp.async`
- split arrive/wait barrier
- 多 stage pipeline

思路变成：

1. 当前 tile 在 Tensor Core 上算
2. 下一个 tile 同时从 global 搬到 shared
3. 两边重叠，尽量不让 Tensor Core 干等

这里的关键词已经不是“shared memory 会用”，而是：

- `double buffering`
- `multi-stage`
- `overlap copy with compute`

### 4.6 第四步进化：Hopper 用 TMA + cluster 把“供数系统”再做了一次升级

Ampere 的 async copy 已经很强，但依旧有一些问题：

- 线程仍要参与很多地址和搬运细节
- 搬大 tile 时，线程和寄存器会被拖住
- 更复杂的 tensor layout 会加重软件负担

Hopper 的回答是：

1. **TMA**：更像“专用搬运引擎”
2. **cluster / DSM**：让多个 CTA 能围绕更大工作集协作
3. **更适合 producer-consumer / warp specialization**

也就是说，Hopper 对 GEMM 的思路不是只加快“算”，而是：

> **把“取数、同步、协作、再取数”这一整条供给链条做得更像工业流水线。**

### 4.7 Hopper GEMM 的典型思路图

```mermaid
flowchart LR
    gmem["HBM 中的 A/B tiles"] -->|"TMA / cp.async"| smem["Shared Memory 双缓冲"]
    smem -->|"ldmatrix / WGMMA"| tc["Tensor Cores"]
    tc --> acc["Registers 中的累加器"]
    acc --> epi["Epilogue<br/>bias / scale / activation / quant"]
    epi -->|"store"| out["HBM 中的 C"]

    producer["Producer warp / 单线程发起 TMA"] -.同步.-> smem
    consumer["Consumer warpgroup"] -.消费.-> tc
```

这张图的关键，不是记住每个 API，而是建立这套流水线心智模型：

1. 大块数据在 HBM
2. 通过异步搬运进 shared memory
3. Tensor Core 从 shared memory 消费 tile
4. 结果先在寄存器里累加
5. 最后 epilogue 后写回 HBM

### 4.8 从 GEMM 你能读出每代 GPU 为什么这么设计

| 时代 | 关键设计 | 本质上在解决什么 |
| --- | --- | --- |
| 朴素 CUDA Core GEMM | thread-per-element | 先把并行算起来 |
| CTA + shared memory | tile 复用 | 降低 HBM 重复访问 |
| Volta Tensor Core | 矩阵专用算力单元 | 让矩阵乘吞吐暴涨 |
| Ampere `cp.async` | 搬运计算重叠 | 减少 Tensor Core 等数据 |
| Hopper TMA + cluster | 更强搬运、更低软件开销、更大协作范围 | 把“喂数”这件事硬件化、系统化 |
| Blackwell 低精度 + 更强系统能力 | 更低精度、更大规模 | 进一步压缩数据流量并提高整机效率 |

### 4.9 为什么 GEMM 的演进几乎就是 AI 硬件的演进

因为大模型时代最贵的几件事：

- 线性层
- Attention 里的 batch matmul
- MoE expert matmul

都和 GEMM 极其接近。

所以你会看到：

- Tensor Core 是为矩阵乘服务的
- FP8/FP4 是为矩阵乘的数据流服务的
- TMA/cp.async 是为矩阵乘供数服务的
- cluster/DSM 是为更大 tile 协作服务的
- cuBLAS/cuBLASLt 的演进速度非常快，因为它们几乎就是 AI 计算性能的晴雨表

### 4.10 再补一句：FlashAttention 其实也是同一套哲学

虽然本文主案例选的是 GEMM，但你后面学 Attention 优化时会发现：

- 它同样强调 tile
- 同样强调 on-chip 复用
- 同样强调减少中间结果写回 HBM
- 同样强调 copy/compute overlap

所以很多人说：

> **先把 GEMM 看懂，再去看 FlashAttention，会顺很多。**

本节参考：[7][8][10][11][12]

---

## 5. NVIDIA 为什么这么优化：算子优化的常见瓶颈到底在哪

### 5.1 先把问题抽象成一句话

一个 GPU kernel 要快，必须同时满足三件事：

1. **有足够多的并行工作**
2. **数据能及时到位**
3. **算力单元别闲着**

只要有一项掉链子，性能就上不去。

### 5.2 GPU 优化的底层逻辑，其实就这 4 条

#### 5.2.1 提高单位时间可做的矩阵计算量

对应硬件演进：

- Tensor Core
- 更低精度（TF32/BF16/FP8/FP4）
- 更强的 Tensor Core 指令路径

#### 5.2.2 减少对慢内存的依赖

对应硬件/软件手段：

- shared memory tile 复用
- L2 缓存利用
- kernel fusion
- 更低精度减少字节数

#### 5.2.3 重叠数据搬运与计算

对应手段：

- streams
- `cp.async`
- TMA
- barrier / pipeline

#### 5.2.4 把单卡优化扩展到多卡系统

对应手段：

- NVLink / NVSwitch
- NCCL
- 通信计算重叠
- 更大的 scale-up domain

### 5.3 常见瓶颈 1：HBM / global memory 带宽

这是最常见也最基础的瓶颈。

表现：

- 算术很少，load/store 很多
- 重复读写 global memory
- 访存不连续，coalescing 差

典型例子：

- elementwise 链太长但没有 fusion
- transpose / gather / scatter
- naive GEMM

优化思路：

1. 提高数据复用
2. 做 fusion
3. 改善访存模式
4. 用更合适的精度减少字节流量

### 5.4 常见瓶颈 2：片上存储和片上带宽

很多人知道 HBM 慢，却忽略了片上也可能成为瓶颈。

常见问题：

- shared memory bank conflict
- shared memory 容量不够
- register file 压力过大
- L1/L2 命中不理想

特别是在高性能 GEMM/Attention 里，片上资源分配是很核心的 tradeoff：

- tile 大一点，复用好
- 但 shared memory 占用更高
- register 也可能更多
- occupancy 可能变低

### 5.5 常见瓶颈 3：寄存器压力和 occupancy

寄存器压力高的后果有两个：

1. 一个 SM 能驻留的 CTA / warp 变少
2. 甚至发生 spill，落到 local memory

所以寄存器是双刃剑：

- 多寄存器意味着线程手上能放更多中间数据
- 但也会减少并发度

高性能 kernel 的难点之一，就是找到一个平衡点：

- 既能保住足够并发去 hide latency
- 又能给每个线程足够多资源去做高效局部计算

### 5.6 常见瓶颈 4：warp divergence

GPU 非常怕同一 warp 内线程走不同分支。

为什么？

- warp 本质上仍然是核心执行粒度
- 同一 warp 内不同线程走不同路径时，硬件需要分批执行这些路径
- 相当于一个 32 线程小队不能整齐前进了

这在以下场景特别烦：

- 稀疏不规则访问
- 条件分支很多
- 长度不均匀的数据结构

### 5.7 常见瓶颈 5：同步过多

同步太多会让线程/warp 大量时间在等待。

常见形式：

- `__syncthreads()` 放得太密
- producer-consumer 没组织好
- 跨 stream / 跨 kernel 依赖太多

Ampere/Hopper 大量异步特性的价值，就在于：

> **让你别总是用“先全停下，再一起继续”这种粗暴同步方式。**

### 5.8 常见瓶颈 6：kernel launch 开销与 host 侧调度

这在小算子、推理、动态图场景很常见。

问题不在 GPU 算得慢，而在：

- kernel 太碎
- launch 太频繁
- CPU 侧调度跟不上

这时常见手段是：

- kernel fusion
- CUDA Graphs
- persistent kernel

### 5.9 常见瓶颈 7：多 GPU 通信

AI infra 不可能只看单卡。

训练里你很快就会遇到：

- all-reduce
- all-gather
- reduce-scatter
- pipeline parallel / tensor parallel / sequence parallel 的通信开销

所以多卡时代的性能不是：

- “单卡 kernel 多快”

而是：

- “单卡算得快不快”
- “卡和卡之间传得快不快”
- “通信和计算能不能重叠”

这也是为什么 NVLink / NVSwitch 对 AI infra 非常关键。

### 5.10 常见瓶颈 8：数值格式和数据布局不合适

有些时候你明明在 H100 上，却没拿到应有性能，原因可能不是 kernel 写错，而是：

- 没有真正走到 BF16/FP8 Tensor Core 路径
- 数据 layout 不利于 Tensor Core
- 对齐条件不合适
- 库没有选择最优算法

所以“是不是走到了正确数据类型和正确 kernel path”，在 AI infra 里非常重要。

### 5.11 一个实用判断流程：先问它到底卡在哪

```mermaid
flowchart TD
    a["Kernel 不够快"] --> b{"DRAM/L2 吞吐接近峰值?"}
    b -- 是 --> m["大概率 memory-bound<br/>先查 coalescing / reuse / fusion / 精度字节数"]
    b -- 否 --> c{"Tensor/FP 管线忙吗?"}
    c -- 是 --> comp["大概率 compute-bound<br/>先查 Tensor Core 路径 / 精度格式 / 指令吞吐"]
    c -- 否 --> d{"eligible warp 少 / stall 多?"}
    d -- 是 --> lat["大概率延迟隐藏不足<br/>先查 occupancy / 寄存器 / shared memory / barrier"]
    d -- 否 --> e{"分支或访存模式不规则?"}
    e -- 是 --> irr["看 warp divergence / bank conflict / uncoalesced access"]
    e -- 否 --> other["继续看 launch overhead / host 调度 / 多 GPU 通信"]
```

### 5.12 为什么 NVIDIA 的优化总绕着“搬运”和“矩阵”打转

因为对今天的 AI 来说：

- 最值钱的算子大多是矩阵类算子
- 最贵的成本大多是数据移动成本

于是你就会看到一条非常统一的设计哲学：

1. **矩阵算得更快**  
   Tensor Core、低精度、专用指令

2. **数据搬得更聪明**  
   shared memory、`cp.async`、TMA、cache、压缩

3. **协作范围更合理**  
   warp、CTA、cluster、multi-GPU

4. **尽量别来回写慢内存**  
   fusion、on-chip 复用、epilogue 合并

如果你以后看到一个新硬件特性，先用这四条去问自己：

- 它是在加速矩阵计算？
- 还是在改善数据搬运？
- 还是在扩大协作范围？
- 还是在降低对慢内存/慢通信的依赖？

大多数时候，你都能很快把它归位。

本节参考：[1][2][3][8][9][10][11][13]

---

## 6. 如果你要尽快补基础，建议这样学

### 6.1 第一阶段：先把编程模型真正读懂

目标：

- 看到 `blockIdx / threadIdx / warp / CTA / shared memory` 不再发懵

建议动作：

1. 自己手写并跑通 `vector add`
2. 写一个 `reduction`
3. 写一个 `transpose`
4. 用 `ncu` 看看 coalescing 和 bank conflict

### 6.2 第二阶段：从 shared memory 版 GEMM 入门

目标：

- 真正理解“为什么需要 tile”

建议动作：

1. 写 naive GEMM
2. 写 CTA tiled GEMM
3. 对比全局内存流量和性能

### 6.3 第三阶段：开始理解 Ampere/Hopper 的异步 pipeline

目标：

- 知道 `cp.async`、TMA、barrier 在解决什么问题

建议动作：

1. 看 Ampere Tuning Guide 里的 async copy
2. 看 Hopper Tuning Guide 里的 TMA/cluster
3. 找一版 CUTLASS 的 Hopper GEMM 内核，先只看数据流，不纠结模板细节

### 6.4 第四阶段：再去看 Attention / FlashAttention

目标：

- 把 GEMM 的思维迁移到更复杂的 AI 算子上

建议动作：

1. 先搞清 QK^T、softmax、PV 的数据流
2. 再看 tiled softmax 为什么能减少 HBM 往返
3. 再看为什么 H 卡上 TMA/异步 pipeline 会更重要

---

## 7. 主要参考（官方）

1. CUDA Programming Guide  
   https://docs.nvidia.com/cuda/cuda-programming-guide/
2. PTX ISA  
   https://docs.nvidia.com/cuda/parallel-thread-execution/
3. CUDA C++ Best Practices Guide  
   https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
4. CUDA GPU Compute Capability  
   https://developer.nvidia.com/cuda-gpus
5. Legacy CUDA GPU Compute Capability  
   https://developer.nvidia.com/cuda/gpus/legacy
6. Pascal Architecture  
   https://developer.nvidia.com/pascal
7. Programming Tensor Cores in CUDA 9  
   https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/
8. NVIDIA Ampere Architecture In-Depth  
   https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/
9. NVIDIA Ampere GPU Architecture Tuning Guide  
   https://docs.nvidia.com/cuda/archive/12.5.0/ampere-tuning-guide/index.html
10. NVIDIA Hopper Architecture In-Depth  
    https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/
11. NVIDIA Hopper Tuning Guide  
    https://docs.nvidia.com/cuda/hopper-tuning-guide/
12. New cuBLAS 12.0 Features and Matrix Multiplication Performance on NVIDIA Hopper GPUs  
    https://developer.nvidia.com/blog/new-cublas-12-0-features-and-matrix-multiplication-performance-on-nvidia-hopper-gpus/
13. NVIDIA Blackwell Architecture  
    https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/
14. CUDA 12.8 Release Notes  
    https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html
15. NVIDIA Blackwell and NVIDIA CUDA 12.9 Introduce Family-Specific Architecture Features  
    https://developer.nvidia.com/blog/nvidia-blackwell-and-nvidia-cuda-12-9-introduce-family-specific-architecture-features/
16. Understanding PTX, the Assembly Language of CUDA GPU Computing  
    https://developer.nvidia.com/blog/understanding-ptx-the-assembly-language-of-cuda-gpu-computing/
17. CUDA 13.2 Introduces Enhanced CUDA Tile Support and New Python Features  
    https://developer.nvidia.com/blog/cuda-13-2-introduces-enhanced-cuda-tile-support-and-new-python-features/
18. Hopper Compatibility Guide for CUDA Applications  
    https://docs.nvidia.com/cuda/archive/12.6.2/hopper-compatibility-guide/index.html

## 8. 补充阅读（社区，适合建立直觉；不作为本文技术依据）

1. Colfax Research: CUTLASS Tutorial: Mastering the NVIDIA Tensor Memory Accelerator (TMA)  
   https://research.colfax-intl.com/tutorial-hopper-tma/
2. Colfax Research: Efficient GEMM kernel designs with Pipelining  
   https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/
3. Simon Boehm: How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance  
   https://siboehm.com/articles/22/CUDA-MMM

---

## 9. 最后总结成一句话

如果你现在只能带走一句话，我希望是这句：

> **NVIDIA GPU 的演进，不是在单纯“堆更多核心”，而是在持续把 AI 最核心的矩阵计算和数据搬运这两件事，做得更像一台高度流水化、低精度友好、片上复用极强、可跨多卡扩展的工业机器。**

当你带着这句话再回头看 `CTA`、`warp`、`Tensor Core`、`cp.async`、`TMA`、`cluster`，这些词就会开始连起来了。
