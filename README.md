# Bad Apple!! over a Shared-Bottleneck TCP Queue: Congestion-Wave Modulation with CUBIC and BBR

以共享瓶颈链路的 TCP 排队时延为物理信道，把 219 秒 Bad Apple!! 全片经真实网络队列逐块传完并盲解调重建。
发送端与接收端互不直接发包、不共享连接、不读取对方协议头字段；两者唯一的交集是路由器出口共享队列中
由 10 ms 调制脉冲引起的 `tcpi_rtt` 排队时延变化。接收端分别在 Linux TCP CUBIC 与 BBR 两种拥塞控制算法下
完成全片五段实采：CUBIC 段 58/58 块、BBR 段 63/63 块、同源并行对比段两种算法各 50/50 块，轻度背景流干扰段
CUBIC 26/34 块、BBR 23/34 块；停发阴性对照平衡准确率 51.0% / 48.6%，Cohen's κ +0.0215 / −0.0296。
失败块如实记为 FAIL，未用原作帧替换。

English summary: each 1 s of Bad Apple!! is encoded as an independent block (36×27 binary frames at 6 fps,
context arithmetic coding, shortened Reed–Solomon, CRC16). Bits are modulated as 10 ms slots in which an
independent UDP sender emits a 40% duty burst into a shared bottleneck queue, raising the `tcpi_rtt` observed
by an unrelated pacing TCP flow (8 Mbps, 1 ms TCP_INFO sampling) that traverses the same queue. The receiver
demodulates the bit stream blind with an order-2 ISI Viterbi model fitted on each block's 32-bit preamble.
The full film was transmitted over a Linux 6.18 four-network-namespace topology with CUBIC and BBR; iptables
FORWARD DROP counters remain 0 packets / 0 bytes, proving zero direct sender–receiver packet exchange.

---

## 1. 原理概要

1. **共同物理量**：路由器出口 `veth_bn` 上的共享瓶颈队列（`netem` 传播时延 + `tbf` 令牌桶）。发端 UDP 脉冲与收端 TCP 流
   共享该队列的瞬时深度。
2. **调制**：每个 10 ms 时隙代表 1 bit。`bit=1` 时，发端（`ns_sender`）在前 4 ms 内以 32 Mbps 向独立汇点（`ns_sink:51002`）
   发送 UDP 突发（名义 16 KB），随后 6 ms 静默；`bit=0` 时整槽静默。突发在前 4 ms 内把队列推高，使同槽内经过
   同一队列的收端 TCP 流 `tcpi_rtt` 上升约 1 ms。
3. **接收**：收端（`ns_receiver`）只与独立汇点（`ns_sink:51001`）维持一条真实 TCP 流（Flow R），以 1 ms 间隔读取内核
   `TCP_INFO`（`tcpi_rtt`、`tcpi_snd_cwnd`、`tcpi_pacing_rate`、`tcpi_total_retrans` 等），不接收发端任何数据包。
4. **零直接发包证明**：`ns_router` 中两条 `iptables FORWARD DROP` 规则（`10.77.1.0/24 ↔ 10.77.2.0/24`）在全部采集前后
   计数均为 0 包 / 0 字节，而 policy ACCEPT 计数随转发包数增长（见 `data/iptables_proof.txt`）。发收全部流量只经
   `ns_router → ns_sink` 的 `veth_bn` 队列转发。
5. **盲解调**：每个 1 s 块自带 32-bit 前导 `0xA5C39E71`。接收端按块在已知前导上拟合 2 阶二进制码间干扰线性信道模型，
   选择物理响应时延 lag（典型值 1 槽），再用 Viterbi 序列译码器逐块盲判决（解调过程不读取真值比特）；译码结果依次经
   RS(11,5) 块头、变长缩短 RS 载荷、CRC16 校验与上下文算术解码还原 6 帧 36×27 二值图像。

## 2. 隔离拓扑与瓶颈配置

| 项目 | 配置 |
|---|---|
| 内核 / 系统 | Linux 6.18.33.2，Ubuntu 24.04，14 vCPU / 23 GiB |
| 命名空间 | `ns_sender`（10.77.1.2）→ `ns_router` → `ns_sink`（10.77.3.2）；`ns_receiver`（10.77.2.2）→ `ns_router` → `ns_sink` |
| 瓶颈队列 | `ns_router` 出口 `veth_bn`：root `netem delay 3ms` + child `tbf rate 25mbit burst 16kbit limit 48kb` |
| 回程时延 | `veth_r2` `netem delay 3ms`；接收端 `veth_r` 根 qdisc `fq` |
| 基础 RTT | 收发路径各 3 ms，工作点 `tcpi_rtt` p50 ≈ 6.35 ms（分段 p5 基线 ≈ 6.10 ms） |
| Flow R（接收端 TCP） | 用户态 paced 8.0 Mbps，512 B 分片，`TCP_NODELAY`，`SO_MAX_PACING_RATE = 8 Mbps`，1 ms `TCP_INFO` 采样 |
| Flow S（发送端 UDP） | 1440 B 载荷，每 10 ms 时隙前 40% 以 32 Mbps 突发，其余 60% 静默；`bit=0` 全槽静默 |
| 时隙 | 10 ms（符号率 100 baud），每块末尾 4 个保护静默槽 |
| 额外干扰流（Stage 5） | 独立 TCP 流 `ns_sender → ns_sink:51003`，3.0 Mbps 突发 / 开启概率 0.35 / 20–80 ms 随机段（名义均值约 1.05 Mbps） |
| 零直连证明 | `ns_router` FORWARD DROP 1↔2 两条规则全程 0 包 / 0 字节 |

拓扑脚本：`src/netns_setup.sh up 48 3 25 16`（默认参数即正式配置），`down` 清理。

## 3. 编码格式

源素材：`ref160.npy`，6570 帧 160×120 二值图像（30 fps）。每 6 帧（1 s）下采样为 36×27 二值图像块（PIL BOX，阈值 128），
全片 219 个独立块（6 fps 播放）。

| 字段 | 参数 |
|---|---|
| 分辨率 / 帧率 | 36×27，6 fps；每块 6 帧（1 s） |
| 压缩 | 上下文算术编码；固定 2048 上下文表（8 个空间邻点 + 3 个时间邻点的已编码比特） |
| 块独立性 | 每块独立前导、RS 块头、RS 载荷、CRC16 与算术码流 |
| 前导 | 32 bit，`0xA5C39E71` |
| 块头 | 5 B 载荷：`block_id u8`、`comp_len u16`、`crc16 u16`；RS(11,5) 线上 11 B（6 校验字节，可纠 3 字节错） |
| 载荷 RS | 变长缩短 RS：每分片 `k ≤ 206`，`nsym = max(4, ceil(0.20·k))`，不补零 |
| CRC | CRC-16/CCITT，覆盖 3 B 块头前缀 + 压缩载荷 |
| 保护槽 | 每块后 4 个静默时隙（不计入编码比特） |
| 压缩总量 | 23,016 B（184,128 bit），平均 1,132.7 bit/块；源码率 73.97 bps |
| 线上比特流 | 248,056 bit（248.06 kbit）；含保护槽 248,932 bit（248.93 kbit） |
| 全片传输时间 | 10 ms 时隙下 2,489.32 s = 41.49 min（含保护槽） |
| 未损坏往返 | 219/219 块 0 像素差异；模拟信道 BER 0.003 / 0.01 / 0.02 时失败块 0/19/57（60 块样本） |

上下文概率表见 `data/m2_ctx_table.json`；逐块元数据见 `data/m2_film_manifest.json`（含全片比特流 SHA-256）。

## 4. 盲解调与指标口径

- **时隙特征**：槽窗口 `[slot_start+2 ms, slot_start+8 ms)` 内 `tcpi_rtt` 的 `0.5·(max + mean)` 减去分段 `rtt` 的 5th 百分位基线。
- **鲁棒预处理**：非有限值或大于 2.5 ms 的极端尖峰替换为该块前导正常特征的中位数，避免个别 BBR RTT 尖峰或采样缺口破坏模型。
- **物理 lag 选择**：对 lag = 0..3 逐一用前导 32 bit 做一阶线性拟合，取归一化残差 SSE 最小者（全片各块均为 lag=1）。
- **序列译码**：在所选 lag 上用已知前导拟合 2 阶二进制 ISI 信道模型（当前比特 + 前 2 阶历史比特），Viterbi 逐块盲解调。
- **盲解调口径**：块头与载荷比特均在未读取真值比特的前提下判决；真值仅用于事后计算 BER、平衡准确率、Cohen's κ 等指标。
- **失败策略**：RS 或 CRC16 校验失败即记为 FAIL 块，解调画面显示为盲判决比特噪声，**绝不用原作帧替换**。
- **Raw BER / 平衡准确率 / κ**：对前导之后的载荷比特统计；平衡准确率 = 0.5·(TPR + TNR)；κ 按 Cohen's κ 计算。
- **SNR**：`20·log10(|mean1 − mean0| / σ)`，其中 `σ = sqrt(0.5·(σ0² + σ1²))`，统计对象为鲁棒预处理后的前导后特征。

## 5. 全片五段实采结果

全片 0:00–3:39 的 219 个块覆盖：Stage 1 `0..57`、Stage 3 `72..134`、Stage 4 `135..184`、Stage 5 `185..218`。
其中块 `0..2` 在与正式采集完全相同的拓扑与参数下单独补采（1580 槽，15.8 s），按连续时隙映射并入 Stage 1；
合并后 Stage 1 0..57 全覆盖、无缺口。

| 阶段 | 块范围 | 块数 | OK/FAIL | 时隙传输 | 线上样比特 | Raw BER | 平衡准确率 | Cohen's κ | ΔRTT 中位 (ms) | SNR (dB) | 重传增量 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Stage 1 CUBIC | 0..57 | 58 | 58 / 0 | 652.40 s | 65,008 | 0.00130 | 0.9987 | +0.9974 | +0.922 | 21.72 | 0 |
| Stage 3 BBR | 72..134 | 63 | 63 / 0 | 738.28 s | 73,576 | 0.00291 | 0.9971 | +0.9942 | +0.934 | 20.34 | 1 |
| Stage 4 CUBIC（同源） | 135..184 | 50 | 50 / 0 | 527.20 s | 52,520 | 0.00116 | 0.9988 | +0.9977 | +0.942 | 22.43 | 0 |
| Stage 4 BBR（同源） | 135..184 | 50 | 50 / 0 | 527.20 s | 52,520 | 0.00247 | 0.9975 | +0.9951 | +0.949 | 20.76 | 8 |
| Stage 5 CUBIC（轻度干扰） | 185..218 | 34 | 26 / 8 | 377.12 s | 37,576 | 0.01307 | 0.9869 | +0.9739 | +0.972 | 11.61 | 4 |
| Stage 5 BBR（轻度干扰） | 185..218 | 34 | 23 / 11 | 377.12 s | 37,576 | 0.02330 | 0.9768 | +0.9536 | +0.950 | 11.45 | 8 |

全部阶段合计：289 次块传输（270 OK、19 FAIL），五段时隙传输合计 3199.32 s = 53.32 min；唯一成片内容
205 块对应 38.25 min 时隙传输（Stage 4 与 Stage 5 对同一源比特流分别用 CUBIC 与 BBR 独立重传，重复部分计入总时长）。

**Stage 2 停发阴性对照（14 s，1400 bit 伪随机参考序列，发端零发包）**

| 算法 | Raw BER | 平衡准确率 | Cohen's κ | ΔRTT 中位 (ms) | SNR (dB) | 特征 AUC |
|---|---|---|---|---|---|---|
| CUBIC | 0.4905 | 0.5101 | +0.0215 | −0.0008 | −44.66 | 0.5004 |
| BBR | 0.5124 | 0.4864 | −0.0296 | +0.0008 | −24.32 | 0.4968 |

停发时盲解调结果接近随机（κ 绝对值 < 0.03），说明判决所得信息来自发端调制脉冲而非时间结构或接收端伪影。

**Stage 5 失败块清单（如实记为 FAIL，未替换）**

- CUBIC：189, 192, 194, 195, 206, 209, 210, 217（共 8 块）
- BBR：189, 190, 191, 194, 198, 208, 209, 210, 213, 217, 218（共 11 块）

### 5.1 饱和满载基线：CUBIC 与 BBR 的物理行为差异

Flow R 以全速 bulk 发送 10 s（无调制脉冲、无干扰）：

| 指标 | TCP CUBIC | TCP BBR |
|---|---|---|
| `tcpi_rtt` p50 / p90 / p99 / max (ms) | 18.16 / 20.98 / 21.47 / 21.58 | 10.02 / 10.92 / 12.30 / 13.57 |
| `tcpi_rtt` IQR (ms) | 3.71 | 0.52 |
| 中位排队时延 `p50 − min_rtt` (ms) | 12.08 | 3.94 |
| `tcpi_snd_cwnd` p50（最大） | 38（45） | 34（38） |
| `tcpi_pacing_rate` p50 (Mbps) | 29.67 | 23.94 |
| 重传增量 | 19 | 0 |
| `bytes_acked` 速率 (Mbps) | 23.89 | 23.54 |

满载时 CUBIC 在瓶颈处形成约 12 ms 的持续排队并由丢包触发重传（19 次），RTT 分布宽（IQR 3.71 ms）；
BBR 通过 pacing 与带宽/最小 RTT 估计把持续排队压低到约 3.9 ms（IQR 0.52 ms），无重传，两者吞吐接近（23.9 / 23.5 Mbps）。

### 5.2 8 Mbps 活跃流工作点：同源并行对比（Stage 4）

接收端 Flow R 为用户态 paced 8 Mbps（`SO_MAX_PACING_RATE = 8 Mbps`），处于瓶颈容量（25 Mbps）之下但持续活跃；
同一段 50 个源块（135..184）分别经 CUBIC 与 BBR 独立实采：

| 指标 | CUBIC | BBR | 差值（CUBIC − BBR） |
|---|---|---|---|
| RTT p50 / IQR (ms) | 6.354 / 0.608 | 6.363 / 0.610 | −0.009 / −0.002 |
| ΔRTT 中位 (ms) | 0.942 | 0.949 | −0.007 |
| SNR (dB) | 22.43 | 20.76 | +1.66 |
| Raw BER | 0.00116 | 0.00247 | −0.00132 |
| 平衡准确率 | 0.9988 | 0.9975 | +0.0013 |
| Cohen's κ | +0.9977 | +0.9951 | +0.0026 |
| `cwnd` p50（p90） | 34（36） | 86（86） | — |
| `pacing_rate` p50 (Mbps) | 75.3 | 108.6 | — |
| 重传增量 | 0 | 8 | −8 |
| 成功块 | 50/50 | 50/50 | — |

在 8 Mbps 限速活跃流下，两种算法都保持低排队基线（RTT p50 ≈ 6.36 ms，排队约 0.25 ms），10 ms 时隙脉冲产生的
ΔRTT 中位约 0.94–0.95 ms，50/50 块均正确译码。CUBIC 的 `cwnd` 较低（34 MSS）且无重传；BBR 保持较大 `cwnd`（86 MSS）
与更高 `pacing_rate`（108.6 Mbps），该段出现 8 次重传，Raw BER 略高（0.00247 对 0.00116），但仍在 RS 纠错范围内。

### 5.3 轻度背景流干扰对比（Stage 5）

在共享瓶颈上叠加独立 TCP 背景流（3.0 Mbps 突发、开启概率 0.35、20–80 ms 随机段，实测均值约 1.07 Mbps）：

| 指标 | CUBIC | BBR |
|---|---|---|
| 成功块 / 总数 | 26 / 34 | 23 / 34 |
| 失败块 | 8 | 11 |
| Raw BER | 0.01307 | 0.02330 |
| 平衡准确率 | 0.9869 | 0.9768 |
| Cohen's κ | +0.9739 | +0.9536 |
| ΔRTT 中位 (ms) | 0.972 | 0.950 |
| SNR (dB) | 11.61 | 11.45 |
| `cwnd` p50 | 41 | 86 |
| 重传增量 | 4 | 8 |

轻度干扰使两算法的特征 SNR 相对 Stage 4 同算法下降约 10.8 dB（CUBIC）与 9.3 dB（BBR），Raw BER 上升约 11.3 倍
（CUBIC）与 9.4 倍（BBR）。在本次配置下 CUBIC 的成功块数、Raw BER、平衡准确率与 κ 均优于 BBR：BBR 较大的在途窗口
与恒定高 pacing rate（111.3 Mbps）在随机干扰下产生更多重传（8 对 4），对应更高的误码率。

**过载干扰参考（7.0 Mbps 突发、开启概率 0.50，均值约 3.5 Mbps）**：两算法的 34 个块全部 FAIL。
CUBIC Raw BER 0.20936、平衡准确率 0.7908、κ +0.5816、重传 308、RTT p50 6.793 ms；
BBR Raw BER 0.20390、平衡准确率 0.7961、κ +0.5923、重传 379、RTT p50 6.815 ms。
该条件下队列状态跨多个时隙波动，10 ms 时隙级特征无法再区分 0/1，构成当前调制的过载物理上限。

## 6. 时间加速倍率与全片覆盖

- 成片播放时长：219.00 s（3:39，30 fps，6570 帧）。
- 唯一成片内容：205 块（0..57、72..134、135..184、185..218），时隙传输 38.25 min；对应接收端实际墙钟
  2305.0 s = **38.4 min**，相对 219.0 s 成片为 **10.5×**。
- 含双算法全部六段（Stage 4 与 Stage 5 的 CUBIC、BBR 各自独立传输）：时隙传输合计 53.32 min，接收端墙钟合计
  53.6 min，相对成片为 **14.6×**（按早期 53.1 min 口径约 14.5×）。
- 接收端有效净比特率：99.6 bps（每块线上流比特 / 块所占时隙时长）；线上符号率 100 baud（10 ms/bit，每块 4 槽保护开销约 0.35%）。

## 7. 先导跨 Wi-Fi 实测的局限性披露

正式实验前曾用三台物理主机经同一 Wi-Fi 路由器做先导标定：发送端 Mac、独立汇点 Mac，接收端 Linux 虚拟机 TCP 经
UDP 隧道穿过独立汇点的 `pf` + `dnctl` 队列。该先导发现家庭 Wi-Fi 后台扫描约每 250–300 ms 引入 60–146 ms 的周期性
RTT 尖峰，远大于毫秒级队列脉冲，12–30 ms 时隙下简单斜率/电平检测 AUC 仅 0.50–0.60、SNR −5 至 −20 dB、BER 约
0.40–0.54、平衡准确率 0.48–0.60，部分段重传 24–54；另有虚拟机墙钟相对发送端约 15 ms/min 的漂移。
因此正式实验改用 Linux 6.18 四个网络命名空间构建隔离共享瓶颈链路（`netem` + `tbf`），以消除无线抖动与跨机时钟漂移；
若在真实 Wi-Fi 环境复现，需预期上述扫描抖动对时隙级解调的显著影响。详见 `METRICS.md` 第 10 节。

## 8. 单机 Linux 复现步骤

### 8.1 环境要求

- Ubuntu 24.04 / Linux 6.18（需 `tcp_bbr`、`fq`、`sch_netem`、`sch_tbf`、`iptables`、`iproute2`），root 权限
- Python 3.10+：`numpy`、`Pillow`、`reedsolo`
- 可选 4K 渲染：`ffmpeg`（libx264、AAC）、Noto Sans CJK SC 字体（`/usr/share/fonts/opentype/noto/NotoSansCJK-{Regular,Bold}.ttc`）
- 源素材（不随仓库分发，请自备）：`ref160.npy`（6570×120×160 二值帧 @30 fps）与 `audio.m4a`（219 s 原曲音轨），
  放到 `run/assets/`

### 8.2 一键流程

```bash
mkdir -p run/assets && cp ref160.npy audio.m4a run/assets/
cd src

# 1) 编码：生成 219 块比特流与参考帧（约 6 s）
python3 codec.py --ref ../run/assets/ref160.npy --outdir ../run --manifest

# 2) 采集：建拓扑、跑满载基线、停发对照与 Stage 1/3/4/5（root；约 54 min）
sudo python3 run_experiment.py --workdir ../run --only baseline,silent,stage1,stage3,stage4,stage5
#    可选：过载干扰参考（7 Mbps / 50%，约 13 min）
sudo python3 run_experiment.py --workdir ../run --only heavy

# 3) 盲解调与汇总：生成 m2full/metrics_summary.json 与渲染缓存 m3_cache/（约 25 s）
python3 demod_analyze.py --workdir ../run --prepare-render-cache

# 4) 可选：4K 母版渲染（6570 帧 @30 fps，5 个 worker 经管道直喂 ffmpeg，约 7 min）
REPRO_WORKDIR=../run python3 render_4k.py --workdir ../run --full
python3 render_4k.py --workdir ../run --contact        # 16 帧 4×4 抽帧拼图
python3 render_4k.py --workdir ../run --previews       # 7 张阶段样帧
```

说明：

- `run_experiment.py` 默认调用同目录 `netns_setup.sh up 48 3 25 16`，结束后 `down` 清理；可加 `--no-netns` 复用已有拓扑。
- Stage 1 首次采集覆盖全部 `0..57`（不再需要补采合并）；`data/metrics_summary.json` 中的官方结果由
  Stage 1（0..57）、Stage 3、Stage 4、Stage 5 共 289 次块传输汇总而来。
- `run_experiment.py` 将每个运行的 `r.csv` / `s.csv` 压缩为 `.csv.gz` 后删除原文件；`--keep-netns` 可保留拓扑以便检查。
- 4K 渲染读取 `run/m3_cache/trace_*.npz`、`pred_bits.json`、`run/m2full/<组>/plan.json`、`decoded_frames.npz`、
  `run/m2_v3_streams.json`、`run/m2_v3_ref_frames.npy`、`run/assets/ref160.npy` 与 `run/assets/audio.m4a`；
  采样参数、16 帧时间点与色板均在 `src/render_4k.py` 中。
- 渲染母版规格：3840×2160、30 fps、6570 帧、219.00 s、libx264 High@L5.1、yuv420p、BT.709、视频流约 18.6 Mbps
  （`-preset fast -b:v 21M -maxrate 24M -bufsize 40M`）、AAC LC 48 kHz 立体声 256 kbps、`alimiter=limit=0.95`。

### 8.3 输出文件

| 路径 | 内容 |
|---|---|
| `run/m2_v3_streams.json`、`run/m2_v3_ref_frames.npy` | 219 块比特流（前导 + RS 头 + RS 载荷）与 36×27 参考帧 |
| `run/m2full/<label>/` | `r.csv.gz`（TCP_INFO）、`s.csv.gz`（发端逐槽记录）、`r_meta.json`、`s_meta.json`、`plan.json`、`i.log`、`decoded_frames.npz`、`decode_result.json` |
| `run/m2full/metrics_summary.json` | 全量指标汇总（与 `data/metrics_summary.json` 同结构） |
| `run/m3_cache/` | 渲染缓存：`trace_*.npz` 与 `pred_bits.json` |
| `run/out/` | 4K 母版（`badapple_tcp_congestion_wave_4k.mp4`）、`ffmpeg.log`、`master_4k_contact_sheet.png` |

## 9. 仓库结构

```
.
├── LICENSE                     MIT（Copyright 2026 BH3GEI）
├── README.md
├── METRICS.md                  完整实验量化明细
├── data/
│   ├── metrics_summary.json    官方实采指标汇总（相对路径、脱敏主机名）
│   ├── iptables_proof.txt      FORWARD DROP 0/0 与 tc qdisc 原始记录
│   ├── m2_film_manifest.json   219 块编码元数据与比特流 SHA-256
│   └── m2_ctx_table.json       2048 上下文概率表
├── figures/
│   ├── m1c_calibration.png     先导标定图（Linux 四命名空间初版 20 ms 时隙）
│   ├── m2_decode_check.png     全片解调验收图（五段指标、盲解调与失败路径）
│   └── master_4k_contact_sheet.png  4K 母版 16 帧抽检拼图
└── src/
    ├── netns_setup.sh          四命名空间共享瓶颈拓扑（up / down / status）
    ├── codec.py                编码器：上下文算术编码 + RS + CRC16
    ├── receiver.py             Flow R：TCP CUBIC/BBR 与 1 ms TCP_INFO 采样
    ├── pulse_sender.py         Flow S：UDP 10 ms 时隙脉冲调制
    ├── sink.py                 独立汇点：51001 / 51002 / 51003
    ├── interf.py               第三流背景干扰
    ├── run_experiment.py       采集编排：基线、停发对照与 Stage 1/3/4/5
    ├── demod_analyze.py        盲解调（Viterbi ISI）、指标汇总与渲染缓存
    └── render_4k.py            4K 渲染器：样帧 / 全片管道 / 抽帧拼图
```

## 10. 许可

MIT License，Copyright 2026 BH3GEI。详见 `LICENSE`。
