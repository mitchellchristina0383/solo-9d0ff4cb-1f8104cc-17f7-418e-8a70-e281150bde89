# Resumable Token Inference

单进程 FastAPI 推理服务，内置一个小模型（词级 bigram 马尔可夫链，无需外部权重），
支持**断线重连后续传**：每次读取都从首个未确认词元开始按序返回，客户端按序号累计确认。

## 快速开始

```bash
docker compose up --build
# 打开 http://localhost:8000/docs  （Swagger UI 交互演示）
```

本地开发（不用 Docker）：

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --reload
# 测试：.venv/bin/python -m pytest
# 演示：python3 examples/reconnect_demo.py
```

## 协议

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/generations` | 创建会话（幂等）。客户端可自带 `request_id`；同 id 同参数重复创建返回原会话（重连重挂），同 id 不同参数返回 409 |
| GET | `/v1/generations/{id}` | 查看进度：`generated_seq / returned_seq / acked_seq / unacked / status` |
| GET | `/v1/generations/{id}/tokens?wait=N` | 从**首个未确认词元**开始按序返回；`wait>0` 时长轮询 |
| POST | `/v1/generations/{id}/ack` | 累计确认 `{upto_seq}`；重复/过期确认是幂等 no-op；越过已返回范围返回 409 |
| DELETE | `/v1/generations/{id}` | 取消会话 |

### 序号与确认语义

- 词元序号从 1 开始；服务端为每个会话维护：
  `acked_seq ≤ returned_seq ≤ generated_seq ≤ max_tokens`
- **读**：返回 `[acked_seq+1, generated_seq]`，并把 `returned_seq` 推进到 `generated_seq`。
  未确认的词元会在下次读取时原样重发 —— 这就是断线重连的恢复机制。
- **确认**：`upto_seq ≤ acked_seq` → 200 no-op（沿用当前进度）；
  `acked_seq < upto_seq ≤ returned_seq` → 推进；
  `upto_seq > returned_seq` → 409 拒绝。
- **窗口**：每条请求的未确认词元上限 `max_unacked`（默认 `DEFAULT_WINDOW=16`）。
  未确认数达到上限 → 该请求状态变为 `paused`，生成挂起；确认腾出空间后自动从暂停处继续。
  每条请求一个独立的 asyncio 任务，暂停互不影响。

### 典型流程（curl）

```bash
# 1. 创建（窗口 4，上限 12 词元）
curl -X POST localhost:8000/v1/generations -H 'Content-Type: application/json' -d \
  '{"request_id":"demo","prompt":"the system keeps a journal","max_tokens":12,"max_unacked":4}'

# 2. 读取（长轮询 5 秒）；窗口满时只会生成 4 个，状态变为 paused
curl 'localhost:8000/v1/generations/demo/tokens?wait=5'

# 3. 累计确认前 2 个 → 腾出窗口空间 → 自动续生成
curl -X POST localhost:8000/v1/generations/demo/ack -H 'Content-Type: application/json' -d '{"upto_seq":2}'

# 4. 模拟断线重连：不确认直接重读，会从首个未确认词元（seq 3）重发
curl 'localhost:8000/v1/generations/demo/tokens?wait=5'

# 5. 越界确认被拒绝（409）
curl -X POST localhost:8000/v1/generations/demo/ack -H 'Content-Type: application/json' -d '{"upto_seq":99}'
```

## 配置（环境变量）

| 变量 | 默认 | 说明 |
|---|---|---|
| `TOKEN_DELAY_MS` | 100 | 每词元模拟推理耗时，便于观察暂停/恢复 |
| `DEFAULT_WINDOW` | 16 | 默认未确认窗口 |
| `MAX_WINDOW` | 1024 | 窗口硬上限 |
| `MAX_TOKENS_CAP` | 4096 | 单次生成上限硬顶 |
| `MAX_SESSIONS` | 128 | 并发会话上限 |

## 设计说明与已知限制

- **单进程**：uvicorn 单 worker，会话状态全在内存；水平扩展需要把状态外置（如 Redis）。
- **进程重启即丢失会话**：客户端重连时重新 POST 同 `request_id` 会按 201 重建（同参数下行为安全）。
- 已确认的词元仍保留在缓冲中以便审计；生产上可截断 `acked_seq` 之前的缓冲以省内存。
- 会话无 TTL，长期不确认会占槽位；生产上应加空闲回收。
- 内置模型是确定性的教学实现（bigram 马尔可夫链），可整体替换为真实模型，
  只需让 `TokenStream.next_token()` 逐词元产出即可，协议层无需改动。
