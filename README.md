# smtpstream — SMTP DATA / BDAT 流式解析组件

零第三方依赖的 C11 流式解析库（附带 ctypes Python 绑定、原生 CLI、差分测试与基准）。它把任意字节切分到达的 SMTP 连接流解析成一条一条消息，严格处理 DATA 的点透明（dot-stuffing）、CRLF / LF / CR 三种换行、`.` 终止标记、BDAT 分块命令与超长行；解析器不缓存消息正文，单连接状态是固定大小的 `smtp_parser` 结构（实测 304 字节，远低于 64 KiB 上限）。

正确性基准是一个独立的整文件参考实现 `tests/smtp_oracle.py`：它用最直白的下标扫描算法一次性解析整段字节，输出每条消息的正文字节、去透明点结果、终止偏移与错误记录。差分 fuzz 把同一条随机流用多种切分方案（整块、逐字节、固定块、随机切块、截断前缀）喂给编译后的 C 核心，逐项比对，全部一致才算通过。

## 验收对照

| 题目要求 | 实现与证据 |
| --- | --- |
| 点透明字符 | DATA 行首 `..` 去掉一个透明点；行首单个 `.` 后还有内容时按原文透传，不误删合法点；行首单独 `.` 才是终止符 |
| 不同换行 | 命令行与 DATA 正文统一识别 `\r\n`、`\n`、`\r`，`\r\n` 视为一个换行；`\r` 后若非 `\n` 按单独 CR 收尾，跨块保持状态 |
| 消息终止 | 终止标记偏移 `marker_offset` 指向终止行的 `.`；`end_offset` 是终止换行之后的 exclusive 偏移；终止符本身不进正文 |
| 分块命令 | 解析 `BDAT <size> [LAST]`（大小写不敏感、容忍 `Last/LaSt`），按声明长度精确取载荷，非末块继续等下一条 BDAT，`LAST` 结束消息 |
| 超长行 | 正文/载荷用 `memchr` 快路径零拷贝转发，不按行分配缓存；基准含 32 KiB 单行与 120 KB 随机长行 fuzz |
| 任意切分一致 | C 测试对 12 字节以内夹具枚举全部 `2^(n-1)` 切分掩码，并对所有夹具跑 1..32 固定块；Python fuzz 跑随机切分与截断 |
| 连续消息 | 流模式在 DATA 终止 / BDAT LAST 后回到命令态，可继续 `MAIL/RCPT/...` 与下一条 DATA/BDAT；data-only 模式支持多段裸 DATA 拼接 |
| 正文与去点结果一致 | `on_body` 给线格式原文（含行尾、含双点），`on_decoded` 给去透明点结果；两者长度与字节均与整文件参考逐字节相等 |
| 终止偏移不错位 | 偏移是连接流内绝对偏移，由 `总已消费字节 + 块内下标` 计算，与 feed 切块无关；金色用例手工核对每个偏移 |
| 错误状态一致 | 截断（DATA 无终止符 / BDAT 短块 / 非 LAST 末块）报 `TRUNCATED_STREAM`；非法 BDAT（缺尺寸、非数字、溢出、多余参数）报 `BAD_BDAT_COMMAND`，并在行边界重新同步 |
| 吞吐 ≥ 800 MB/s | 256 MiB 语料、64 KiB 喂入、双通道折叠校验 sink，本次容器验收 5 轮中位 **1291.3 MB/s**（`artifacts/benchmark-report.json`） |
| 单连接状态 < 64 KB | `sizeof(smtp_parser) = 304` 字节，库内无任何载荷缓冲；基准 JSON 的 `state_gate_pass=true` |
| 不缓存整消息 | 所有正文通过回调指针直接指向调用方 feed 缓冲（回调期间有效）；解析器只保存几个字节的前瞻状态 |

## 语义契约

输入是一条 SMTP 连接上的数据阶段字节流，偏移从第一次 `smtp_feed` 的第 0 字节起单调累计。默认 `SMTP_MODE_STREAM` 同时解析命令行与数据阶段；`SMTP_MODE_DATA_ONLY` 表示输入直接从一段 DATA 正文开始，终止后紧接下一段 DATA 正文（没有 `DATA` 命令行）。

DATA 阶段按行处理，规则与 RFC 5321 的点透明一致，并对换行做了放宽：

- 一行内容恰好是 `.`（后跟任意一种行尾）时，该行是终止标记：`marker_offset` 为 `.` 的绝对偏移，`end_offset` 跳过该 `.` 与行尾；终止行不进入 `body` / `decoded`。
- 一行以 `..` 开头时，线格式正文原样保留（`body` 含两个点），去点结果只删除第一个透明点（`decoded` 以第二个点开头），行尾原样保留。
- 其他行（包括行首只有一个 `.` 但后面还有字符的容错情形、行中任意位置的点）两个通道都原样输出，不删除任何合法点。
- `\r\n` 算一个行尾且两个字节都属于正文；孤立 `\r`、孤立 `\n` 也算行尾。终止符支持 `.\r\n`、`.\n`、`.\r`；当流恰好在 `.\r` 结束时，`smtp_finish` 按孤立 CR 终止收尾（与整文件参考一致），不需要调用方多喂字节；若 `\r` 后还有字节，则用下一字节区分 CRLF 与孤立 CR。

BDAT 阶段（RFC 3030）：

- 命令行文法为 `BDAT` 空格 + 十进制尺寸 + 可选空格 + `LAST`，命令名与 `LAST` 大小写不敏感；前导空白容忍，多余参数或非数字尺寸判为 `BAD_BDAT_COMMAND`。
- 命令行结束后恰好消费 `size` 个载荷字节；载荷是任意二进制，不做点处理、不识别行尾。`body` 与 `decoded` 相同。
- 没有 `LAST` 的块只表示一个分块；同一消息的后续 `BDAT` 块累加 `chunk_count` 与正文。最后一个块带 `LAST` 时消息结束。流结束时仍有未完成块或最后一块不是 `LAST`，消息标记 `truncated`。
- 尺寸按 `uint64_t` 解析，超过 `UINT64_MAX` 报非法命令；声明尺寸超过剩余字节时在 `smtp_finish` 报截断，并已投递实际到达的载荷字节。

错误模型：`smtp_error_fn` 回调每次协议错误都会触发；`smtp_last_error` 与 `smtp_finish` 返回首个锁存错误码（`SMTP_ERR_TRUNCATED=1`、`SMTP_ERR_BAD_BDAT=2`）。非法 BDAT 命令只跳过该行，解析器始终在行/块边界重新同步，不猜测吞掉后续消息。

## 目录

```text
include/smtpstream/smtp.h   公开 C API、回调、消息元数据与错误码
src/smtp.c                  固定状态机：命令分词、DATA 点透明、BDAT 计数、快路径
src/cli.c                   原生 CLI：文件/stdin、JSON 报告、逐消息 dump、退出码
smtpstream/                 Python ctypes 绑定与 python -m smtpstream CLI
tests/smtp_oracle.py        独立整文件参考实现 + 随机流生成器
tests/fuzz_diff.py          差分 fuzz：任意切分 / 随机流 / 截断前缀
tests/test_smtp.c           C 金色用例、全切分掩码、固定块、超长行、隔离测试
tests/test_cli.py           原生 CLI 与 Python 模块 CLI 黑盒契约
bench/smtp_bench.c          吞吐/状态门限与 artifacts/benchmark-report.json
run_tests.sh                一键验收：构建 -> C 测试 -> ASan/UBSan -> fuzz -> CLI -> 基准
Makefile                    all / test / asan / asan-lib / bench / clean
```

## 构建与验收

```bash
./run_tests.sh                 # 全流程，日志写入 artifacts/，基准写 JSON

make all                       # 静态库 build/libsmtpstream.a、共享库 .so、测试、CLI、基准
make test                      # C 单元 + 切分等价测试（约 2 万项断言）
make asan                      # ASan + UBSan 全量 C 测试
python3 tests/fuzz_diff.py --rounds 1000
python3 tests/test_cli.py
make bench                     # 256 MiB、5 轮，写 artifacts/benchmark-report.json
```

只构建静态库：`make build/libsmtpstream.a`。基准可调：

```bash
build/smtp_bench --bytes 536870912 --chunk 65536 --runs 5 \
  --require-mb-s 800 --report artifacts/benchmark-report.json
```

原生 CLI：

```bash
build/smtp-stream parse stream.bin --mode stream --chunk 7 \
  --json report.json --dump-dir dumps/
# 退出码：0 全部消息完整；2 存在截断/非法 BDAT；3 用法或 IO 错误
build/smtp-stream parse - < stream.bin        # stdin，JSON 打到 stdout
python3 -m smtpstream parse stream.bin --json report.json  # ctypes 绑定 + sha256
```

JSON 每条消息给出 `kind/status/data_start/marker_offset/end_offset/body_len/
decoded_len/chunk_count/eol/eol_mask` 与校验和；`--dump-dir` 把每条消息的
线格式正文和去点结果分别写成 `msg-NNN.body`、`msg-NNN.decoded`，可直接与参考实现比对。

## C API 示例

```c
#include "smtpstream/smtp.h"

static void on_body(void *user, const smtp_message *m,
                    const uint8_t *p, size_t n) {
    /* p 指向本次 feed 的缓冲，仅回调期间有效；需要保留请自行复制/落盘 */
    (void)user; (void)m; write(1, p, n);
}
static void on_end(void *user, const smtp_message *m) {
    printf("msg %u kind=%d marker=%llu end=%llu body=%llu decoded=%llu\n",
           m->index, m->kind,
           (unsigned long long)m->marker_offset,
           (unsigned long long)m->end_offset,
           (unsigned long long)m->body_len,
           (unsigned long long)m->decoded_len);
}

smtp_callbacks cb = { on_body, on_body /* decoded 可单独挂 */,
                      NULL, on_end, NULL, NULL };
smtp_parser *p = smtp_new(&cb, SMTP_MODE_STREAM);
smtp_feed(p, chunk1, len1);   /* 任意切分，可逐字节 */
smtp_feed(p, chunk2, len2);
int rc = smtp_finish(p);      /* 流结束；截断返回 SMTP_ERR_TRUNCATED */
smtp_free(p);
```

Python 流式用法：

```python
from smtpstream import Parser
with Parser(mode="stream") as p:
    for chunk in socket_iter:
        p.feed(chunk)
    rc = p.finish()
for m in p.messages:
    print(m["index"], m["kind"], m["marker_offset"], len(m["body"]), len(m["decoded"]))
```

## 实测结果（当前容器：GCC 13.3、16 核 x86-64、Ubuntu 24.04）

- C 测试：`test_smtp` 约 **1.96 万项断言全部通过**，覆盖 14 组金色场景（含手工核对的偏移）、小夹具全部 `2^(n-1)` 切分掩码、1..32 固定块、200 KB 超长行、1000 个独立连接与 4 连接逐字节交错隔离。
- 内存安全：`-fsanitize=address,undefined` 全量 C 测试通过，无泄漏、无 UB。
- 差分 fuzz：随机语法流（DATA/BDAT 混合、三种换行、点序列、超长行、高字节、非法 BDAT、连续消息、截断前缀）在多种切分方案下与整文件参考**逐项一致**；`run_tests.sh` 默认 1000 流。开发过程中 fuzz 实际抓到并修复了 4 个问题：参考实现自身的空白分词 bug、裸 `BDAT` 缺尺寸未报错、去点候选标记在 `..` 行后未清除导致截断消息标记错位、EOF 时孤立 CR 的 `eol_mask` 漏记；修复后全量通过。
- 吞吐门限：`artifacts/benchmark-report.json` 记录当前容器完整验收后的 256 MiB 语料、64 KiB 块、5 轮，中位 **1291.3 MB/s**、最佳 1296.0 MB/s（门限 800，约 1.61 倍余量），不同块大小（1024/65536）校验和一致。
- 状态上界：`sizeof(smtp_parser) = 304` 字节；库不分配消息缓冲，1000 连接即 1000 个独立 304 字节结构的线性上界。

## 设计要点与取舍

- 快路径与慢路径分离：正文/BDAT 载荷用 `memchr` 找下一个 CR/LF，整段行内容以回调指针零拷贝转发；逐字节状态只存在于行首点判断、CR/LF 配对和命令分词这些至多 2 字节的前瞻上，因此任意切分都不会产生 O(消息长度) 的状态。
- “多等一个终止序列”：终止点 `.` 后的 CR 会先进入 `DOT_CR` 待定态，用下一字节区分 CRLF 与孤立 CR；这是题目允许的一次性前瞻，不缓存消息。流在 `.\r` 处结束时 `finish` 按孤立 CR 终止，保证与整文件参考对完整文件的判断一致。
- 容错口径：行首单个 `.` 但后面不是行尾（如 `.foo`）按 RFC 发送方违规的容错处理，原样计入正文与去点结果，不删除这个合法点；真正的透明点删除只发生在 `..` 行首。非法 BDAT 命令报错误状态并跳过该行，不影响后续消息。
- 校验和与哈希：C 基准用轻量折叠校验和作为 sink（每字节真实消费，防止优化掉解析），CLI 输出 FNV-1a64；Python CLI 输出 SHA-256。逐字节正确性以差分 fuzz 和 dump 比对为准，不依赖哈希碰撞概率。

## 范围说明

本组件解析 SMTP 数据阶段的线格式与 DATA/BDAT 分帧，不负责 SMTP 命令应答（`250/354` 等）、TLS（STARTTLS 之后的字节应由 TLS 终止层解密后再送入）、认证语义或邮件 MIME 结构解析。库面向单连接单解析器实例；多连接由调用方为每条连接创建独立 `smtp_parser`。
