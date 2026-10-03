# ⏱️ TQTS-Bench: A Multi-Syntax Benchmark for Text-to-Query over Time-Series Databases

🏆 [Leaderboard](https://tqts-bench.github.io/index.html#top) · 🤗 [Data](https://huggingface.co/datasets/TQTS-Bench/TQTS-Bench)

## 📖 Overview

Large language models (LLMs) have significantly advanced natural language querying over relational databases, yet their ability to query time-series databases (TSDBs) remains largely unassessed. Existing benchmarks fail to adequately capture the non-unified query syntaxes, diverse application domains, and unique time-specific query intents inherent to TSDBs.

To address this gap, we introduce TQTS-Bench, a multi-syntax benchmark for evaluating text-to-query capabilities over TSDBs. TQTS-Bench contains 6,125 high-quality question-answering (QA) pairs spanning 97 TSDBs, 23 distinct query syntaxes, 22 application domains, and 4 types of time-specific query intents. It is constructed through a human-centric AI-assisted workflow, where all QA pairs are carefully reviewed and revised by domain experts to ensure quality and correctness.

## ✨ Benchmark Highlights

- **6,125** high-quality QA pairs
- **97** real-world TSDBs
- **23** distinct query syntaxes
- **22** application domains
- More than **600 hours** of expert annotation and verification

## 📊 Experimental Results

Execution Accuracy (EX, %) on TQTS-Bench. The best model result in each column is shown in **bold**.

| Model | Easy | Medium | Hard | Overall |
|---|---:|---:|---:|---:|
| Human performance* | 95.71% | 85.52% | 81.94% | 87.34% |
| Qwen3.8-Flash | 43.75% | 20.07% | 17.79% | 27.04% |
| DeepSeek-V4-Pro | 39.89% | 15.87% | 11.79% | 22.51% |
| GLM-5.3-Flash | 54.30% | 28.88% | 19.15% | 34.61% |
| Kimi-K3 | 58.26% | 37.24% | 34.08% | 43.15% |
| GPT-6-Sol | 62.74% | 40.63% | 35.38% | 46.38% |
| Claude-Opus-5 | 62.79% | **42.91%** | **41.92%** | **48.98%** |
| Gemini-3.7-Flash | **63.25%** | 37.68% | 32.92% | 44.65% |

\* Human performance was evaluated on a randomly sampled 10% subset.

## 🗄️ Supported TSDBs

TQTS-Bench covers 23 TSDB management systems, shown in 22 tiles with InfluxDB OSS v2 and InfluxDB 3 Core grouped together.
<table>
  <tr>
    <td colspan="2" align="center"><img src="https://github.com/influxdata.png?size=96" alt="InfluxDB" width="56" height="56"><br><strong>InfluxDB 2 / 3</strong><br><sub>17 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/prometheus.png?size=96" alt="Prometheus" width="56" height="56"><br><strong>Prometheus</strong><br><sub>13 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/timescale.png?size=96" alt="TimescaleDB" width="56" height="56"><br><strong>TimescaleDB</strong><br><sub>8 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/dolphindb.png?size=96" alt="DolphinDB" width="56" height="56"><br><strong>DolphinDB</strong><br><sub>5 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/apache.png?size=96" alt="Apache Druid" width="56" height="56"><br><strong>Apache Druid</strong><br><sub>4 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/questdb.png?size=96" alt="QuestDB" width="56" height="56"><br><strong>QuestDB</strong><br><sub>5 TSDBs</sub></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="https://github.com/taosdata.png?size=96" alt="TDengine" width="56" height="56"><br><strong>TDengine</strong><br><sub>4 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/apache.png?size=96" alt="Apache IoTDB" width="56" height="56"><br><strong>Apache IoTDB</strong><br><sub>4 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/VictoriaMetrics.png?size=96" alt="VictoriaMetrics" width="56" height="56"><br><strong>VictoriaMetrics</strong><br><sub>3 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/Basekick-Labs.png?size=96" alt="Arc" width="56" height="56"><br><strong>Arc</strong><br><sub>2 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/griddb.png?size=96" alt="GridDB" width="56" height="56"><br><strong>GridDB</strong><br><sub>4 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/m3db.png?size=96" alt="M3DB" width="56" height="56"><br><strong>M3DB</strong><br><sub>1 TSDB</sub></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="https://github.com/crate.png?size=96" alt="CrateDB" width="56" height="56"><br><strong>CrateDB</strong><br><sub>4 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/cnosdb.png?size=96" alt="CnosDB" width="56" height="56"><br><strong>CnosDB</strong><br><sub>3 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/ArcadeData.png?size=96" alt="ArcadeDB" width="56" height="56"><br><strong>ArcadeDB</strong><br><sub>1 TSDB</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/GreptimeTeam.png?size=96" alt="GreptimeDB" width="56" height="56"><br><strong>GreptimeDB</strong><br><sub>1 TSDB</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/IBM.png?size=96" alt="IBM Db2" width="56" height="56"><br><strong>IBM Db2 Event Store</strong><br><sub>4 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/basho.png?size=96" alt="Riak" width="56" height="56"><br><strong>Riak TS</strong><br><sub>2 TSDBs</sub></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="https://www.google.com/s2/favicons?domain=bangdb.com&amp;sz=96" alt="BangDB" width="56" height="56"><br><strong>BangDB</strong><br><sub>3 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://www.google.com/s2/favicons?domain=machbase.com&amp;sz=96" alt="Machbase" width="56" height="56"><br><strong>Machbase Neo</strong><br><sub>5 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/4paradigm.png?size=96" alt="OpenMLDB" width="56" height="56"><br><strong>OpenMLDB</strong><br><sub>3 TSDBs</sub></td>
    <td colspan="2" align="center"><img src="https://github.com/openGemini.png?size=96" alt="openGemini" width="56" height="56"><br><strong>openGemini</strong><br><sub>1 TSDB</sub></td>
  </tr>
</table>

## 📁 Repository Structure

```text
benchmark/
  registry.json          Package registry
  packages/              TSDB packages and QA pairs
scripts/
  evaluate.py            Evaluation entry point
src/
  tsdb_benchmark/        Evaluation implementation
```
