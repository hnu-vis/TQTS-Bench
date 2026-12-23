# ⏱️ TQTS-Bench: A Multi-Syntax Benchmark for Text-to-Query over Time-Series Databases

🌐 [Project Page](https://tqts-bench.github.io/) · 📄 [Paper](https://arxiv.org/abs/2609.34783) · 🏆 [Leaderboard](https://tqts-bench.github.io/leaderboard.html) · 🤗 [Dataset](https://huggingface.co/datasets/TQTS-Bench/TQTS-Bench) · 📤 [Submit Results](https://tqts-bench.github.io/submit.html)

## 📰 News

- 🎉 **TQTS-Bench has been accepted at ICLR 2027!**
- **2026-09-28** — We released the [preprint](https://arxiv.org/abs/2609.34783) on arXiv.

## 📖 Overview

TQTS-Bench evaluates how well language models translate natural language questions into executable queries for time-series databases (TSDBs). For example, answering “What was the average CPU usage over the last hour?” requires a model to identify the right metric, interpret the time window, and express the aggregation in the target database’s query language.

The benchmark contains **6,125 question–answer pairs** across **97 real-world databases**, **23 query syntaxes**, and **22 application domains**. It covers four types of time-specific query intent.

### How we built the benchmark

1. **Database selection.** We screened public datasets for authenticity and schema complexity, then deployed 97 datasets across 23 database management systems.
2. **Question verification.** Two annotators independently wrote and ran queries for each question. Both had to confirm that the database could answer the question and that their results matched the proposed answer. An adjudicator reviewed unresolved cases.

Experts spent over **600 hours** on annotation and verification. See the [construction pipeline](https://tqts-bench.github.io/#pipeline) for details.

## 📊 Experimental Results

**Execution accuracy (EX)** is the percentage of questions for which the generated query returns the expected answer. Claude-Opus-5 achieved the highest overall EX among the evaluated models (**48.98%**). Humans achieved **87.34%** on a random 10% sample.

### Models

Models are ranked by overall EX. **Bold** marks the best model score in each column.

| Model | Easy | Medium | Hard | Overall |
|---|---:|---:|---:|---:|
| Human performance* | 95.71% | 85.52% | 81.94% | 87.34% |
| Claude-Opus-5 | 62.79% | **42.91%** | **41.92%** | **48.98%** |
| GPT-6-Sol | 62.74% | 40.63% | 35.38% | 46.38% |
| Gemini-3.7-Flash | **63.25%** | 37.68% | 32.92% | 44.65% |
| Kimi-K3 | 58.26% | 37.24% | 34.08% | 43.15% |
| GLM-5.3-Flash | 54.30% | 28.88% | 19.15% | 34.61% |
| Qwen3.8-Flash | 43.75% | 20.07% | 17.79% | 27.04% |
| DeepSeek-V4-Pro | 39.89% | 15.87% | 11.79% | 22.51% |

\* Human performance was evaluated on a randomly sampled 10% subset.

### Text-to-query methods

All six methods use GPT-4o-mini as the underlying model.

| Method | Overall EX |
|---|---:|
| OpenSearch-SQL | **6.27%** |
| DeepEye-SQL | 5.83% |
| DIN-SQL | 5.14% |
| RSL-SQL | 4.62% |
| PromCopilot | 0.69% |
| DAIL-SQL | 0.54% |

See the [live leaderboard](https://tqts-bench.github.io/leaderboard.html) for verified results and links to each method’s paper and code.

### Submit results

Include one final query per question, its package and question ID, the complete execution output, and a short description of your method and evaluation scope. Mark failed or skipped questions explicitly. Follow the [submission instructions](https://tqts-bench.github.io/submit.html) to have your results reviewed.

## 🗄️ Supported TSDBs

The counts below show how many databases run on each system. InfluxDB OSS v2 and InfluxDB 3 Core share one entry.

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

## 📚 Citation

```bibtex
@misc{lyu2026tqtsbenchmultisyntaxbenchmarktexttoquery,
      title={TQTS-Bench: A Multi-Syntax Benchmark for Text-to-Query over Time-Series Databases},
      author={Fei Lyu and Zhiyi Peng and Jiaming Liu and Yixuan Yang and Changjian Chen and Zhuo Tang and Jiapeng Zhang and Kenli Li},
      year={2026},
      eprint={2609.34783},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2609.34783},
}
```
