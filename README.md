# AVSA: Autonomous Video Surveillance Agents

AVSA is a training-free video anomaly detection system built from six cooperating agents. A YOLOv8 detector and SEA-RAFT optical flow run on every processed frame; their outputs are turned into a bounded threat score by robust motion statistics and Noisy-OR fusion; and only when an alert is confirmed does a language model write an incident report, which a rule-based verifier checks against the telemetry.

This repository contains the system (FastAPI backend, React dashboard), the benchmark code and every result file. The accompanying manuscript is not included.

## Where the results come from

| Result | Produced by | Stored in |
|---|---|---|
| Frame-level and pixel-wise results, ablation, alerts, latency | `backend/scripts/run_benchmarks.py` | `backend/results/benchmarks/`, `backend/results/scores/` |
| Degraded-image study | `run_benchmarks.py --perturb ...` | `backend/results/robustness/` |
| Incident-report audit | `backend/scripts/run_report_audit.py` | `backend/results/report_audit/` |
| Summary tables | `backend/scripts/make_tables.py` | `backend/results/RESULTS.md` |

No result is typed by hand. The full results are in [backend/results/RESULTS.md](backend/results/RESULTS.md).

## Benchmarks

| Dataset | Split used | Ground truth |
|---|---|---|
| UCSD Ped1 | all 36 test clips | frame intervals from `UCSDped1.m`; pixel masks for the 10 clips that ship them |
| UCSD Ped2 | all 12 test clips | frame intervals from `UCSDped2.m`; pixel masks for all clips |
| CUHK Avenue | all 21 test videos | per-frame masks from `testing_label_mask/*.mat` |

How to read the results:

- The system's hyperparameters were set while developing on UCSD Ped2 and on one CUHK Avenue video (test video 03). UCSD Ped1 and the other 20 Avenue videos were first run after the configuration was frozen, so they are the held-out evidence.
- "AVSA" uses a list of object classes that do not belong in a pedestrian zone (bicycle, car, motorcycle, bus, truck, skateboard). That list is prior knowledge about the scene. The "AVSA, motion only" rows show what the system does without it.
- Published learned detectors score higher than AVSA on these benchmarks. `RESULTS.md` also reports the ablations in which a component did not help.

## Repository layout

```
backend/
  agents/         vision, motion, behaviour, reasoning, report and alert agents
  core/           settings, database, live video pipeline
  api/            benchmark results API used by the dashboard
  evaluation/     dataset loaders, metrics, method and ablation definitions
  scripts/        download_datasets.sh, run_benchmarks.py, run_report_audit.py,
                  export_qualitative.py, make_tables.py
  tests/          unit and integration tests
  results/        result files behind every reported number
  sea_raft/       SEA-RAFT (Princeton VL), included as a git submodule
  main.py         FastAPI application
frontend/         React dashboard (upload, live player, incidents, benchmarks)
```

## Setup

Requirements: Linux, Python 3.12, Node 18+, an NVIDIA GPU with 6 GB of memory, `ffmpeg`.

```bash
git clone --recurse-submodules https://github.com/Muhammad-Usama13/autonomous-video-surveillance-agents.git
cd autonomous-video-surveillance-agents/backend
python -m venv venv && source venv/bin/activate
# install the PyTorch build that matches your CUDA runtime first (https://pytorch.org), then:
pip install -r requirements.txt
cp .env.example .env        # optional: add GEMINI_API_KEY for language-model reports
```

YOLOv8m and SEA-RAFT-M weights are downloaded on first use.

## Running the system

```bash
# terminal 1
cd backend && source venv/bin/activate && python main.py      # API on :8000

# terminal 2
cd frontend && npm install && npm run dev                     # dashboard on :5173
```

In the dashboard:

- **Upload Video** analyses your own footage and opens the live player with detections, alerts and reports.
- **Benchmarks** shows every published result, read from `backend/results/`. For any test clip you can plot the per-frame score against the official ground truth, **re-run the models on that clip** and compare with the published scores, **recompute the metrics** from the stored scores, and open the clip in the live player.
- **Incidents** and **Archive** list past alerts and sessions.

Without a Gemini key, reports are produced from a fixed template.

## Reproducing the results

```bash
cd backend && source venv/bin/activate
bash scripts/download_datasets.sh                 # about 1.6 GB from the dataset authors' pages

python -m unittest discover -s tests              # unit and integration tests

python scripts/run_benchmarks.py --datasets ped2 ped1 avenue          # main results and ablations
python scripts/run_benchmarks.py --datasets ped2 ped1 avenue --stride 3 --no-ablations
for p in gaussian_noise_s10 gaussian_noise_s25 low_light_035 camera_jitter_3px; do
  python scripts/run_benchmarks.py --datasets ped2 --perturb $p \
    --only "Farneback P99" "AVSA motion-only" "AVSA" "w/o MoL reliability"
done
python scripts/run_report_audit.py                # needs GEMINI_API_KEY; sends text telemetry only
python scripts/export_qualitative.py
python scripts/make_tables.py                     # rewrites results/RESULTS.md
```

On an RTX 4050 laptop GPU the main benchmark run takes roughly two hours, most of it on CUHK Avenue. Scores can differ in the third decimal place between GPUs because the detector runs in half precision.

## Limitations

- Evaluated on three single-scene pedestrian benchmarks. No multi-scene dataset (ShanghaiTech, UBnormal) and no violence dataset has been run.
- The rule-based report verifier checks timestamps, digit person counts, a fixed list of hazard words and the event name. It does not check directions, severity words, or counts written as words; the report audit in `RESULTS.md` measures these gaps.
- The live pipeline processes every third frame by default; benchmark numbers are reported for every frame and, separately, for every third frame.
- The system is decision support. It does not blur faces or anonymise footage; deployments must handle privacy separately.

## Third-party components

SEA-RAFT (Wang, Lipson, Deng, ECCV 2024) is included as a submodule under its own licence. YOLOv8 is used through the Ultralytics package (AGPL-3.0). UCSD Ped1/Ped2 and CUHK Avenue are downloaded from their authors and are not redistributed here.

## Citation

```bibtex
@article{usama2026avsa,
  title  = {AVSA: A Training-Free Multi-Agent Pipeline for Video Anomaly Detection with Rule-Checked Incident Reports},
  author = {Usama, Muhammad},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```
