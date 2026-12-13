#!/bin/bash
# CPU-only unit tests. Dummy endpoints on localhost: nothing here may call a real API.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
export JUDGE_PROVIDER=openai JUDGE_BASE_URLS=http://127.0.0.1:9/v1 JUDGE_API_KEY=unused OPENAI_API_KEY=unused
export ANSWER_PROVIDER=openai ANSWER_BASE_URLS=http://127.0.0.1:9/v1 ANSWER_MODEL=unused ANSWER_API_KEY=unused OPENAI_BASE_URL=http://127.0.0.1:9/v1
export PYTHONPATH=$PWD/src/src/verl:$PWD/src/src:$PWD/src:$PWD
[[ $# -eq 0 ]] && set -- selector_pipeline.tests.test_date_normalizer selector_pipeline.tests.test_merge selector_pipeline.tests.test_signals selector_pipeline.tests.test_pipeline
exec /nfs/roberts/project/cpsc4880/cpsc4880_hw627/envs/rema/bin/python -m unittest "$@"
