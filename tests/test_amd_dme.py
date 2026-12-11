"""Tests for GPU_METRICS_EXPORTER = "AMD_DME" (AMD Device Metrics Exporter).

Reuses the fake sacct/Prometheus from test_omnistat.py, answering DME metrics
with series labelled by gpu_id; values are made up. Metric names and units
follow real DME output.
"""
import pytest
import config as c
from output_formatters import ClassicOutput
import tests.test_omnistat as omnistat
from tests.test_omnistat import CLUSTER, GIB, JOBID, NODE, OMNISTAT_GPU_METRICS, gpu_queries, make_job

SHIPPED_GPU_METRICS = c.GPU_METRICS
JOB = f"{{cluster='{CLUSTER}',job_id='{JOBID}'}}"
DME_VALUES = [("gpu_used_vram", str(8 * GIB)),
              ("gpu_total_vram", str(64 * GIB)),
              ("gpu_gfx_activity", "62.5"),
              ("gpu_umc_activity", "0.25"),
              ("gpu_energy_consumed", "300000"),
              ("gpu_junction_temperature", "70")]
omnistat_payload = omnistat.prom_payload


def dme_payload(query):
    value = next((v for k, v in DME_VALUES if k in query), None)
    if value is None:  # CPU (cgroup) queries
        return omnistat_payload(query)
    return [{"metric": {"instance": f"{NODE}:5000", "gpu_id": g}, "value": [0, value]}
            for g in ("0", "1")]


@pytest.fixture(autouse=True)
def dme_prometheus(monkeypatch):
    monkeypatch.setattr(c, "GPU_METRICS_EXPORTER", "AMD_DME")
    monkeypatch.setattr(c, "GPU_METRICS", OMNISTAT_GPU_METRICS)
    monkeypatch.setattr(omnistat, "prom_payload", dme_payload)


@pytest.fixture
def dme_job(mocker):
    return make_job(mocker)


def test_dme_queries_select_the_job_per_gpu(dme_job):
    _, queries = dme_job
    gpu = gpu_queries(queries)
    assert len(gpu) == 6  # 3 basic + 3 detailed
    for q in gpu:
        assert JOB in q, q
        assert "rmsjob_info" not in q and "nvidia" not in q


def test_dme_vram_mib_converted_to_bytes(dme_job):
    _, queries = dme_job
    assert f"max_over_time((max without(kfd_process_id) (gpu_used_vram{JOB} * 1048576))[3600s:])" in queries
    assert f"max_over_time((max without(kfd_process_id) (gpu_total_vram{JOB} * 1048576))[3600s:])" in queries


def test_dme_power_from_energy_counter(dme_job):
    stats, _ = dme_job
    q = stats.gpu_metric_query_string("power_usage_milliwatts", "avg_over_time")
    window = 4 * c.SAMPLING_PERIOD
    assert q == ("avg_over_time((max without(kfd_process_id) (rate(gpu_energy_consumed{{cluster='{cluster}',job_id='{jobid}'}}"
                 f"[{window}s]) / 1000))" + "[{diff}s:])")


def test_dme_dram_is_a_fraction_like_nvml(dme_job):
    stats, _ = dme_job
    q = stats.gpu_metric_query_string("dram_bw_util_percent", "avg_over_time")
    assert q.startswith("avg_over_time((max without(kfd_process_id) (gpu_umc_activity{{cluster='{cluster}',job_id='{jobid}'}} / 100))")


def test_dme_series_parsed_per_gpu_id(dme_job):
    stats, _ = dme_job
    node = stats.sp_node[NODE]
    assert node["gpu_total_memory"] == {"0": 64 * GIB, "1": 64 * GIB}
    assert node["gpu_used_memory"] == {"0": 8 * GIB, "1": 8 * GIB}
    assert stats.gpu_util__node_util_index == [(NODE, 62.5, "0"), (NODE, 62.5, "1")]
    by_name = {gm.name: gm for gm in stats.detailed_gpu_metrics}
    assert by_name["Power"].node_value_index == [(NODE, 300.0, "0"), (NODE, 300.0, "1")]  # W
    assert by_name["Temp"].node_value_index == [(NODE, 70, "0"), (NODE, 70, "1")]


def test_dme_report_shows_gpu_memory(dme_job):
    stats, _ = dme_job
    report = ClassicOutput(stats).output(no_color=True)
    assert f"{NODE} (GPU 0): 8.0GB/64GB (12.5%)" in report
    assert f"{NODE} (GPU 1): 62.5%" in report


def test_dme_unknown_metric_is_rejected(dme_job):
    stats, _ = dme_job
    with pytest.raises(SystemExit):
        stats.gpu_metric_query_string("sm_util_percent", "avg_over_time")


def test_dme_works_with_the_shipped_gpu_metrics(mocker, monkeypatch):
    monkeypatch.setattr(c, "GPU_METRICS", SHIPPED_GPU_METRICS)
    stats, queries = make_job(mocker)
    assert len(gpu_queries(queries)) == 6  # 3 basic + DRAM BW, Power, Temp
    assert "GPU Power Usage per node" in ClassicOutput(stats).output(no_color=True)


def test_dme_job_without_gpus_sends_no_gpu_queries(mocker):
    stats, queries = make_job(mocker, gres="")
    assert stats.gpus == 0
    assert gpu_queries(queries) == []
