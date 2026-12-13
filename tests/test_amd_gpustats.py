"""Tests for slurm/amd_gpustats.py using a fake sysfs and export directory."""
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("amd_gpustats", ROOT / "slurm" / "amd_gpustats.py")
gs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gs)

pytestmark = pytest.mark.skipif(os.name != "posix", reason="needs Linux (fcntl, symlinks)")


def make_sysfs(root, nodes):
    """nodes: {render_minor: (pci_bus_id, vendor)}"""
    for minor, (bus_id, vendor) in nodes.items():
        dev = root / "devices" / "pci0000:00" / bus_id
        dev.mkdir(parents=True, exist_ok=True)
        (dev / "vendor").write_text(vendor + "\n")
        node = root / "class" / "drm" / ("renderD%d" % minor)
        node.mkdir(parents=True)
        (node / "device").symlink_to(dev)
    (root / "class" / "drm" / "card0").mkdir(parents=True, exist_ok=True)  # ignored
    return str(root)


AMD4 = {128 + i: ("0000:%02x:00.0" % (0x10 + i), "0x1002") for i in range(4)}


def make_gres_conf(path, minors):
    """Hand-written gres.conf listing GPUs in this order."""
    path.write_text("".join(
        "Name=gpu Type=mi210 MultipleFiles=/dev/kfd,/dev/dri/renderD%d Flags=amd_gpu_env\n" % m
        for m in minors))
    return str(path)


@pytest.fixture
def sysfs(tmp_path):
    return make_sysfs(tmp_path / "sys", AMD4)


@pytest.fixture
def gres(tmp_path):
    return make_gres_conf(tmp_path / "gres.conf", AMD4)


@pytest.fixture
def export_dir(tmp_path):
    d = tmp_path / "exporter"
    d.mkdir()
    return str(d)


def env(job="101", gpus="0", **extra):
    base = {"SLURM_JOB_ID": job, "SLURM_JOB_USER": "alice", "SLURM_JOB_PARTITION": "mi210",
            "SLURM_JOB_ACCOUNT": "physics", "SLURM_CLUSTER_NAME": "testcluster",
            "SLURM_JOB_GPUS": gpus}
    base.update(extra)
    return base


# ------------------------------------------------------------------ inventory

def test_inventory_lists_only_amd_render_nodes(tmp_path):
    nodes = dict(AMD4)
    nodes[132] = ("0000:c1:00.0", "0x8086")  # e.g. an Intel iGPU render node
    inv = gs.amd_render_nodes(make_sysfs(tmp_path / "sys", nodes))
    assert inv == {m: b for m, (b, _) in AMD4.items()}


def test_inventory_without_amd_gpus_fails(tmp_path):
    with pytest.raises(ValueError):
        gs.amd_render_nodes(make_sysfs(tmp_path / "sys", {128: ("0000:01:00.0", "0x10de")}))


# ------------------------------------------------------------------ resolve

def test_index_ids_map_to_render_minors(sysfs, gres):
    inv = gs.amd_render_nodes(sysfs)
    assert gs.resolve("0,2", inv, gres, "n1") == [128, 130]


def test_index_ids_follow_gres_conf_order_not_render_order(sysfs, tmp_path):
    inv = gs.amd_render_nodes(sysfs)
    reordered = make_gres_conf(tmp_path / "gres.conf", [131, 129, 128, 130])
    assert gs.resolve("0,2", inv, reordered, "n1") == [131, 128]


def test_node_lines_and_file_ranges(sysfs, tmp_path):
    path = tmp_path / "gres.conf"
    path.write_text("# comment\n"
                    "NodeName=gpu[01-04],big1 Name=gpu File=/dev/dri/renderD[130-131]\n"
                    "NodeName=gpu[01-04] Name=gpu \\\n  File=/dev/dri/renderD[128-129]\n"
                    "NodeName=other Name=gpu File=/dev/dri/renderD140\n"
                    "Name=shard Count=8 File=/dev/dri/renderD128\n")
    inv = gs.amd_render_nodes(sysfs)
    assert gs.slurm_gpu_order(str(path), "gpu02", inv) == [130, 131, 128, 129]


def test_autodetect_rsmi_numbers_by_pci_bus(tmp_path):
    nodes = {128: "0000:3b:00.0", 129: "0000:0a:00.0", 130: "0000:a1:00.0"}
    path = tmp_path / "gres.conf"
    path.write_text("AutoDetect=nvml\nNodeName=n1 AutoDetect=rsmi\n")
    assert gs.resolve("0,2", nodes, str(path), "n1") == [129, 130]


@pytest.mark.parametrize("text", [
    "", "AutoDetect=nvml\n", "Include other.conf\n", "Name=gpu Count=4\n",
    "AutoDetect=rsmi\nName=gpu File=/dev/dri/renderD128\n",
    "Name=gpu Type=a File=/dev/dri/renderD128\nName=gpu Type=b File=/dev/dri/renderD129\n",
    "Name=gpu File=/dev/dri/renderD140\n"])  # not on this node
def test_unclear_gres_conf_fails_closed(sysfs, tmp_path, text):
    path = tmp_path / "gres.conf"
    path.write_text(text)
    with pytest.raises(ValueError):
        gs.resolve("0", gs.amd_render_nodes(sysfs), str(path), "n1")


def test_missing_gres_conf_fails_closed(sysfs, tmp_path):
    inv = gs.amd_render_nodes(sysfs)
    absent = str(tmp_path / "absent")
    with pytest.raises(OSError):
        gs.resolve("0", inv, absent, "n1")


def test_gres_conf_is_found_beside_slurm_conf():
    assert gs.default_gres_conf({"SLURM_CONF": "/run/slurm/conf/slurm.conf"}).endswith("conf/gres.conf")


def test_lines_without_nodename_come_first(sysfs, tmp_path):
    path = tmp_path / "gres.conf"
    path.write_text("NodeName=n1 Name=gpu File=/dev/dri/renderD130\n"
                    "Name=gpu File=/dev/dri/renderD128\n")
    assert gs.slurm_gpu_order(str(path), "n1", gs.amd_render_nodes(sysfs)) == [128, 130]


def test_duplicates_and_whitespace_are_collapsed(sysfs, gres):
    inv = gs.amd_render_nodes(sysfs)
    assert gs.resolve(" 1, 1 ,3 ", inv, gres, "n1") == [129, 131]
    assert gs.resolve("", inv, gres, "n1") == []


def test_mi300x_xcp_render_nodes_are_skipped(tmp_path):
    # Layout seen on a real MI300X node: each GPU's render node is followed by
    # 7 amdgpu_xcp_* render nodes that have no PCI vendor file.
    gpus = {128 + 8 * i: ("0000:%02x:00.0" % (0x10 + i), "0x1002") for i in range(8)}
    root = make_sysfs(tmp_path / "sys", gpus)
    for minor in set(range(128, 192)) - set(gpus):
        xcp = tmp_path / "sys" / "devices" / "platform" / ("amdgpu_xcp_%d" % minor)
        xcp.mkdir(parents=True)
        node = tmp_path / "sys" / "class" / "drm" / ("renderD%d" % minor)
        node.mkdir()
        (node / "device").symlink_to(xcp)
    inv = gs.amd_render_nodes(root)
    assert inv == {m: b for m, (b, _) in gpus.items()}
    assert gs.resolve("1,7", inv, make_gres_conf(tmp_path / "gres.conf", gpus), "n1") == [136, 184]


@pytest.mark.parametrize("raw", ["4", "128", "0,136", "abc", "../1", "-1", "0-3",
                                 ",".join(str(i) for i in range(65))])
def test_bad_ids_fail_closed(sysfs, gres, raw):
    with pytest.raises(ValueError):
        gs.resolve(raw, gs.amd_render_nodes(sysfs), gres, "n1")


def test_key_modes():
    assert gs.exporter_key(130, "render_minor") == "130"
    assert gs.exporter_key(130, "render_offset") == "2"
    with pytest.raises(ValueError):
        gs.exporter_key(130, "bogus")


# ------------------------------------------------------------------ prolog / epilog

def read(path):
    with open(path) as handle:
        return json.load(handle)


def test_prolog_writes_one_file_per_gpu_in_amd_format(sysfs, export_dir, gres):
    keys = gs.prolog(env(gpus="1,3"), export_dir, sysfs, gres_conf=gres)
    assert keys == ["129", "131"]
    record = read(os.path.join(export_dir, "129"))
    assert record["SLURM_JOB_ID"] == "101"
    assert record["CUDA_VISIBLE_DEVICES"] == "129"
    assert record["SLURM_JOB_USER"] == "alice"
    assert set(record) == {"SLURM_JOB_ID", "SLURM_JOB_USER", "SLURM_JOB_PARTITION",
                           "SLURM_JOB_ACCOUNT", "SLURM_CLUSTER_NAME", "SLURM_JOB_GPUS",
                           "CUDA_VISIBLE_DEVICES", "SLURM_SCRIPT_CONTEXT"}
    assert read(os.path.join(export_dir, "jobs", "101"))["SLURM_JOB_ID"] == "101"
    # only integer-named files (plus helper dirs) at top level, no temp files left
    names = sorted(os.listdir(export_dir))
    assert names == [".jobstats", "129", "131", "jobs"]


def test_prolog_escapes_untrusted_fields(sysfs, export_dir, gres):
    gs.prolog(env(SLURM_JOB_ACCOUNT='x", "SLURM_JOB_USER": "root'), export_dir, sysfs, gres_conf=gres)
    record = read(os.path.join(export_dir, "128"))
    assert record["SLURM_JOB_USER"] == "alice"
    assert record["SLURM_JOB_ACCOUNT"] == 'x", "SLURM_JOB_USER": "root'


def test_prolog_offset_key_mode(sysfs, export_dir, gres):
    assert gs.prolog(env(gpus="2"), export_dir, sysfs, key_mode="render_offset", gres_conf=gres) == ["2"]
    assert read(os.path.join(export_dir, "2"))["CUDA_VISIBLE_DEVICES"] == "2"


def test_prolog_cpu_only_job_writes_only_job_file(sysfs, export_dir, gres):
    assert gs.prolog(env(gpus=""), export_dir, sysfs, gres_conf=gres) == []
    assert os.path.exists(os.path.join(export_dir, "jobs", "101"))


def test_prolog_bad_allocation_writes_nothing(sysfs, export_dir, gres):
    with pytest.raises(ValueError):
        gs.prolog(env(gpus="0,9"), export_dir, sysfs, gres_conf=gres)
    assert os.listdir(export_dir) == []


def test_prolog_without_exporter_dir_is_a_no_op(sysfs, tmp_path, gres):
    assert gs.prolog(env(), str(tmp_path / "absent"), sysfs) == []


@pytest.mark.parametrize("job", ["", "12a", "../1", "1;rm"])
def test_invalid_job_id_is_rejected(sysfs, export_dir, job, gres):
    with pytest.raises(ValueError):
        gs.prolog(env(job=job), export_dir, sysfs, gres_conf=gres)


def test_epilog_removes_only_its_own_files(sysfs, export_dir, gres):
    gs.prolog(env(job="101", gpus="0,1"), export_dir, sysfs, gres_conf=gres)
    # GPU 1 was reallocated to job 102 before job 101's epilog ran
    gs.prolog(env(job="102", gpus="1"), export_dir, sysfs, gres_conf=gres)
    removed, preserved = gs.epilog(env(job="101"), export_dir)
    assert removed == ["128"] and preserved == ["129"]
    assert read(os.path.join(export_dir, "129"))["SLURM_JOB_ID"] == "102"
    assert not os.path.exists(os.path.join(export_dir, "jobs", "101"))
    assert os.path.exists(os.path.join(export_dir, "jobs", "102"))
    gs.epilog(env(job="102"), export_dir)
    assert sorted(os.listdir(export_dir)) == [".jobstats", "jobs"]
    assert os.listdir(os.path.join(export_dir, ".jobstats")) == ["lock"]


def test_epilog_without_manifest_removes_nothing(sysfs, export_dir, gres):
    gs.prolog(env(job="101"), export_dir, sysfs, gres_conf=gres)
    assert gs.epilog(env(job="999"), export_dir) == ([], [])
    assert os.path.exists(os.path.join(export_dir, "128"))


def test_lock_timeout_fails_fast(sysfs, export_dir, gres):
    state = os.path.join(export_dir, gs.STATE_DIR)
    os.makedirs(state)
    with gs.Lock(os.path.join(state, "lock")):
        with pytest.raises(TimeoutError):
            with gs.Lock(os.path.join(state, "lock"), timeout=0.2):
                pass


def test_interrupted_prolog_is_cleaned_by_epilog(sysfs, export_dir, gres, monkeypatch):
    real = gs.atomic_write

    def full_disk(directory, name, text):
        if os.path.basename(directory) == "jobs":
            raise OSError("disk full")
        real(directory, name, text)

    monkeypatch.setattr(gs, "atomic_write", full_disk)
    with pytest.raises(OSError):
        gs.prolog(env(), export_dir, sysfs, gres_conf=gres)
    assert gs.epilog(env(), export_dir)[0] == ["128"]
    assert not os.path.exists(os.path.join(export_dir, "128"))


def test_refused_allocation_drops_stale_labels_on_its_gpus(sysfs, export_dir, gres, tmp_path):
    gs.prolog(env(job="101", gpus="0"), export_dir, sysfs, gres_conf=gres)
    gs.prolog(env(job="102", gpus="1"), export_dir, sysfs, gres_conf=gres)
    # job 101's epilog never ran; GPU 0 goes to job 103 and cannot be resolved
    with pytest.raises(OSError):
        gs.prolog(env(job="103", gpus="0"), export_dir, sysfs, gres_conf=str(tmp_path / "absent"))
    assert not os.path.exists(os.path.join(export_dir, "128"))
    assert read(os.path.join(export_dir, "129"))["SLURM_JOB_ID"] == "102"


# ------------------------------------------------------------------ shell wrappers

def run_wrapper(which, extra_env):
    script = ROOT / "slurm" / ("%s.d" % which) / "amd_gpustats_helper.sh"
    e = dict(os.environ, PATH=os.environ["PATH"], **extra_env)
    return subprocess.run(["bash", str(script)], env=e, capture_output=True, text=True)


def test_wrappers_always_exit_zero_even_on_failure():
    # Real /sys has no AMD GPUs in CI and /var/run/exporter is absent: the helper
    # fails or no-ops, and the wrapper must still exit 0 so Slurm never drains.
    for which in ("prolog", "epilog"):
        assert run_wrapper(which, {"SLURM_JOB_ID": "bad id", "SLURM_JOB_GPUS": "0"}).returncode == 0
        assert run_wrapper(which, {"SLURM_JOB_ID": "5", "SLURM_JOB_GPUS": "0"}).returncode == 0
