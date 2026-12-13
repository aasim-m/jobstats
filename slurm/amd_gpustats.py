#!/usr/bin/env python3
"""Slurm prolog/epilog helper that labels AMD GPU metrics with job info.

The AMD Device Metrics Exporter attaches job_id/job_user/... labels to a GPU's
metrics when a JSON file for that GPU exists in its Slurm directory (default
/var/run/exporter). It watches only files with integer names and keys each
file by the value of its CUDA_VISIBLE_DEVICES field, which it compares with a
GPU's PCIe bus ID, device name, DRM render ID or GPU index.

AMD's bundled hooks write SLURM_JOB_GPUS modulo 128 as that key, which is
correct only when render minors start at 128, are all AMD GPUs and follow the
exporter's GPU index order. This helper instead resolves each Slurm GPU to the
render node it really is (from sysfs) and fails closed on anything ambiguous,
so a job is never attributed to another job's GPU (compare jobstats issue #34).

Slurm's GPU IDs are positions in its own GPU list, whose order need not be the
render-node order. It is worked out from gres.conf, following Slurm's source:
  * File=/MultipleFiles= lines without AutoDetect: the order of the lines,
    except that all lines without NodeName= come before those with it;
  * AutoDetect=rsmi: RSMI index order, which ROCm SMI sorts by PCI address.
Anything else (both together, other AutoDetect plugins, several GPU types,
Include) is refused.

Seen on MI210, MI250 and MI300X nodes: render-node order (which HIP follows)
differs from amd-smi's GPU index (PCI bus order), so minor-128 names the wrong
GPU there; MI300X adds amdgpu_xcp_* render nodes with no vendor file (skipped),
leaving the GPUs at minors 128, 136, 144, ...

Provisional (verify on a real AMD node before production use):
  * the AutoDetect=rsmi order, taken from Slurm and ROCm SMI source and not
    yet checked on a node (partitioned GPUs not covered);
  * the exporter's DRM render ID is the full minor (128), read from the
    exporter and AMD SMI sources but not yet tested on a node; so keep the
    default --key render_minor. Avoid render_offset: small keys also match the
    exporter's GPU index lookup.
"""

import argparse
import errno
import fcntl
import json
import os
import re
import socket
import sys
import tempfile
import time

AMD_VENDOR = "0x1002"
RENDER_BASE = 128
MAX_GPUS = 64
LOCK_TIMEOUT = 2.0
STATE_DIR = ".jobstats"  # non-integer name: the exporter's watcher ignores it
SAFE_JOB_ID = re.compile(r"^[0-9]+$")
KEY_MODES = ("render_minor", "render_offset")


def amd_render_nodes(sysfs="/sys"):
    """Return {render_minor: pci_bus_id} for every AMD DRM render node."""
    drm = os.path.join(sysfs, "class", "drm")
    nodes = {}
    for name in os.listdir(drm):
        match = re.fullmatch(r"renderD([0-9]+)", name)
        if not match:
            continue
        device = os.path.join(drm, name, "device")
        try:
            with open(os.path.join(device, "vendor")) as handle:
                vendor = handle.read().strip().lower()
        except OSError:
            continue
        if vendor != AMD_VENDOR:
            continue
        bus_id = os.path.basename(os.path.realpath(device))
        if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bus_id):
            raise ValueError("unexpected PCI bus ID for %s" % name)
        nodes[int(match.group(1))] = bus_id
    if not nodes:
        raise ValueError("no AMD render nodes found")
    if len(nodes) > MAX_GPUS:
        raise ValueError("more than %d AMD render nodes" % MAX_GPUS)
    return nodes


def expand(spec):
    """Expand one Slurm bracket expression: "n[01-02,5]" -> n01, n02, n5."""
    match = re.fullmatch(r"([^\[\]]*)(?:\[([0-9,-]+)\]([^\[\]]*))?", spec)
    if not match:
        raise ValueError("unsupported name or file range %r" % spec)
    head, ranges, tail = match.groups()
    if ranges is None:
        return [head]
    names = []
    for part in ranges.split(","):
        low, _, high = part.partition("-")
        names.extend("%s%0*d%s" % (head, len(low), i, tail)
                     for i in range(int(low), int(high or low) + 1))
    return names


def slurm_gpu_order(path, node, nodes):
    """Render minors of this node's GPUs in Slurm index order, from gres.conf."""
    autodetect, local, plain, per_node, types = "", None, [], [], set()
    with open(path) as handle:
        text = handle.read().replace("\\\n", " ")
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line.lower().startswith("include"):
            raise ValueError("Include in %s is not supported" % path)
        keys = {k.lower(): v for k, v in (t.split("=", 1) for t in line.split() if "=" in t)}
        if "nodename" in keys:
            names = re.findall(r"[^,\[]+(?:\[[^\]]*\])?[^,\[]*", keys["nodename"])
            if not any(node in expand(name) for name in names):
                continue
        if "autodetect" in keys:
            if "nodename" in keys:
                local = keys["autodetect"].lower()
            else:
                autodetect = keys["autodetect"].lower()
        if keys.get("name", "").lower() != "gpu":
            continue
        types.add(keys.get("type"))
        spec = keys.get("file") or keys.get("multiplefiles")
        if not spec:
            raise ValueError("a GPU line in %s names no device file" % path)
        minors = [int(m) for part in re.split(r",(?![^\[]*\])", spec) for name in expand(part)
                  for m in re.findall(r"renderD([0-9]+)", name)]
        if not minors:
            raise ValueError("a GPU line in %s names no render node" % path)
        # Slurm reads every Name= line before any NodeName= line (gres.c)
        (per_node if "nodename" in keys else plain).extend(minors)
    mode = local if local is not None else autodetect
    files = plain + per_node
    if len(types) > 1:
        raise ValueError("several GPU types in %s: Slurm's order is unknown" % path)
    if files and mode in ("", "off"):
        order = files
    elif not files and mode == "rsmi":
        order = sorted(nodes, key=nodes.get)
    else:
        raise ValueError("cannot tell Slurm's GPU order from %s" % path)
    if len(set(order)) != len(order) or len({nodes.get(m) for m in order}) != len(order):
        raise ValueError("%s does not match this node's AMD render nodes" % path)
    return order


def resolve(raw, nodes, gres_conf, node):
    """Map Slurm GPU IDs to AMD render minors, failing closed when unsure.

    The IDs are positions in Slurm's GPU list (see slurm_gpu_order); every GPU
    used must be an AMD render node, otherwise the mapping is refused.
    """
    tokens = list(dict.fromkeys(t for t in re.split(r"[,\s]+", raw or "") if t))
    if not tokens:
        return []
    if len(tokens) > MAX_GPUS:
        raise ValueError("more than %d GPU identifiers" % MAX_GPUS)
    if not all(t.isdecimal() for t in tokens):
        raise ValueError("unrecognized GPU identifier")
    ids = [int(t) for t in tokens]
    order = slurm_gpu_order(gres_conf, node, nodes)
    if max(ids) >= len(order):
        raise ValueError("Slurm GPU index %d exceeds the %d GPUs in %s"
                         % (max(ids), len(order), gres_conf))
    minors = [order[i] for i in ids]
    if any(m not in nodes for m in minors):
        raise ValueError("%s does not match this node's AMD render nodes" % gres_conf)
    return minors


def exporter_key(minor, mode):
    if mode == "render_minor":
        return str(minor)
    if mode == "render_offset":
        return str(minor - RENDER_BASE)
    raise ValueError("unknown key mode %r" % mode)


class Lock(object):
    """Short exclusive lock; raises TimeoutError instead of blocking a job."""

    def __init__(self, path, timeout=LOCK_TIMEOUT):
        self.path, self.timeout, self.handle = path, timeout, None

    def __enter__(self):
        self.handle = open(self.path, "a")
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except OSError as err:
                if err.errno not in (errno.EAGAIN, errno.EACCES) or time.monotonic() > deadline:
                    self.handle.close()
                    raise TimeoutError("lock %s not acquired" % self.path)
                time.sleep(0.05)

    def __exit__(self, *exc):
        self.handle.close()


def atomic_write(directory, name, text):
    """Write via a hidden temp file and rename, so readers never see a partial file."""
    fd, temp = tempfile.mkstemp(prefix=".tmp.", dir=directory)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
        os.chmod(temp, 0o644)
        os.replace(temp, os.path.join(directory, name))
    except BaseException:
        if os.path.exists(temp):
            os.unlink(temp)
        raise


def job_record(env, key):
    """The JSON fields AMD's exporter reads (same names as AMD's own prolog)."""
    return {
        "SLURM_JOB_ID": env.get("SLURM_JOB_ID", ""),
        "SLURM_JOB_USER": env.get("SLURM_JOB_USER", ""),
        "SLURM_JOB_PARTITION": env.get("SLURM_JOB_PARTITION", ""),
        "SLURM_JOB_ACCOUNT": env.get("SLURM_JOB_ACCOUNT", ""),
        "SLURM_CLUSTER_NAME": env.get("SLURM_CLUSTER_NAME", ""),
        "SLURM_JOB_GPUS": env.get("SLURM_JOB_GPUS", ""),
        "CUDA_VISIBLE_DEVICES": key,
        "SLURM_SCRIPT_CONTEXT": env.get("SLURM_SCRIPT_CONTEXT", ""),
    }


def default_gres_conf(env):
    """gres.conf sits beside slurm.conf, also in a configless node's cache."""
    return os.path.join(os.path.dirname(env.get("SLURM_CONF") or "/etc/slurm/slurm.conf"),
                        "gres.conf")


def node_name(env):
    return env.get("SLURMD_NODENAME") or socket.gethostname().split(".")[0]


def _job_id(env):
    job_id = env.get("SLURM_JOB_ID", "")
    if not SAFE_JOB_ID.fullmatch(job_id):
        raise ValueError("missing or invalid SLURM_JOB_ID")
    return job_id


def _read_owner(path):
    try:
        with open(path) as handle:
            return json.load(handle).get("SLURM_JOB_ID")
    except (OSError, ValueError, AttributeError):
        return None


def _drop_stale(export_dir, job_id, raw):
    """Remove other jobs' labels on this job's GPUs, after a failed prolog.

    Slurm has just given these GPU IDs to this job, so such a label is stale.
    """
    mine = set(re.findall(r"[0-9]+", raw))
    keys = [k for k in os.listdir(export_dir) if k.isdecimal()]
    if not mine or not keys:
        return
    state = os.path.join(export_dir, STATE_DIR)
    os.makedirs(state, mode=0o755, exist_ok=True)
    with Lock(os.path.join(state, "lock")):
        for key in keys:
            path = os.path.join(export_dir, key)
            try:
                with open(path) as handle:
                    record = json.load(handle)
                owner, held = record["SLURM_JOB_ID"], record["SLURM_JOB_GPUS"]
                if owner != job_id and mine & set(re.findall(r"[0-9]+", held)):
                    os.unlink(path)
            except (OSError, ValueError, KeyError, TypeError):
                continue  # not a label this helper can read


def prolog(env, export_dir, sysfs="/sys", key_mode="render_minor", gres_conf=None):
    """Write a cleanup manifest and one exporter file per allocated AMD GPU.

    Returns the list of keys written. All GPUs are resolved before anything is
    written. On failure, earlier jobs' labels on these GPUs are removed.
    """
    job_id = _job_id(env)
    if not os.path.isdir(export_dir):
        return []  # exporter not installed on this node
    raw = env.get("SLURM_JOB_GPUS", "")
    try:
        keys = []
        if raw.strip(", "):
            keys = [exporter_key(m, key_mode)
                    for m in resolve(raw, amd_render_nodes(sysfs),
                                     gres_conf or default_gres_conf(env), node_name(env))]
        state = os.path.join(export_dir, STATE_DIR)
        os.makedirs(state, mode=0o755, exist_ok=True)
        with Lock(os.path.join(state, "lock")):
            # manifest first, so the epilog can clean up an interrupted prolog
            atomic_write(state, "job-%s.list" % job_id, "".join(k + "\n" for k in keys))
            for key in keys:
                atomic_write(export_dir, key, json.dumps(job_record(env, key)) + "\n")
            # One file per job (GPU or not) for the exporter's workload cgroup metrics.
            jobs = os.path.join(export_dir, "jobs")
            os.makedirs(jobs, mode=0o755, exist_ok=True)
            atomic_write(jobs, job_id, json.dumps(job_record(env, ",".join(keys))) + "\n")
    except (OSError, ValueError):
        _drop_stale(export_dir, job_id, raw)
        raise
    return keys


def epilog(env, export_dir):
    """Remove only the files this job's prolog wrote and still owns."""
    job_id = _job_id(env)
    state = os.path.join(export_dir, STATE_DIR)
    manifest = os.path.join(state, "job-%s.list" % job_id)
    removed, preserved = [], []
    if not os.path.isdir(state):
        return removed, preserved
    with Lock(os.path.join(state, "lock")):
        if not os.path.exists(manifest):
            return removed, preserved  # no broad cleanup without a manifest
        with open(manifest) as handle:
            keys = [line.strip() for line in handle if line.strip()]
        for key in keys:
            if not key.isdecimal():
                continue
            path = os.path.join(export_dir, key)
            owner = _read_owner(path)
            if owner == job_id:
                os.unlink(path)
                removed.append(key)
            elif owner is not None:
                preserved.append(key)  # GPU already relabelled for a newer job
        job_file = os.path.join(export_dir, "jobs", job_id)
        if _read_owner(job_file) == job_id:
            os.unlink(job_file)
        os.unlink(manifest)
    return removed, preserved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("action", choices=("prolog", "epilog", "resolve"))
    parser.add_argument("--export-dir", default="/var/run/exporter")
    parser.add_argument("--sysfs", default="/sys")
    parser.add_argument("--gres-conf", help="default: gres.conf beside slurm.conf")
    parser.add_argument("--key", choices=KEY_MODES, default="render_minor")
    args = parser.parse_args(argv)
    env = dict(os.environ)
    if args.action == "resolve":
        nodes = amd_render_nodes(args.sysfs)
        for minor in resolve(env.get("SLURM_JOB_GPUS", ""), nodes,
                             args.gres_conf or default_gres_conf(env), node_name(env)):
            print(exporter_key(minor, args.key), "renderD%d" % minor, nodes[minor])
    elif args.action == "prolog":
        print(" ".join(prolog(env, args.export_dir, args.sysfs, args.key, args.gres_conf)))
    else:
        removed, preserved = epilog(env, args.export_dir)
        if preserved:
            print("preserved files now owned by other jobs: %s" % ",".join(preserved),
                  file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
