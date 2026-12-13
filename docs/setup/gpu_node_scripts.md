# GPU Job Statistics

This page covers NVIDIA GPUs first; see [AMD GPUs](#amd-gpus) for AMD Instinct GPUs.

NVIDIA GPU metrics are collected by the <a href="https://github.com/plazonic/nvidia_gpu_prometheus_exporter" target="_blank">Jobstats GPU exporter</a> which was based on the [exporter by Rohit Agarwal](https://github.com/mindprince/nvidia_gpu_prometheus_exporter). The main local changes were to add the handling of Multi-Instance GPUs (MIG) and additional jobid label. The table below lists all of the collected GPU fields.

| Name | Description | Type |
| ---- | ----------- | ---- |
| `nvidia_gpu_duty_cycle` | GPU utilization | gauge |
| `nvidia_gpu_memory_total_bytes` | Total memory of the GPU device in bytes | gauge |
| `nvidia_gpu_memory_used_bytes`  | Memory used by the GPU device in bytes  | gauge |
| `nvidia_gpu_num_devices`        | Number of GPU devices gauge | gauge |
| `nvidia_gpu_power_usage_milliwatts` | Power usage of the GPU device in milliwatts | gauge |
| `nvidia_gpu_temperature_celsius`    | Temperature of the GPU device in Celsius | gauge |
| `nvidia_gpu_jobId` | JobId number of a job currently using this GPU as reported by Slurm (no longer used)| gauge |
| `nvidia_gpu_jobUid` | UID number of user running jobs on this GPU (no longer used)| gauge |

!!! note

    The approach described here is not appropriate for clusters that allow for GPU sharing (e.g., sharding).


# GPU Job Ownership Helper

In order to correctly track which GPU is assigned to which `jobid`, we use Slurm prolog and epilog scripts to create files in `/run/gpustat`. These files are named either after GPU ordinal number (0, 1, ...) or, in the case of Multi-Instance GPUs (MIG), MIG-UUID. These files contain the space-separated `jobid` and `UID` number of the user, for example:

```
$ cat /run/gpustat/MIG-265a219d-a49f-578a-825d-222c72699c16
45916256 262563
```

These two scripts can be found in the `slurm` directory of the <a href="https://github.com/PrincetonUniversity/jobstats/tree/main/slurm" target="_blank">Jobstats GitHub repository</a>. For example, `slurm/epilog.d/gpustats_helper.sh` could be installed as `/etc/slurm/epilog.d/gpustats_helper.sh` and `slurm/prolog.d/gpustats_helper.sh` as `/etc/slurm/prolog.d/gpustats_helper.sh` with these `slurm.conf` statements:

```
Prolog=/etc/slurm/prolog.d/*.sh
Epilog=/etc/slurm/epilog.d/*.sh
```

For efficiency and simplicity, `JobId` and `jobUid` are collected from files in either `/run/gpustat/UUID-OF-THE-GPU` (e.g. `/run/gpustat/GPU-03aa20a1-2e97-d125-629d-fd4e5734553f`) or `/run/gpustat/0` (for GPU 0), `/run/gpustat/1` (for GPU 1), and so on. For example:

```
$ cat /run/gpustat/0
247609 223456
```

In the above, the first number is the `jobid` and the second is the `UID` number of the owning user. These are created with Slurm `prolog.d` and `epilog.d` scripts that can be found in the <a href="https://github.com/PrincetonUniversity/jobstats/tree/main/slurm" target="_blank">Jobstats GitHub repository</a>.

# GPU Ownership Caveats

Depending on your Slurm gres configuration you may need to change either prolog/epilog scripts or `gres.conf` in order to match correctly GPUs to jobs running on them. The problem is in the difference between GPU ordinal number and its minor number. The Slurm file `gres.conf` can make `CUDA_VISIBLE_DEVICES` in prolog/epilog scripts be the (recommended) ordinal number, the minor number or even something entirely different.

The ordinal number corresponds to the order of how GPUs are displayed in the nvidia-smi output where they are sorted by their PCI/BUS-id number (lowest one is #0, and so on). This is also the number you have to use in `CUDA_VISIBLE_DEVICES` or as a parameter to `nvidia-smi -i` option.

A GPU minor number corresponds to its `/dev/nvidiaX` number. One way to see GPU minor numbers would be to run the following:

```
# grep 'Device Minor' /proc/driver/nvidia/gpus/*/information
/proc/driver/nvidia/gpus/0000:07:00.0/information:Device Minor: 	 2
/proc/driver/nvidia/gpus/0000:0b:00.0/information:Device Minor: 	 3
/proc/driver/nvidia/gpus/0000:48:00.0/information:Device Minor: 	 0
/proc/driver/nvidia/gpus/0000:4c:00.0/information:Device Minor: 	 1
/proc/driver/nvidia/gpus/0000:88:00.0/information:Device Minor: 	 6
/proc/driver/nvidia/gpus/0000:8b:00.0/information:Device Minor: 	 7
/proc/driver/nvidia/gpus/0000:c8:00.0/information:Device Minor: 	 4
/proc/driver/nvidia/gpus/0000:cb:00.0/information:Device Minor: 	 5
```

The above is the output from a GPU node where ordinal number does not match its GPU minor number and where GPU#0 is `/dev/nvidia2` and *not* `/dev/nvidia0`.

How can this cause a problem and incorrect stats? Let's assume a job that requests a single GPU and slurm allocates it the GPU#0, on a node where ordinal!=minor, as illustrated above.

If you configured your GPU nodes with gres.conf that contains `AutoDetect=nvml` slurm will, through its use of nvidia libraries, give you the GPU with PCI-ID `0000:07:00.0` with ordinal number 0 and `/dev/nvidia2` device. In `/etc/slurm/prolog/epilog` scripts `CUDA_VISIBLE_DEVICES` is set to 0 and `nvidia-smi -i 0` will fetch the correct UUID and therefore properly set the `/run/gpustat/0` and `/run/gpustat/GPU-UUID` files. User's job will be given access (via devices cgroup) to the `/dev/nvidia2` - so everything matches and therefore status will match the actual utilization.

On the other hand, when gres.conf is configured as follows:

```
Name=gpu Type=a100 Count=8 File=/dev/nvidia[0-7]
```

slurm will assume that GPU#0 is `/dev/nvidia0` (GPU#1 is `/dev/nvidia1`, ...).  In `/etc/slurm/prolog/epilog` scripts slurm will still set `CUDA_VISIBLE_DEVICES` to 0 but now as far as `nvidia-smi -i 0` that's actually the GPU with `/dev/nvidia2` which will not match what the user will be given access to in the job (`/dev/nvidia0`). Hence the incorrect data collection.

One obvious fix would be to stick with `AutoDetect=nvml`. Another would be to not attempt to use UUID's for data collection, that is to remove

```bash
  if [ "${i:0:3}" != "MIG" ]; then
    UUID="`/usr/bin/nvidia-smi --query-gpu=uuid --format=noheader,csv -i $i`"
    echo $SLURM_JOB_ID $SLURM_JOB_UID > "$DEST/$UUID"
  fi
```

which will make it rely only on the numbers in `CUDA_VISIBLE_DEVICES`. Note that this relies on using a recent version of our `nvidia_gpu_exporter` that defaults to using minor numbers in `/run/gpustats`.

You could also set `gres.conf` by hand correctly:

```
Name=gpu Type=a100 Count=8 File=/dev/nvidia2,/dev/nvidia3,/dev/nvidia0,/dev/nvidia1,/dev/nvidia6,/dev/nvidia7,/dev/nvidia4,/dev/nvidia5
```

Finally, assuming `File=/dev/nvidia[0-7]` config (so use of minor numbers) you can figure out the ordinal number in the script, e.g.:

```bash
#!/bin/bash
DEST=/run/gpustat
[ -e $DEST ] || mkdir -m 755 $DEST
for i in ${GPU_DEVICE_ORDINAL//,/ } ${CUDA_VISIBLE_DEVICES//,/ }; do
  if [ "${i:0:3}" != "MIG" ]; then
    PCI_ID=`egrep "Device Minor:[[:space:]]+${i}$" /proc/driver/nvidia/gpus/*/information|cut -d/ -f6`
    UUID=`/usr/bin/nvidia-smi --query-gpu=uuid --format=noheader,csv -i $PCI_ID`
    INDEX=`/usr/bin/nvidia-smi --query-gpu=index --format=noheader,csv -i $PCI_ID`
    echo $SLURM_JOB_ID $SLURM_JOB_UID > "$DEST/$INDEX"
    echo $SLURM_JOB_ID $SLURM_JOB_UID > "$DEST/$UUID"
  else
  echo $SLURM_JOB_ID $SLURM_JOB_UID > $DEST/$i
  fi
done
exit 0
```

# AMD GPUs

With `GPU_METRICS_EXPORTER = "AMD_DME"` (see [detailed GPU metrics](detailed_gpu_metrics.md)), jobstats finds a job's GPUs by the `job_id` label of the <a href="https://github.com/ROCm/device-metrics-exporter" target="_blank">AMD Device Metrics Exporter</a>. The exporter reads it from one file per GPU in `/var/run/exporter`, which a Slurm prolog writes and an epilog removes. Omnistat does not need these scripts.

## Why not the scripts that come with the exporter?

The exporter's `slurm-prolog.sh` (checked in v1.5.1) names each file after Slurm's GPU number, modulo 128, and the exporter reads that name as its own GPU number. Slurm numbers GPUs in `gres.conf` order, while the exporter's `gpu_id` follows PCI bus order. Where the two differ, a job is labelled on GPUs it does not have, and jobstats reports another job's usage (the AMD form of the [ownership caveat](#gpu-ownership-caveats) above). Jobs that take a whole node are not affected.

The scripts below instead find the render node (`/dev/dri/renderD*`) of each GPU from `gres.conf` and `/sys`, and name the files after it.

## Installation

The scripts need `python3` on the GPU nodes. From the `slurm` directory of the Jobstats repository:

```bash
install -m 755 amd_gpustats.py /etc/slurm/amd_gpustats.py
install -m 755 prolog.d/amd_gpustats_helper.sh /etc/slurm/prolog.d/amd_gpustats_helper.sh
install -m 755 epilog.d/amd_gpustats_helper.sh /etc/slurm/epilog.d/amd_gpustats_helper.sh
```

The two helpers look for `amd_gpustats.py` one directory above their own. Set in `slurm.conf`:

```
PrologFlags=Alloc
Prolog=/etc/slurm/prolog.d/*.sh
Epilog=/etc/slurm/epilog.d/*.sh
```

Remove the exporter's own Slurm scripts if they are installed; running both gives wrong labels. `/var/run/exporter` must exist on the node and be the directory the exporter watches (mount it into the exporter's container). Where it is missing, the scripts do nothing.

## Supported `gres.conf`

The scripts need to know the order in which Slurm numbers the GPUs. They accept either:

- GPU lines with `File=` or `MultipleFiles=` naming each GPU's render node, for example `Name=gpu Type=mi210 MultipleFiles=/dev/kfd,/dev/dri/renderD128`. Lines may be in any order.
- `AutoDetect=rsmi` with no GPU lines. The order used here (PCI bus order) comes from the Slurm and ROCm SMI source and has not been checked on a node.

Anything else is refused: several GPU types on one node, `Include`, other `AutoDetect` plugins, or `AutoDetect` together with device files. A job is then left unlabelled rather than labelled wrongly, and the reason goes to syslog under `jobstats-amd-gpustats-prolog`. The scripts never drain a node. Partitioned GPUs (e.g. CPX mode on MI300) have not been tested.

## Checking a node

Test one node before installing everywhere. In a shell on the node, this shows how Slurm GPU numbers 0 and 1 resolve to render nodes and PCI addresses:

```bash
SLURM_JOB_GPUS=0,1 python3 /etc/slurm/amd_gpustats.py resolve
```

Then run a job on one GPU that keeps it busy, on a node with other GPUs idle. In the output of the exporter's `/metrics`, the job's `job_id` should be on the `gpu_gfx_activity` series that shows the load.
