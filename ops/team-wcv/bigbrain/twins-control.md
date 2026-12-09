# Twins inference switch

From BMBP, use the installed `exo-twins` command:

```sh
exo-twins status
exo-twins off --dry-run
exo-twins off
exo-twins on
```

`off` stops inference on both Twins, including any active request, and disables
automatic startup persistently across login and reboot. It disables the EXO
worker, reconnect guard, SMBP dock gate, and SMBPT Laguna fallback watcher and
server. Controllers stop before workers. SMBPT goes first so its watcher does
not load Laguna as SMBP leaves. Studio and Spark services are unaffected.

This uses launchd's per-user disabled overrides, not edits to the launch plists,
RDMA, model files, context windows, power settings or network configuration.
Stopping EXO also removes its associated caffeinate process.

`on` restores the enablement recorded before the first `off`. Existing manual
maintenance disables are preserved. SMBP's dock gate resumes its existing AC
power/Thunderbolt rule; SMBPT's fallback watcher resumes its existing rule.
Give the gates up to two minutes. This restores startup policy; it does not
promise that a model is already loaded or inference-ready.

Run `status` to inspect both the saved mode and actual loaded/disabled state of
every managed job. With no prior `off`, `on` leaves the existing policy alone.
The command contacts the Twins through the operator's existing `smbp`/`smbpt`
SSH aliases using noninteractive authentication, overriding their `.local`
hostname with the existing `wc-smbp.taile43e67.ts.net` and
`wc-smbpt.taile43e67.ts.net` names. This avoids slow mDNS resolution after sleep;
it affects operator SSH only, never EXO/RDMA traffic. An unreachable host produces a
nonzero exit; it cannot be disabled remotely until it is reachable. Other host
results remain visible. Retry `off` after reconnecting to finish a partial stop.

The original policy is retained at `~/.config/exo/twins-control.json` on each
Twin until a successful resume. A local lock prevents concurrent controls.
Repeated `off` never replaces that original snapshot. Failed operations retain
the snapshot for retry; inspect `status` before recovering. Do not remove the
snapshot to work around a changed job inventory. No privileged files are used.

After `bootout`, the controller waits up to 30 seconds for launchd to remove the
job before verifying shutdown. A successful `bootout` can otherwise briefly
leave `loaded:true` and produce a false incomplete-shutdown report.

Install a reviewed copy of `twins_control.py` in a durable release directory on
the operator Mac and link it as `~/.local/bin/exo-twins`. It sends its own source
to `/usr/bin/python3` over SSH, so no worker daemon installation is needed.
The hidden `--local` mode refuses any hostname other than wc-smbp/wc-smbpt.

## A Twin that is also a CI host

SMBPT is a lid-closed MacBook and a local CI/build host. EXO's caffeinate was the
only thing keeping it awake, so with inference off it slept every few minutes,
dropped off the tailnet and fell out of CI dispatch. Where
`~/Library/LaunchAgents/com.teamwcv.ci-host.keepawake.plist` is installed (SMBPT
only, from the Tooling repo; SMBP is a laptop and never gets it), the same switch
owns that keep-awake:

- `off` enables and starts the keep-awake before any EXO job stops, so the host
  is never left without a sleep assertion.
- `on` disables and stops it only after EXO is loaded again and holds its own
  caffeinate. If the restored policy leaves EXO off, or a dock gate has not yet
  loaded it, the keep-awake stays on; a later `on` with no pause to undo hands it
  back once EXO is running.
- `status` reports it as `ci_host_keepawake`.

The keep-awake is not part of the pause record, so `on` still restores exactly
the enablement recorded before the first `off`. It only prevents system sleep on
AC power (`caffeinate -s`); it never changes pmset settings. Each CI job also
holds its own sleep assertion while it runs (team-wcv/.github `ci-dispatch.sh`),
which covers hosts that are awake when the job starts but cannot wake one that is
already asleep.

### No NAS mounts on SMBPT

SMBPT keeps no wc-nas shares mounted, whether Twins is `on` or `off`. The NFS
shares mount `hard`, so once one goes stale, anything that touches `/Volumes`
waits forever. In December 2026 that hung CI builds there for days: an artifact
upload `mkdir` sat stuck from Dec 2 until Dec 9, and Xcode build plugins froze
at the same step. What keeps it that way, all in Tooling (`docs/WC-NAS-MOUNTS.md`):

- The mount job skips any host in `NAS_MOUNT_SKIP_HOSTS` (default `wc-smbpt`),
  and its agent `com.jj.mount-wc-nas-shares` is `launchctl disable`d on SMBPT.
- `CI_ARTIFACTS=off` in SMBPT's `~/.zshenv` stub stops CI from keeping
  failed-run artifacts there. Other CI hosts still keep theirs.

Neither `exo-twins on` nor `off` touches the mounts, and nothing in EXO or CI on
SMBPT reads from them. To use a share on SMBPT, mount it by hand in Finder and
unmount it when you're done.

## Cat Mode visibility

Cat Mode is a separate, bounded warm-up feature. On December 2, the live
`http://bigbrain.localhost:18888/` dashboard showed the enabled **🐈 Cat mode**
button at the upper right and `GET /v1/cat-mode` returned `enabled:true`.
The Twins were serving the existing two-rank Qwen instance.

Topology-only view hides the header and Cat Mode. A fresh browser has this view
off; an existing browser can retain `exo-topology-only-mode=true` in local
storage. The component also hides until it gets an enabled controller response;
an initial failed request can therefore temporarily hide it. These are known
visibility conditions, not proof of what happened in any particular user's tab.
See [Cat mode](cat-mode.md) for its independent timer and controller routing.
