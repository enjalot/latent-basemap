# Fixed checkpoint frontier for the4M map

**Machine:** GSV. **Assets:** [frontier](2026-09-12_autonomous-24h-followups/card036-frontier.json), [400K audit](2026-09-12_autonomous-24h-followups/card036-dose-ordinary400K/independent-audit.json); `gsv:/data/latent-basemap/sandbox/overseer-codex/card036-dose/`.

The original100/200/400/600/800K schedule is fixed for both ordinary and half-scale3D arms. CPU scoring runs while training continues. Only the800K comparison decides the prospective Card033 gate; intermediate heads are descriptive.

| Ordinary updates | B250 | B2000 | Radius Spearman | Continuity |
|---|---:|---:|---:|---:|
|100K|.749811|.862815|.590941|.862213|
|200K|.752933|.861208|.577900|.862150|
|400K|.753253|.860836|.585565|.863711|

All three pass strict admission and independent190-check audits. The400K gain over200K is only.000320 B250; this is not an early-stopping or significance claim. At15:18 UTC, ordinary training is still progressing toward800K; the half-scale arm has not started. The original250K reference and development queries remain fixed.

## 15:53 UTC —600K improves recall after the earlier slow segment

Ordinary600K scores B250.758683,B2000.863729,radiusSpearman.568551,continuity.862426; all190 independent checks pass. B250 rises.005430 from400K, while radius correlation falls.017013. This descriptive movement across metrics reinforces reporting the entire fixed trajectory; the800K comparison remains unchanged.

## 17:30 UTC — first matched half-strength snapshot

The half-strength 4M head at 100K updates has B250 .750663, B2000 .864791, radius correlation .641267 and continuity .870739. The matched ordinary 100K values are .749811, .862815, .590941 and .862213. The 190-check independent audit passes. These are intermediate development measurements, not an endpoint gate or a checkpoint selection. Both arms still use the unchanged 800K endpoint; the ordinary arm has completed and half-strength training continues.

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card036-dose/actual3d-100000/`. Archived receipts: `gsv:/home/enjalot/code/latent-labs/logs/process/2026-09-12_autonomous-24h-followups/card036-dose-half100K/`.

## 17:50 UTC — half-strength200K

The matched half-strength200K snapshot has B250 .75641, B2000 .86370, rho .63986 and continuity .86696; ordinary200K is .75293/.86121/.57790/.86215. Independent190-check audit passes. No endpoint verdict or selection. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card036-dose/actual3d-200000/`.

## 19:35 UTC — half-strength 600K: recall is nearly tied with ordinary

The half-strength 600K checkpoint passes its 190-check audit: B250 .758727580, B2000 .863396692, radius rho .631272989 and continuity .864459951. Matched ordinary 600K is .758683322/.863729094/.568551493/.862425603. B250 differs by only +.000044258; radius ordering and continuity are higher for half-strength. These are descriptive checkpoint comparisons without a new significance test.

For context, the earlier half 400K checkpoint was .758040544/.862736548/.628139173/.869274328. The 600K step improves its recall modestly while reducing continuity. The fixed 800K endpoint remains unchanged; no checkpoint is selected from this trajectory. CPU scoring took 36.15s and 1.63 GiB peak RSS; GPU training continued during scoring.

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card036-dose/actual3d-600000/`; [archived audit](2026-09-12_autonomous-24h-followups/card036-dose-half600K/independent-audit.json).
