# Card035: measured full-corpus cost needs a revised engineering budget

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card035-full/attempt1-admission-stop/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card035-launch-release.json`.

Firstadmission stops honestly: sixactual32768rowchunks cost.491–.514s including fourFP32heads, supportcounts, outputflush and final-sizecheckpointmetadata. Worstchunk×fullcorpus×1.2+120sreserve=2075.22s, above1794.69sremaining of the1800scap. Nofullcorpusstreamstarted. Preserve the6.4231sGPUstage and originalreceipts/source.

Under existing owner24h adaptiveauthority, root allocates2400stotal for035 including the firstattempt. Onlythebudget constant and dispatch change; fourheads/models, FP32TF32off256forwardbatch, sourcechunks, checkpointing and numerical gates remainfixed. Retake actualcanary/preflight and stopif they stillfail. Queueafter051terminal andbefore052, preservingactive038/040/049priority. Sourcecopies/releases and separate035retrylauncher are logged. CPUscore waits bothoriginal032scorer and itsserializationrepairservice; no simultaneousfullcorpusCPUtrees. Original01:52:44UTCdeadline unchanged.
