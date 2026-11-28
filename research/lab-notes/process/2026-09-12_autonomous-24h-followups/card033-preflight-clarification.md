# Card033 pre-launch timing and checkpoint clarification

Training admission uses two full4M device fits, 1000 and4000 successful updates, each with a real mid-fit checkpoint. Estimate steady update time from their difference; add measured setup back and reserve10s per epoch for rank rebuilding,5s per checkpoint, plus endpoint and contingency allowances. These reserves are disclosed estimates. Both800K arms must fit the unchanged14500s/arm and32400s/card limits. No dose change or gate change.

Release PyTorch's unused cached GPU reservations between canary/timing fits; otherwise the device loader's driver-memory check can mistake reclaimable cache for unavailable memory at4M. Production data precision remains device_fp16 with a14 decimalGB resident budget.

The actual resumable schema was inspected. Resident budget and the negative-objective settings are bound through the already-supported experiment identity, rather than falsely requiring them in the narrower generic checkpoint config. The strict validator additionally requires valid AMP scaler continuation state. No core code was changed.
